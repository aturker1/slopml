import itertools
from tinygrad.codegen.opt import Opt, OptOps, KernelOptError
from tinygrad.dtype import dtypes
from tinygrad.helpers import DEBUG, prod, TC_OPT, TC_SELECT, TC_MIN_GLOBALS, USE_TC
from tinygrad.uop.ops import Ops, UOp, resolve, AxisType
from tinygrad.codegen.opt.postrange import Scheduler


def hand_coded_optimizations(k: Scheduler) -> Scheduler:
  # first try the tensor cores
  """Tensor cores are optimized instructions that matrix multiply-accumulate across a wave of threads: D(M, N) = A(M, K) * B(K, N) + C(M, N).

  ContextVars:
  USE_TC -- controls how tensor cores are applied (default 1)
    0: disables tensor cores
    1: enables tensor cores
    2: uses the tensor core shape but doesn't use UOp.WMMA
  TC_SELECT -- specifies which tensor core(s) to use for optimization (default -1)
    -1: iterates through all available tensor cores in order and uses the first one that fits the requirements (dims and dtypes)
    [0-N]: uses only the n'th tensor core available; useful for search
  TC_OPT -- controls whether MATMUL kernels may pad M, N, and K to whole tensor-core tiles
    0: only exact tensor-core shapes
    1: only exact tensor-core shapes
    2: pad M, N, and K to tensor-core dimensions when needed
  TC_MIN_GLOBALS -- do not upcast N when it would drop the specified global count
  """
  # Tensor cores are only considered for kernels lowered from the MATMUL primitive.
  if USE_TC > 0 and k.matmul is not None and (len(k.axes_of(reduce=True)) == 1 or (TC_OPT.value >= 1)):
    for axis in range(3):
      tk = k.copy()
      # check TC first and apply hand-coded opts if successful
      try:
        rngs = tk.apply_opt(Opt(OptOps.TC, axis, (TC_SELECT.value, TC_OPT.value, USE_TC.value)))
      except KernelOptError:
        continue

      def split(idx, size, atype):
        rngs[idx] = tk.apply_opt(Opt(OptOps.SPLIT, tk.rngs.index(rngs[idx]), (size, atype)))[0]

      if tk.selected_tc is not None and tk.selected_tc.dims == (32, 16, 16):
        if tk.selected_tc.dtype_in == dtypes.int8:
          mu, nu, ml, nl = 4, 1, 1, 8
        elif tk.selected_tc.dtype_in == dtypes.bfloat16:
          mu, nu, ml, nl = 4, 1, 2, 4
        else:
          mu, nu, ml, nl = 2, 2, 4, 2

        def split_if(idx, size, atype):
          if size > 1 and rngs[idx].src[0].divides(size) is not None:
            split(idx, size, atype)

        split_if(1, mu, AxisType.UPCAST)
        split_if(0, nu, AxisType.UPCAST)
        split_if(1, ml, AxisType.LOCAL)
        split_if(0, nl, AxisType.LOCAL)
        return tk

      if TC_MIN_GLOBALS:  # attempt to upcast M, local N, upcast N, skipping upcast N if we'd end up with too few globals
        if (size := next(filter(lambda sz: rngs[1].src[0].divides(sz) is not None, [5, 4, 3, 2]), None)) is not None:
          split(1, size, AxisType.UPCAST)
        if (size := next(filter(lambda sz: rngs[0].src[0].divides(sz) is not None, [4, 2]), None)) is not None:
          split(0, size, AxisType.LOCAL)
        if (size := next(filter(lambda sz: rngs[0].src[0].divides(sz) is not None, [5, 4, 3, 2]), None)) is not None and resolve(
          prod(tk.full_shape[i] for i in tk.axes_of(AxisType.GLOBAL)) >= size * TC_MIN_GLOBALS.value, False
        ):
          split(0, size, AxisType.UPCAST)
      else:  # attempt to upcast M, N, local N
        for i in [1, 0]:
          if (size := next(filter(lambda sz: rngs[i].src[0].divides(sz) is not None, [5, 4, 3, 2]), None)) is not None:
            split(i, size, AxisType.UPCAST)
        if (size := next(filter(lambda sz: rngs[0].src[0].divides(sz) is not None, [4, 2]), None)) is not None:
          split(0, size, AxisType.LOCAL)
      return tk

  # make a copy so it does not mutate the input
  k = k.copy()

  # are we grouping? (requires local shape support)
  if resolve(prod(k.full_shape[i] for i in k.upcastable_dims()) <= (240 if k.ren.target.device == "QCOM" else 2048), False):
    for axis in k.axes_of(AxisType.WEAK, reduce=True)[:3]:
      try:
        k.apply_opt(Opt(OptOps.SPLIT, axis, (16, AxisType.LOCAL, True)))
        break
      except KernelOptError:
        pass

  # no more opt if we are grouping
  if k.group_for_reduces:
    return k

  # **** below this line need to be optional and benchmarked ****

  # if there are small dims with lots of valid masks, upcast them (they might be from Tensor.stack)
  to_upcast: list[int] = []
  where_gate_rngs = {r for u in k.ast.backward_slice if u.op is Ops.WHERE for r in u.src[0].ranges}
  for axis in k.upcastable_dims():
    # for Schedule, we check if the range is used in WHERE gates
    is_masked = k.rngs[axis] in where_gate_rngs
    if k.full_shape[axis] <= 7 and is_masked and prod(k.full_shape[j] for j in to_upcast) * k.full_shape[axis] <= 7 * 7:
      if DEBUG >= 4:
        print(f"upcasting masked axis : {axis}")
      to_upcast.append(axis)
  for axis in to_upcast[::-1]:
    k.apply_opt(Opt(OptOps.SPLIT, axis, (0, AxisType.UPCAST)))

  # potentially do more upcasts of non reduce axes based on a heuristic
  is_dsp = k.ren.target.device == "DSP"
  upcasted_axis: set[int] = set()
  while resolve(prod(k.full_shape[i] for i in k.upcastable_dims()) >= 1024) and (k.upcast_size() < 32):
    xb_choices = []
    # consider all upcastable axes with 3 or 4 upcast (128 on the DSP)
    for axis, upcast_amount in itertools.product(k.upcastable_dims(), ([128] if not len(upcasted_axis) else []) if is_dsp else [3, 4]):
      # if we haven't upcasted it, it mods, and buffer has stride 0 on axis while having no stride 0 in the upcasted axis already
      if axis in upcasted_axis or k.full_shape[axis] % upcast_amount != 0:
        continue
      rng = k.rngs[axis]
      if any(
        rng not in b.src[1].get_idx().backward_slice and all(k.rngs[a] in b.src[1].get_idx().backward_slice for a in k.axes_of(AxisType.UPCAST))
        for b in k.bufs
      ):
        num_strides, sum_strides = 0, 0
        for b in k.bufs:
          idx = b.src[1].get_idx()
          if rng in idx.backward_slice:
            num_strides += 1
          for c in idx.split_uop(Ops.ADD):
            if c is rng:
              sum_strides += 1
            if c.op is Ops.MUL and c.src[0] is rng and c.src[1].op is Ops.CONST:
              sum_strides += c.src[1].val
            if c.op is Ops.MUL and c.src[1] is rng and c.src[0].op is Ops.CONST:
              sum_strides += c.src[0].val
        xb_choices.append((num_strides, sum_strides, axis, upcast_amount))
    if xb_choices:
      xb_choices = sorted(xb_choices)
      if DEBUG >= 4:
        print(f"more upcast axis : {xb_choices}")
      k.apply_opt(Opt(OptOps.SPLIT, xb_choices[0][2], (xb_choices[0][3], AxisType.UPCAST)))
      upcasted_axis.add(xb_choices[0][2])
    else:
      break

  # if last reduce dim is small(ish), loop unroll the reduce
  # NOTE: this can fail on multireduce with mismatching dimensions, this is okay
  try:
    if (axes := k.upcastable_dims(reduce=True)) and (k.upcast_size() <= 4 or not k.axes_of(AxisType.UPCAST, reduce=True)) and k.upcast_size() < 64:
      if (s := k.full_shape[axes[-1]]) <= 32:
        k.apply_opt(Opt(OptOps.SPLIT, axes[-1], (0, AxisType.UPCAST)))
        # if it's small, upcast a second reduce dimension too
        if (axes := k.upcastable_dims(reduce=True)) and s <= 3 and k.full_shape[axes[-1]] <= 3:
          k.apply_opt(Opt(OptOps.SPLIT, axes[-1], (0, AxisType.UPCAST)))
      elif k.full_shape[axes[-1]] % 4 == 0:
        k.apply_opt(Opt(OptOps.SPLIT, axes[-1], (4, AxisType.UPCAST)))
  except KernelOptError:
    pass

  # if nothing at all is upcasted and it's easy to, do an upcast
  if not k.axes_of(AxisType.UPCAST) and (axes := k.upcastable_dims()) and k.full_shape[axes[-1]] % 4 == 0:
    k.apply_opt(Opt(OptOps.SPLIT, axes[-1], (4, AxisType.UPCAST)))

  # **** local groups ****

  if k.ren.has_local:
    if k.ren.target.device == "QCOM":
      # for openpilot: use 32..128 threads per workgroup, at most 8 on the innermost axis
      # apply innermost global axes first so the leading hardware local dims hold the trailing global axes, like gidx
      workgroup = 1
      opts: list[tuple[int, int]] = []
      for axis in [a for a in k.axes_of(AxisType.GLOBAL, AxisType.WEAK, reduce=False) if k.rngs[a].src[0].op is Ops.CONST][-3:][::-1]:
        if (
          sz := max(x for x in range(1, min(int(k.full_shape[axis]), 128 // workgroup if opts else 8) + 1) if int(k.full_shape[axis]) % x == 0)
        ) > 1:
          opts.append((axis, sz))
          workgroup *= sz
      if opts and workgroup < 32:  # fill at least one wave: grow the innermost local as much as possible
        axis, sz = opts[0]
        opts[0] = axis, max(x for x in range(1, min(int(k.full_shape[axis]), 128 * sz // workgroup) + 1) if int(k.full_shape[axis]) % x == 0)
      for axis, sz in opts:
        k.apply_opt(Opt(OptOps.SPLIT, axis, (sz, AxisType.LOCAL)))
    else:
      # prioritize making expand axes local
      local_axis_ranking = [
        (any(k.rngs[axis] not in b.src[1].get_idx().backward_slice for b in k.bufs), axis)
        for axis in k.axes_of(AxisType.GLOBAL, AxisType.WEAK, reduce=False)
        if k.rngs[axis].src[0].op is Ops.CONST
      ]
      to_local: list[tuple[UOp, int]] = []
      for _, axis in sorted(local_axis_ranking, key=lambda x: (-x[0], -x[1])):
        local_size = prod(sz for _, sz in to_local)
        local_sz: int | None = next(
          (x for x in ([32] * (axis == 0) + [16, 8, 4, 3, 2]) if k.full_shape[axis] % x == 0 and local_size * x <= 128), None
        )
        if local_sz is not None:
          to_local.append((k.rngs[axis], local_sz))
      for rng, local_sz in sorted(to_local[:3], key=lambda x: k.rngs.index(x[0])):
        k.apply_opt(Opt(OptOps.SPLIT, k.rngs.index(rng), (local_sz, AxisType.LOCAL)))

  return k
