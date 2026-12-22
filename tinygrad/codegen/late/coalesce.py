import itertools
from collections import defaultdict
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.uop.ops import UOp, Ops, PatternMatcher, UPat
from tinygrad.uop.symbolic import uop_given_valid, invalid_gate
from tinygrad.helpers import getenv
from tinygrad.renderer import Renderer


def simplify_valid_load(buf: UOp, start_idx: UOp, valid: UOp) -> UOp | None:
  idx = uop_given_valid(valid, start_idx)
  return None if idx is start_idx or idx is start_idx.simplify() else buf.index(idx.valid(valid))


indexing_simplify = PatternMatcher([
  (UPat(Ops.INDEX, src=(UPat.var("buf"), invalid_gate)), lambda buf, x, i, cond: simplify_valid_load(buf, x, cond)),
])


def memory_coalescing(sink: UOp, ctx: Renderer) -> UOp:
  if getenv("DMC"):
    return sink

  # collect
  memory: defaultdict[tuple[Ops, UOp, UOp | None, UOp, object, int | tuple[int, int]], dict[int, list[UOp]]] = defaultdict(dict)
  # depth[u] is the lexicographically largest (GLOBAL stores, LOCAL stores) count on any chain u waits on, u included
  depth: dict[UOp, tuple[int, int]] = {}
  for u in sink.toposort():
    depth[u] = waits = max([depth[s] for s in u.src_without_body], default=(0, 0))
    if u.op is Ops.STORE:
      depth[u] = (waits[0] + (u.src[0].addrspace is AddrSpace.GLOBAL), waits[1] + (u.src[0].addrspace is AddrSpace.LOCAL))
    if u.op in {Ops.LOAD, Ops.STORE}:
      assert len(u.src) == (2 if u.op is Ops.STORE else 1), "memory coalescing does not support gated loads/stores"
      assert u.src[0].op is Ops.INDEX, f"memory coalescing should be on INDEX, not {u.src[0].op}"
      buf, idx_u = u.src[0].src
      if buf.addrspace == AddrSpace.REG:
        continue
      if buf.buf_uop.op is Ops.PARAM and buf.buf_uop.arg.volatile:
        continue  # volatile accesses never merge
      idx, valid = idx_u.get_idx(), idx_u.get_valid()
      if idx.is_invalid:
        continue
      root_src: UOp | None
      if idx.op is Ops.ADD and idx.src[1].op is Ops.CONST:
        root_src, arg = idx.src[0], idx.src[1].val
      elif idx.op is Ops.ADD and idx.src[0].op is Ops.CONST:
        root_src, arg = idx.src[1], idx.src[0].val
      elif idx.op is Ops.CONST:
        root_src, arg = None, idx.val
      else:
        root_src, arg = idx, 0
      # loads/stores only coalesce with others carrying the same arg (e.g. the nontemporal flag)
      # and the same depth (GLOBAL count only for GLOBAL accesses), so no merge closes a dependency cycle
      memory[(u.op, buf, root_src, valid, u.arg, waits[0] if buf.addrspace is AddrSpace.GLOBAL else waits)].setdefault(arg, []).append(u)

  # build replacements
  replacements = {}
  for (op, buf, _, _, ld_arg, _), offsets in memory.items():
    # allowed lengths (copied in)
    lengths = []
    must_divide = True
    if ctx.target.device == "DSP":
      lengths = [128, 64, 32, 16, 8, 4]
      must_divide = False
    elif ctx.target.device == "METAL" and buf.dtype == dtypes.int8:
      lengths = [4, 2]
    elif buf.dtype in (dtypes.float, dtypes.half, dtypes.int, dtypes.uint, *dtypes.fp8s) and ctx.supports_float4:
      # TODO: a better way to get this than ctx
      lengths = [8, 4, 2] if buf.dtype == dtypes.half and getenv("ALLOW_HALF8") else [4, 2]
    lengths.append(1)  # worst case, it's not folded
    # do the grouping
    for _, group in itertools.groupby(enumerate(sorted(offsets.keys())), lambda x: x[1] - x[0]):
      full_grp = [offsets[x] for _, x in group]
      while len(full_grp):
        # the group starts at its first access's index, valid included
        offset = full_grp[0][0].src[0].src[1]
        length = [l for l in lengths if l <= len(full_grp) and (not must_divide or offset.get_idx().divides(l) is not None)][0]
        grp, full_grp = full_grp[:length], full_grp[length:]
        assert op is not Ops.STORE or all(len(g) == 1 for g in grp), "attempting multiple stores"
        if length == 1:
          continue
        idx = UOp(Ops.SHRINK, src=(buf, offset, UOp.const(length)))
        if op == Ops.STORE:
          datas = [g[0].src[1] for g in grp]
          store = idx.store(UOp.stack(*datas))
          for g in grp:
            replacements[g[0]] = store
        else:
          ld = idx.load(arg=ld_arg)
          for i, g in enumerate(grp):
            for oo in g:
              replacements[oo] = ld.index(i)

  # apply
  return sink.substitute(replacements, name="memory coalescing")
