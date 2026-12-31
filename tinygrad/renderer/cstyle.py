from typing import Literal, Callable
import math
from collections import defaultdict, Counter
from tinygrad.renderer import tc, Renderer
from tinygrad.uop.ops import GroupOp, Ops, UOp, PatternMatcher, UPat, NativeInfo, range_str, axis_letters, promo_dtype
from tinygrad.helpers import strip_parens, getenv, prod, dedup, Target
from tinygrad.dtype import dtypes, DType, AddrSpace, truncate

base_rewrite = PatternMatcher([
  # local/reg buffers
  (UPat(Ops.BUFFER, name="x"), lambda ctx, x: ctx.render_buffer(x)),
  (UPat(Ops.BINARY, name="x"), lambda ctx, x: f'const unsigned char {ctx[x]}[] = "' + "".join(f"\\x{b:02x}" for b in x.arg) + '";'),
  # range/loop/if/endif
  (UPat(Ops.RANGE, dtypes.void), lambda ctx: "for (;;) {"),
  (UPat(Ops.RANGE, name="x"), lambda ctx, x: f"for ({ctx.render_dtype(x.dtype)} {ctx[x]} = 0; {ctx[x]} < {ctx[x.src[0]]}; {ctx[x]}++) {{"),
  (UPat(Ops.BACKEDGE, src=(UPat(), UPat(Ops.RANGE), UPat(name="c", dtype=dtypes.bool))), lambda ctx, c: f"  if (!({ctx[c]})) {{ break; }}\n}}"),
  (UPat(Ops.IF, name="x"), lambda ctx, x: f"if ({ctx[x.src[0]]}) {{"),
  (UPat((Ops.ENDIF, Ops.END)), lambda ctx: "}"),
  # const
  (
    UPat.cvar("c").cast(dtypes.floats, name="x"),
    lambda ctx, x, c: (
      None if math.isfinite(v := c.val) else f"({ctx.render_cast(x, ctx.nan if math.isnan(v) else ctx.infinity if v > 0 else f'-{ctx.infinity}')})"
    ),
  ),
  (UPat.cvar("c").cast(dtypes.float), lambda ctx, c: f"{c.val}f"),
  # -2**63 has no literal: 9223372036854775808l does not fit long
  (UPat.cvar("c").cast(dtypes.int64), lambda ctx, c: f"({c.val + 1}l-1)" if c.val == dtypes.int64.min else f"{c.val}l"),
  (UPat.cvar("c").cast(dtypes.uint64, name="x"), lambda ctx, x, c: f"{truncate[x.dtype](c.val)}ul"),
  (UPat.cvar("c").cast(dtypes.uint32, name="x"), lambda ctx, x, c: f"{truncate[x.dtype](c.val)}u"),
  (UPat.cvar("c").cast(dtypes.bool), lambda ctx, c: "1" if c.val else "0"),
  # consts are rendered to larger type and casted
  (UPat.cvar("c").cast((*dtypes.fp8s, dtypes.bfloat16, dtypes.half), name="x"), lambda ctx, x, c: f"({ctx.render_cast(x, f'{c.val}f')})"),
  (UPat.cvar("c").cast((dtypes.uint8, dtypes.uint16), name="x"), lambda ctx, x, c: f"({ctx.render_cast(x, f'{c.val}u')})"),
  (UPat.cvar("c").cast((dtypes.int8, dtypes.int16), name="x"), lambda ctx, x, c: f"({ctx.render_cast(x, str(c.val))})"),
  # default const render
  (UPat.cvar("c").cast(), lambda ctx, c: str(c.val)),
  # casting
  (UPat(Ops.CAST, name="x"), lambda ctx, x: f"({ctx.render_cast(x, ctx[x.src[0]])})"),
  (
    UPat(Ops.BITCAST, name="x"),
    lambda ctx, x: (
      f"(({ctx._render_dtype(x.dtype, addrspace=x.addrspace)})({ctx[x.src[0]]}))" if x.addrspace in (AddrSpace.GLOBAL, AddrSpace.LOCAL) else None
    ),
  ),
  (UPat(Ops.BITCAST, name="x"), lambda ctx, x: f"__builtin_bit_cast({ctx.render_type(x)}, ({ctx.render_type(x.src[0])})({ctx[x.src[0]]}))"),
  (UPat(Ops.REFPARAM, name="x"), lambda ctx, x: f"(({ctx.param_type(x)})({ctx[x.src[1]]}))"),
  # GPU stuff
  (UPat(Ops.BARRIER, name="x"), lambda ctx, x: ctx.barrier[x.arg]),
  (UPat(Ops.SPECIAL, name="x"), lambda ctx, x: f"{ctx.code_for_workitem[x.arg[0]](x.arg[-1])}; /* {(x.src[0]).render()} */"),
  # SHRINK/INDEX
  (UPat(Ops.INDEX, src=(UPat.var("buf"), UPat.var("idx")), name="x"), lambda ctx, **kwargs: ctx.render_index(**kwargs)),
  (UPat(Ops.SHRINK, src=(UPat.var("buf"), UPat.var("idx"), UPat.cvar().cast()), name="x"), lambda ctx, **kwargs: ctx.render_index(**kwargs)),
  (
    UPat(Ops.STACK, name="x"),
    lambda ctx, x: (
      f"{ctx.float4.replace('float4', ctx.render_type(x))}" + f"{ctx.float4_style[0]}{','.join([ctx[y] for y in x.src])}{ctx.float4_style[1]}"
    ),
  ),
  # load/store
  (UPat(Ops.LOAD, src=(UPat.var("bidx"),)), lambda ctx, bidx: f"({ctx.render_access(bidx)})"),
  (
    UPat(Ops.LOAD, src=(UPat.var("bidx"), UPat.var("var"), UPat.var("gate"))),
    lambda ctx, bidx, var, gate: f"({ctx[gate]}?{ctx.render_access(bidx)}:{ctx[var]})",
  ),
  (UPat(Ops.STORE, src=(UPat.var("bidx"), UPat.var("var"))), lambda ctx, bidx, var: f"{ctx.render_access(bidx)} = {ctx[var]};"),
  # alu/gep
  (UPat(Ops.WMMA, name="x"), lambda ctx, x: f"__{_wmma_name(x)}({ctx[x.src[0]]}, {ctx[x.src[1]]}, {ctx[x.src[2]]})"),
  (
    UPat(GroupOp.ALU, name="x"),
    lambda ctx, x: ctx.code_for_op[x.op](
      *([
        strip_parens(ctx[v])
        if v.op == x.op and x.op in {Ops.ADD, Ops.MUL, Ops.XOR, Ops.OR, Ops.AND} and (i == 0 or x.dtype not in dtypes.sints)
        else ctx[v]
        for i, v in enumerate(x.src)
      ]),
      x.dtype,
    ),
  ),
  (
    UPat(Ops.CALL, src=(UPat(Ops.NATIVE, arg=NativeInfo(None)), UPat.var("fn")), allow_any_len=True, name="x"),
    lambda ctx, x, fn: (
      f"(({ctx.render_dtype(x.dtype)}(*)({', '.join(map(ctx.render_type, x.src[2:]))}))({ctx[fn]}))"
      f"({', '.join(f'({ctx.render_type(y)})({ctx[y]})' for y in x.src[2:])})" + (";" if x.dtype is dtypes.void else "")
    ),
  ),
  # call native code or an external function by symbol: the NATIVE body names the callee, the srcs are the args and set the types
  (
    UPat(Ops.CALL, src=(UPat(Ops.NATIVE, name="f"),), allow_any_len=True, name="x"),
    lambda ctx, x, f: (
      f.arg.code.format(*[ctx[y] for y in x.src[1:]])
      if f.arg.fmt
      else f"(({ctx.render_dtype(x.dtype)}(*)({', '.join(map(ctx.render_type, x.src[1:]))}))({f.arg.code}))"
      f"({', '.join(f'({ctx.render_type(y)})({ctx[y]})' for y in x.src[1:])})" + (";" if x.dtype is dtypes.void else "")
    ),
  ),
  # call to PROGRAM links BINARY at runtime
  (
    UPat(Ops.CALL, src=(UPat(Ops.PROGRAM, name="body"),), allow_any_len=True, name="x"),
    lambda ctx, x, body: f"{body.src[0].arg.function_name}({', '.join(ctx[x.src[p.arg.slot + 1]] for p in body.arg.params)});",
  ),
  # call to LINEAR renders the call in SOURCE
  (
    UPat(Ops.CALL, src=(UPat(Ops.LINEAR, name="body"),), allow_any_len=True, name="x"),
    lambda ctx, x, body: f"{body.arg}({', '.join(ctx[x.src[p.arg.slot + 1]] for p in body.src if p.op is Ops.PARAM)});",
  ),
])

# C promotes uchar and ushort to int, WGSL holds them in u32 and PTX holds uchar in u16, so the ops that wrap compute in uint and narrow after
pm_narrow_uint = PatternMatcher([
  (
    UPat((Ops.ADD, Ops.SUB, Ops.MUL, Ops.NEG, Ops.SHL, Ops.MULACC), (dtypes.uint8, dtypes.uint16), name="x"),
    lambda x: x.replace(src=tuple(s.cast(dtypes.uint32) for s in x.src)).cast(x.dtype),
  )
])


def create_non_native_float_pats(dts: tuple[DType, ...], casting: bool = True):
  patterns = PatternMatcher([
    # an emulated op computes in float on its operands at their meet, a weak CONST commits there first
    (
      UPat(GroupOp.ALU - {Ops.WHERE}, name="x"),
      lambda x, dts=dts: (
        x.replace(src=tuple(s.ccast(dt).cast(dtypes.float) for s in x.src)).cast(x.dtype) if (dt := promo_dtype(x.src)) in dts else None
      ),
    )
  ])
  if casting:
    # add float intermediate casting
    patterns += PatternMatcher([
      (
        UPat(Ops.CAST, dts, (UPat.var("x"),), name="y"),
        lambda x, y: x.cast(dtypes.float).cast(y.dtype) if x.dtype != dtypes.float and x.op is not Ops.CONST else None,
      ),
      (UPat(Ops.CAST, name="x", src=(UPat.var("y", dts),)), lambda x, y: y.cast(dtypes.float).cast(x.dtype) if x.dtype != dtypes.float else None),
    ])
  return patterns


def cast_float_to_bf16(x: UOp) -> UOp:
  assert x.dtype == dtypes.float, "cast float -> bf16 must start with float"
  x = x.bitcast(dtypes.uint)
  x = (-x & 0x7F800000).ne(0).where(x + ((x >> 16) & 1) + 0x7FFF, (x & 0xFFFF).ne(0).where((x | 0x10000), x))
  return (x >> 16).cast(dtypes.ushort).bitcast(dtypes.bfloat16)


# Avoid compiler intrinsics for bfloat16 casts.
pm_manual_bf16_cast = PatternMatcher([
  (
    UPat(Ops.CAST, dtypes.float, (UPat.var("x", dtypes.bfloat16),)),
    lambda x: (x.bitcast(dtypes.ushort).cast(dtypes.uint) << 16).bitcast(dtypes.float),
  ),
  (UPat(Ops.CAST, dtype=dtypes.bfloat16, src=(UPat.var("x", dtype=dtypes.float),)), cast_float_to_bf16),
])


def uops_to_dtypes(uops: list[UOp]) -> list[tuple[DType, int]]:
  return dedup((u.dtype, u.max_numel()) for u in uops if u.addrspace in (AddrSpace.ALU, None) and u.dtype != dtypes.void and u._shape is not None)


def _wmma_name(u: UOp) -> str:
  return f"WMMA_{'_'.join(map(str, u.arg[0]))}_{u.arg[1].name}_{u.dtype.name}"


# (name, dims, dtype_in, dtype_out, upcast_sizes)
def wmma_args(uops: list[UOp]):
  return dedup((_wmma_name(uop), uop.arg[0], uop.arg[1], uop.dtype, tuple(x.shape[-1] for x in uop.src)) for uop in uops if uop.op is Ops.WMMA)


class CStyleLanguage(Renderer):
  kernel_typedef: str = "void"
  buffer_suffix: str = ""
  smem_prefix: str = ""
  barrier: dict[str | None, str] = {None: "", "system": "__atomic_thread_fence(__ATOMIC_SEQ_CST);"}
  code_for_workitem: dict[Literal["g", "l"], Callable] = {}
  float4: str | None = None
  float4_style: tuple[str, str] = ("(", ")")
  gep_arr_threshold: int = 4
  type_map: dict[DType, str] = {
    dtypes.void: "void",
    dtypes.bool: "bool",
    dtypes.i8: "signed char",
    dtypes.u8: "unsigned char",
    dtypes.i16: "short",
    dtypes.u16: "unsigned short",
    dtypes.i32: "int",
    dtypes.u32: "unsigned int",
    dtypes.i64: "long",
    dtypes.u64: "unsigned long",
    dtypes.f16: "half",
    dtypes.bf16: "__bf16",
    dtypes.f32: "float",
    dtypes.f64: "double",
  }
  infinity: str = "INFINITY"
  nan: str = "NAN"
  code_for_op: dict = {
    Ops.SQRT: lambda x, dtype: f"sqrt({x})",
    Ops.RECIP: lambda x, dtype: f"(1/{x})",
    Ops.NEG: lambda x, dtype: f"(-{x})",
    Ops.EXP2: lambda x, dtype: f"exp2({x})",
    Ops.LOG2: lambda x, dtype: f"log2({x})",
    Ops.SIN: lambda x, dtype: f"sin({x})",
    Ops.TRUNC: lambda x, dtype: f"trunc({x})",
    Ops.AND: lambda a, b, dtype: f"({a}&{b})",
    Ops.XOR: lambda a, b, dtype: f"({a}^{b})",
    Ops.OR: lambda a, b, dtype: f"({a}|{b})",
    Ops.ADD: lambda a, b, dtype: f"({a}+{b})",
    Ops.SUB: lambda a, b, dtype: f"({a}-{b})",
    Ops.MUL: lambda a, b, dtype: f"({a}*{b})",
    Ops.TRUNCMOD: lambda a, b, dtype: f"({a}%{b})",
    Ops.TRUNCDIV: lambda a, b, dtype: f"({a}/{b})",
    Ops.CMPNE: lambda a, b, dtype: f"({a}!={b})",
    Ops.SHR: lambda a, b, dtype: f"({a}>>{b})",
    Ops.SHL: lambda a, b, dtype: f"({a}<<{b})",
    Ops.CMPLT: lambda a, b, dtype: f"({a}<{b})",
    Ops.WHERE: lambda a, b, c, dtype: f"({a}?{b}:{c})",
    Ops.CMPEQ: lambda a, b, dtype: f"({a}=={b})",
  }

  string_rewrite = base_rewrite

  def render_kernel(self, function_name: str, kernel: list[str], bufs: list[tuple[str, UOp]], uops: list[UOp], prefix=None) -> str:
    buftypes = [
      (
        name,
        ("volatile " if u.arg.volatile else "")
        + ("const " if u.addrspace == AddrSpace.ALU else "")
        + self._render_dtype(u.dtype, addrspace=u.addrspace, override_ptr=u.addrspace != AddrSpace.ALU)
        + (self.buffer_suffix if u.addrspace != AddrSpace.ALU else ""),
      )
      for name, u in bufs
    ]
    local_dims = [u.src[0] for u in uops if u.op is Ops.SPECIAL and u.arg[0] == "l"]
    launch_bounds = prod([d.vmax for d in local_dims])
    prg = "".join(
      [
        f"{self.kernel_typedef.format(launch_bounds=launch_bounds)} {function_name}(",
      ]
      + [", ".join(f"{t} {name}" for name, t in buftypes)]
      + [") {\n"]
      + ["\n".join(kernel), "\n}"]
    )
    return prg if prefix is None else "\n".join(prefix) + f"\n{prg}"

  def render_index(self, x: UOp, buf: UOp, idx: UOp):
    if buf.addrspace == AddrSpace.ALU:
      # this is lane access in C
      if not (idx.op is Ops.CAST and idx.src[0].op is Ops.CONST):
        return f"({self[buf]})[{self[idx]}]"
      return self[buf] + (f"[{idx.src[0].val}]" if buf.max_numel() > self.gep_arr_threshold else f".{'xyzwabcd'[idx.src[0].val]}")
    return f"({self[buf]}+{self[idx]})"

  def render_buffer(self, x: UOp):
    prefix = self.smem_prefix if x.addrspace == AddrSpace.LOCAL else ""
    suffix = f"[{x.max_numel()}]"
    return f"{prefix}{self._render_dtype(x.dtype)} {self[x]}{suffix};"

  def _render_dtype(self, dtype: DType, sz: int = 1, addrspace=AddrSpace.ALU, override_ptr=False):
    suffix = "*" if addrspace in (AddrSpace.LOCAL, AddrSpace.GLOBAL) or override_ptr else ""
    if sz > 1:
      return self.type_map[dtype].replace(" ", "_") + str(sz) + suffix
    return self.type_map[dtype] + suffix

  def render_type(self, u: UOp):
    return self._render_dtype(u.dtype, u.max_numel(), u.addrspace, override_ptr=u.op is Ops.INDEX and u.addrspace is AddrSpace.REG)

  def render_ptr(self, u: UOp):
    # the address of an access, vector-cast if the access reads/writes more lanes than the pointer's scalar type
    if u.max_numel() > 1 or u.dtype != u.src[0].dtype:
      return f"(({self._render_dtype(u.dtype, u.max_numel(), u.addrspace, override_ptr=True)})({self[u]}))"
    else:
      return f"{self[u]}"

  def render_access(self, u: UOp):
    return f"*{self.render_ptr(u)}"

  def render_cast(self, u: UOp, val: str) -> str:
    return f"({self.render_type(u)})({val})"

  # LEGACY
  def render_dtype(self, dt: DType) -> str:
    return self._render_dtype(dt, 1, AddrSpace.REG)

  def __getitem__(self, key):
    return self.r[key]  # hacky helper

  def _render(self, uops: list[UOp]) -> tuple[str, list[str], list[tuple[str, UOp]]]:
    r: dict[UOp, str] = {}
    self.r = r

    child_count = Counter(v for ru in uops for v in ru.src)
    bufs: dict[UOp, tuple[str, UOp]] = {}
    kernel = []
    depth = 1
    c: defaultdict[str, int] = defaultdict(int)
    name = "test"
    for u in uops:
      if u.op in {Ops.NOOP, Ops.CONST, Ops.NATIVE}:
        continue
      if u.op == Ops.STACK and len(u.src) == 0:
        continue
      if u.op is Ops.AFTER:
        if u.dtype is dtypes.void:
          continue
        r[u] = r[u.src[0]]
        continue
      if u.op is Ops.SINK:
        if u.arg is not None:
          name = u.arg.function_name
        continue
      if u.op is Ops.PARAM:
        r[u] = (u.arg.name.replace(":", "_") if u.arg.name is not None else f"data{u.arg.slot}") + "_" + "_".join([str(x) for x in u.shape])
        bufs[u] = (r[u], u)
        continue

      # naming
      prefix = None
      if u.op is Ops.SPECIAL:
        r[u] = u.arg
      elif u.op is Ops.RANGE:
        r[u] = f"{axis_letters[u.axis_type]}idx" + range_str(u)
      else:
        prefix = {
          Ops.WMMA: "wmma",
          Ops.BUFFER: "buf",
          Ops.CAST: "cast",
          Ops.BITCAST: "cast",
          Ops.STACK: "cast",
          Ops.INDEX: "bidx",
          Ops.LOAD: "val",
        }.get(u.op, "alu")
        r[u] = f"{prefix}{c[prefix]}"

      l: str | None = self.string_rewrite.rewrite(u, ctx=self)
      assert l is not None, f"failed to render {u.op} {u.dtype} {[(x.op, x.dtype) for x in u.src]} {u.arg}"

      if u.op in {Ops.ENDIF, Ops.END, Ops.BACKEDGE}:
        depth -= 1
      if (u.op is not Ops.CAST or u.max_numel() == 1) and (
        (u.op is Ops.CAST and u.src[0].op is Ops.CONST)
        or u.op in {Ops.INDEX, Ops.SHRINK, Ops.REFPARAM}
        or (u.op is Ops.CALL and u.body.op is Ops.NATIVE and u.body.arg.fmt and u.arg.inline)
        or (u.op is Ops.LOAD and u.src[0].addrspace == AddrSpace.REG and child_count[u] == 1)
        or (u.op in {Ops.CAST, Ops.BITCAST} and u.addrspace in (AddrSpace.GLOBAL, AddrSpace.LOCAL))
        or (u.op in {Ops.STACK, *(GroupOp.ALU - {Ops.WHERE}), Ops.CAST, Ops.BITCAST} and child_count[u] == 1 and not getenv("EXPAND_SSA"))
      ):
        r[u] = l
      else:
        if u.op not in {Ops.RANGE, Ops.BUFFER, Ops.BINARY} and u.dtype != dtypes.void:
          l = f"{self.render_type(u)} {r[u]} = {l}" + (";" if u.op is not Ops.SPECIAL else "")
        elif u.op is Ops.CAST:
          l += ";"  # a discarded value renders as a bare statement
        kernel.append("\n".join("  " * depth + line for line in l.split("\n")))
        if prefix:
          c[prefix] += 1  # if it was used, increment
      if u.op in {Ops.IF, Ops.RANGE}:
        depth += 1
    del self.r

    # NOTE: this relies on bufs dict preserving order
    return (name, kernel, list(bufs.values()))

  def param_type(self, p: UOp):
    return "volatile " * p.arg.volatile + self._render_dtype(p.dtype, 1, p.addrspace, p.addrspace != AddrSpace.ALU)

  def render(self, uops: list[UOp]) -> str:
    bodies = dedup(
      u.body
      for u in UOp.sink(*uops).toposort(enter_calls=bool(self.inline_prefix))
      if u.op is Ops.CALL and not (u.body.op is Ops.NATIVE and (u.body.arg.fmt or u.body.arg.code is None))
    )
    inlines = {b: self._render(list(b.src)) for b in bodies if b.op is Ops.LINEAR}
    prefix = [
      f"extern void {b.arg.code}();"
      if b.op is Ops.NATIVE
      else f"extern void {b.src[0].arg.function_name}({', '.join(self.param_type(p) for p in b.arg.params)});"
      if b.op is Ops.PROGRAM
      else f"static inline {self.inline_prefix} void {b.arg}({', '.join(f'{self.param_type(p)} {n}' for n, p in inlines[b][2])}) {{\n"
      + "\n".join(inlines[b][1])
      + "\n}"
      for b in bodies
    ]
    return self.render_kernel(*self._render(uops), uops + [u for b in inlines for u in b.src], prefix or None)


class ClangRenderer(CStyleLanguage):
  float4 = "(float4)"
  float4_style = ("{", "}")
  gep_arr_threshold = 0
  has_local = False
  global_max = (1, 0, 0)
  packed_args = True
  infinity = "__builtin_inff()"
  nan = '__builtin_nanf("")'

  # language options
  barrier = {**CStyleLanguage.barrier, None: "__atomic_thread_fence(__ATOMIC_SEQ_CST);"}
  buffer_suffix = " restrict"
  type_map = {**CStyleLanguage.type_map, dtypes.bool: "_Bool", dtypes.f16: "__fp16"}
  code_for_op = {
    **({k: v for k, v in CStyleLanguage.code_for_op.items() if k not in [Ops.EXP2, Ops.SIN, Ops.LOG2, Ops.RECIP]}),
    Ops.SQRT: lambda x, dtype: f"__builtin_sqrt({x})" if dtype == dtypes.float64 else f"__builtin_sqrtf({x})",
    Ops.TRUNC: lambda x, dtype: f"__builtin_trunc({x})" if dtype == dtypes.float64 else f"__builtin_truncf({x})",
    Ops.FDIV: lambda a, b, dtype: f"({a}/{b})",
  }

  # LLVM legalizes double => half cast on systems that don't support it natively (like x86 cpus without AVX512-FP16) into a compiler-rt libcall.
  extra_matcher = (
    PatternMatcher([(UPat.var("x", dtypes.float64).cast(dtypes.float16), lambda x: x.cast(dtypes.float32).cast(dtypes.float16))])
    + pm_narrow_uint
    + create_non_native_float_pats((dtypes.bfloat16,))
    + pm_manual_bf16_cast
  )

  def render_vector_prefix(self, dt: DType, count: int) -> str:
    vec = self._render_dtype(dt, count, AddrSpace.REG)
    return f"typedef {self.render_dtype(dt)} {vec} __attribute__((aligned({dt.itemsize}),ext_vector_type({count})));"

  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None) -> str:
    defines = "\n".join(self.render_vector_prefix(dt, count) for dt, count in uops_to_dtypes(uops) if count > 1)
    return defines + "\n" + super().render_kernel(function_name, kernel, bufs, uops, prefix) + "\n"

  def supported_dtypes(self):
    return {d for d in super().supported_dtypes() if (d != dtypes.bfloat16 or self.target.arch.startswith(("x86", "arm"))) and d not in dtypes.fp8s}

  def __init__(self, target: Target):
    super().__init__(target)
    from tinygrad.runtime.support.compiler_cpu import ClangCompiler

    self.compiler = ClangCompiler(target.arch.split(","))


_nms = list("xyzwabcdefghijkl") + [f"v{i}" for i in range(16, 32)]


class CUDARenderer(CStyleLanguage):
  global_max = (2147483647, 65535, 65535)
  local_max = (1024, 1024, 64)
  shared_max = 49152

  def __init__(self, target: Target, use_nvcc=False):
    super().__init__(target)
    from tinygrad.runtime.support.compiler_cuda import NVRTCCompiler, NVCCCompiler

    self.compiler = (NVCCCompiler if use_nvcc else NVRTCCompiler)(target.arch)
    self.tensor_cores = tc.get_cuda(target.arch)

  # language options
  # https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html
  kernel_typedef = 'extern "C" __global__ void __launch_bounds__({launch_bounds})'
  smem_prefix = "__shared__ __align__(16) "
  barrier = {None: "__syncthreads();", "system": "__threadfence_system();"}
  infinity = "__int_as_float(0x7f800000)"
  nan = "__int_as_float(0x7fffffff)"
  float4 = "make_float4"
  gep_arr_threshold = 8
  code_for_workitem = {"g": lambda x: f"blockIdx.{chr(120 + int(x))}", "l": lambda x: f"threadIdx.{chr(120 + int(x))}"}
  code_for_op = {
    **CStyleLanguage.code_for_op,
    Ops.TRUNC: lambda x, dtype: f"htrunc({x})" if dtype in (dtypes.half, dtypes.bfloat16) else f"trunc({x})",
    Ops.SIN: lambda x, dtype: f"hsin({x})" if dtype in (dtypes.half, dtypes.bfloat16) else f"sin({x})",
    Ops.LOG2: lambda x, dtype: f"hlog2({x})" if dtype in (dtypes.half, dtypes.bfloat16) else f"log2({x})",
    Ops.EXP2: lambda x, dtype: f"hexp2({x})" if dtype in (dtypes.half, dtypes.bfloat16) else f"exp2({x})",
    Ops.SQRT: lambda x, dtype: f"hsqrt({x})" if dtype in (dtypes.half, dtypes.bfloat16) else f"sqrt({x})",
    Ops.RECIP: lambda x, dtype: f"hrcp({x})" if dtype in (dtypes.half, dtypes.bfloat16) else f"(1/{x})",
  }
  type_map = {
    **CStyleLanguage.type_map,
    dtypes.u32: "uint",
    dtypes.bf16: "nv_bfloat16",
    dtypes.fp8e4m3: "__nv_fp8_e4m3",
    dtypes.fp8e5m2: "__nv_fp8_e5m2",
  }
  extra_matcher = (
    pm_narrow_uint
    + create_non_native_float_pats(dtypes.fp8s, casting=False)
    + PatternMatcher([
      (
        UPat(Ops.CAST, dtypes.fp8s, UPat.var("x", dtypes.fp8s), name="y"),
        lambda x, y: x.cast(dtypes.float).cast(y.dtype) if x.dtype != y.dtype else None,
      ),
    ])
  )
  string_rewrite = (
    PatternMatcher([
      (
        UPat(Ops.BITCAST, name="x"),
        lambda ctx, x: (
          f"tg_bitcast<{ctx.render_dtype(x.dtype)}>(({ctx.render_dtype(x.src[0].dtype)})({ctx[x.src[0]]}))"
          if x.addrspace not in (AddrSpace.GLOBAL, AddrSpace.LOCAL)
          else None
        ),
      ),
    ])
    + base_rewrite
  )

  def render_vector_prefix(self, dt: DType, count: int) -> str:
    vec, scal = self._render_dtype(dt, count, AddrSpace.REG), self.render_dtype(dt)
    elems, header = ", ".join(_nms[:count]), ", ".join([f"{scal} {x}" for x in _nms[:count]])
    return (
      f"struct __align__({dt.itemsize * count}) {vec} {{ {scal} {elems}; }}; "
      f"__device__ {vec} make_{vec}({header}) {{ {vec} r={{{elems}}}; return r; }}"
    )

  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None):
    prefix = [
      "typedef unsigned int uint;",
      "template <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }",
    ]
    used_dtypes = uops_to_dtypes(uops)
    if any(dt in dtypes.fp8s for dt, _ in used_dtypes):
      prefix.append("#include <cuda_fp8.h>")
    if any(dt == dtypes.half for dt, _ in used_dtypes):
      prefix.append("#include <cuda_fp16.h>")
    if any(dt == dtypes.bfloat16 for dt, _ in used_dtypes):
      prefix.append("#include <cuda_bf16.h>")
    prefix += [
      self.render_vector_prefix(dt, count)
      for dt, count in used_dtypes
      if (count in (4, 8) and dt in {dtypes.half, dtypes.bfloat16}) or (count in (2, 4, 8, 16) and dt in dtypes.fp8s)
    ]
    dt_map_in = {dtypes.f32: "tf32", dtypes.f16: "f16", dtypes.bf16: "bf16", dtypes.fp8e4m3: "e4m3", dtypes.fp8e5m2: "e5m2"}
    dt_map_out = {dtypes.f32: "f32", dtypes.f16: "f16"}
    for name, (N, M, K), dtype_in, dtype_out, upcast_sizes in wmma_args(uops):
      wmma_dtypes = [self._render_dtype(dtype, size, AddrSpace.REG) for dtype, size in zip([dtype_in, dtype_in, dtype_out], upcast_sizes)]
      n_operands = [size * dtype.itemsize // 4 for dtype, size in zip([dtype_in, dtype_in, dtype_out], upcast_sizes)]  # 4 => CUDA reg size in bytes
      operands = [f"%{i}" for i in range(sum(n_operands))]

      # mma operands => {c}, {a}, {b}, {c}
      prefix.append(f"""__device__ {wmma_dtypes[2]} __{name}({wmma_dtypes[0]} a, {wmma_dtypes[1]} b, {wmma_dtypes[2]} c){{
  int *a_pk = (int *)(&a), *b_pk = (int *)(&b), *c_pk = (int *)(&c);
  asm("mma.sync.aligned.m{M}n{N}k{K}.row.col.{dt_map_out[dtype_out]}.{dt_map_in[dtype_in]}.{dt_map_in[dtype_in]}.{dt_map_out[dtype_out]}"
      "{{{", ".join(operands[: n_operands[2]])}}}, {{{", ".join(operands[n_operands[2] : n_operands[2] + n_operands[0]])}}},"
      "{{{", ".join(operands[-n_operands[1] :])}}}, {{{", ".join(operands[: n_operands[2]])}}};"
    : {", ".join([f'"+r"(c_pk[{i}])' for i in range(n_operands[2])])}
    : {", ".join([f'"r"(a_pk[{i}])' for i in range(n_operands[0])])}, {", ".join([f'"r"(b_pk[{i}])' for i in range(n_operands[1])])});
  return c;\n}}""")

    return super().render_kernel(function_name, kernel, bufs, uops, prefix=prefix)

  def supported_dtypes(self):
    ver = int(self.target.arch[3:])
    return {
      d
      for d in super().supported_dtypes()
      if (d != dtypes.half or ver >= 53)
      and (d != dtypes.bfloat16 or ver >= 80)
      and (d not in dtypes.fp8_ocp or ver >= 89)
      and d not in dtypes.fp8_fnuz
    }


class NVCCRenderer(CUDARenderer):
  def __init__(self, target: Target):
    super().__init__(target, use_nvcc=True)
