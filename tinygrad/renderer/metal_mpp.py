from collections.abc import Callable
from dataclasses import dataclass

from tinygrad.dtype import DType
from tinygrad.renderer.tc import TensorCore


@dataclass(frozen=True)
class MPPPlan:
  name: str
  dtype_in: DType
  dtype_out: DType
  m: int
  n: int
  k: int
  a_elems: int
  b_elems: int
  c_elems: int
  relaxed_precision: bool = True

  @staticmethod
  def from_tensor_core(name: str, tc: TensorCore) -> "MPPPlan":
    n, m, k = tc.dims
    return MPPPlan(
      name=name,
      dtype_in=tc.dtype_in,
      dtype_out=tc.dtype_out,
      m=m,
      n=n,
      k=k,
      a_elems=2 ** len(tc.frag_a[1]),
      b_elems=2 ** len(tc.frag_b[1]),
      c_elems=2 ** len(tc.frag_c[1]),
    )


class MPPCodegen:
  def __init__(self, plan: MPPPlan, render_dtype: Callable[[DType], str], render_vec: Callable[[DType, int], str]):
    self.plan = plan
    self.render_dtype = render_dtype
    self.render_vec = render_vec
    self.lines: list[str] = []

  def line(self, text: str = "", indent: int = 0) -> None:
    self.lines.append("  " * indent + text)

  def emit(self, epilogue: Callable[[str], list[str]] | None = None) -> str:
    p = self.plan
    a_type, b_type, c_type = (
      self.render_vec(p.dtype_in, p.a_elems),
      self.render_vec(p.dtype_in, p.b_elems),
      self.render_vec(p.dtype_out, p.c_elems),
    )
    in_elem, out_elem = self.render_dtype(p.dtype_in), self.render_dtype(p.dtype_out)

    self.line(f"static inline {c_type} __{p.name}({a_type} a, {b_type} b, {c_type} c) {{")
    self.line(
      "constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor("
      f"{p.m}, {p.n}, {p.k}, false, false, {str(p.relaxed_precision).lower()}, "
      "mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);",
      1,
    )
    self.line("mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;", 1)
    self.line(f"auto ca = op.template get_left_input_cooperative_tensor<{in_elem}, {in_elem}, {out_elem}>();", 1)
    self.line(f"auto cb = op.template get_right_input_cooperative_tensor<{in_elem}, {in_elem}, {out_elem}>();", 1)
    self.line(
      "auto cc = op.template get_destination_cooperative_tensor<"
      "metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, "
      f"{out_elem}>();",
      1,
    )
    for coop, src, count in (("ca", "a", p.a_elems), ("cb", "b", p.b_elems), ("cc", "c", p.c_elems)):
      self.line("#pragma unroll", 1)
      self.line(f"for (int i = 0; i < {count}; ++i) {coop}[i] = {src}[i];", 1)
    self.line("op.run(ca, cb, cc);", 1)
    if epilogue is not None:
      for line in epilogue("cc"):
        self.line(line, 1)
    self.line(f"{c_type} out;", 1)
    self.line("#pragma unroll", 1)
    self.line(f"for (int i = 0; i < {p.c_elems}; ++i) out[i] = cc[i];", 1)
    self.line("return out;", 1)
    self.line("}")
    return "\n".join(self.lines)
