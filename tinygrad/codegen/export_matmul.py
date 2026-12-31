import argparse
import re

from tinygrad import Device, Tensor, dtypes
from tinygrad.codegen import to_program
from tinygrad.helpers import Context
from tinygrad.uop import Ops


def main():
  parser = argparse.ArgumentParser(description="Export a CUDA matmul kernel for A[M,K] @ B[K,N].")
  for name in ("m", "n", "k"):
    parser.add_argument(name, type=int)
  parser.add_argument("--arch", default="sm_120", help="CUDA target, for example sm_80 or sm_120")
  parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32", "int8"), default="float16")
  parser.add_argument("--emit", choices=("ptx", "cuda"), default="ptx")
  args = parser.parse_args()
  if min(args.m, args.n, args.k) < 1:
    parser.error("m, n, and k must be positive")
  if not re.fullmatch(r"sm_[0-9]{2,3}", args.arch):
    parser.error("--arch must be a CUDA target such as sm_80 or sm_120")

  dtype = getattr(dtypes, args.dtype)
  accum = dtypes.int32 if dtype == dtypes.int8 else dtypes.float32
  renderer = "PTX" if args.emit == "ptx" else "CUDA"
  with Context(DEV=f"CUDA:{renderer}:{args.arch}", ALLOW_DEVICE_USAGE=0, BEAM=0):
    a = Tensor.empty(args.m, args.k, dtype=dtype)
    b = Tensor.empty(args.k, args.n, dtype=dtype)
    (sink,) = [call.body for call in a.matmul(b, dtype=accum).schedule_linear().src if call.body.op is Ops.SINK]
    program = to_program(sink, Device.renderer_for("CUDA"))
  print((program.src[3].arg.decode() if args.emit == "ptx" else program.src[2].arg).rstrip())


if __name__ == "__main__":
  main()
