import ctypes
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tinygrad import Device, Tensor, TinyJit, dtypes
from tinygrad.codegen import to_program
from tinygrad.helpers import Context, Target
from tinygrad.renderer.ptx import PTXRenderer
from tinygrad.runtime.autogen import cuda
from tinygrad.uop import Ops


class TestCUDACodegen(unittest.TestCase):
  def test_default_device(self):
    self.assertEqual(Device.DEFAULT, "CUDA")
    with Context(DEV="METAL"), self.assertRaisesRegex(RuntimeError, "not a supported compute backend"):
      Tensor.ones(1)

  def test_explicit_matmul(self):
    with Context(DEV="CUDA:PTX:sm_80", BEAM=0, TC=1):
      a = Tensor.empty(16, 16, dtype=dtypes.half)
      b = Tensor.empty(16, 16, dtype=dtypes.half)
      out = a.matmul(b, dtype=dtypes.float32)
      self.assertIs(out.uop.op, Ops.MATMUL)
      self.assertIs((a * a).sum(-1, dtype=dtypes.float32).uop.op, Ops.REDUCE)
      (sink,) = [call.body for call in out.schedule_linear().src if call.body.op is Ops.SINK]
      program = to_program(sink, PTXRenderer(Target("CUDA", "PTX", "sm_80")))
      self.assertIn("mma.sync", program.src[2].arg)
      self.assertIn(b".target sm_80", program.src[3].arg)


class TestHostStaging(unittest.TestCase):
  def test_array_storage_without_device_usage(self):
    with Context(ALLOW_DEVICE_USAGE=0):
      self.assertEqual(Tensor([1, 2, 3], device="NPY").tolist(), [1, 2, 3])

  def test_file_and_array_inputs(self):
    with TemporaryDirectory() as directory:
      path = Path(directory) / "input"
      path.write_bytes(b"abcdef")
      disk = Tensor(path)[1:-1].to("CPU")
      host = Tensor([1, 2, 3, 4], device="CPU", dtype=dtypes.uint8)
      self.assertEqual((disk + host).tolist(), [99, 101, 103, 105])


class TestCUDARuntime(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    try:
      status = cuda.cuInit(0)
    except AttributeError as e:
      raise unittest.SkipTest("CUDA driver unavailable") from e
    count = ctypes.c_int()
    if status or cuda.cuDeviceGetCount(ctypes.byref(count)) or not count.value:
      raise unittest.SkipTest("No CUDA device available")

  def test_jit_and_host_round_trip(self):
    import numpy as np

    @TinyJit
    def twice(x):
      return (x + x).realize()

    for data in ([1, 2, 3], np.array([4, 5, 6], dtype=np.int32), [7, 8, 9]):
      out = twice(Tensor(data, dtype=dtypes.int32).realize())
      self.assertEqual(out.tolist(), [2 * int(x) for x in data])

  def test_unaligned_file_to_cuda(self):
    with TemporaryDirectory() as directory:
      path = Path(directory) / "input"
      path.write_bytes(b"abcdef")
      self.assertEqual(Tensor(path)[1:-1].to("CUDA").tolist(), [98, 99, 100, 101])

  def test_centered_norm_weight_load(self):
    from tinygrad.models.muse_glimmer import _centered_rms_norm, load_weights
    from tinygrad.nn.state import safe_save

    name = "model.layers.0.input_layernorm.weight"
    with TemporaryDirectory() as directory:
      path = Path(directory)
      safe_save({name: Tensor([0.0, 0.5], dtype=dtypes.bfloat16)}, str(path / "norm.safetensors"))
      (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {name: "norm.safetensors"}}))
      weights = load_weights(directory)
      self.assertEqual(_centered_rms_norm(Tensor([1.0, 1.0]), weights[name], eps=0.0).tolist(), [1.0, 1.5])

  def test_int8_matmul(self):
    import numpy as np

    rng = np.random.default_rng(1)
    a, b = (rng.integers(-2, 3, size=(32, 32), dtype=np.int8) for _ in range(2))
    out = Tensor(a).matmul(Tensor(b), dtype=dtypes.int32)
    np.testing.assert_array_equal(out.numpy(), a.astype(np.int32) @ b.astype(np.int32))
