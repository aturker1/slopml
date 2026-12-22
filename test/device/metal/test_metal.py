import gc, unittest
from unittest.mock import patch
import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.uop import Ops
from tinygrad.device import Device, Buffer, BufferSpec
from tinygrad.renderer import CompileError
from tinygrad.helpers import Context

if Device.DEFAULT == "METAL":
  from tinygrad.runtime.ops_metal import MetalAllocator, MetalCompiler


@unittest.skipIf(Device.DEFAULT != "METAL", "Metal support required")
class TestMetal(unittest.TestCase):
  def test_matmul_primitive(self):
    a = Tensor.ones(4, 8, device="METAL", dtype=dtypes.float32)
    b = Tensor.ones(8, 2, device="METAL", dtype=dtypes.float32)
    mm = a @ b
    self.assertEqual(mm.uop.op, Ops.MATMUL)
    self.assertEqual((mm.uop.arg.m, mm.uop.arg.n, mm.uop.arg.k), (4, 2, 8))
    generic = (a * a).sum(-1)
    self.assertEqual(generic.uop.op, Ops.REDUCE)
    self.assertEqual(len(generic.uop.arg), 2)

  def test_matmul_int8(self):
    rng = np.random.default_rng(1)
    a_np = rng.integers(-1, 1, size=(64, 64)).astype(np.int8)
    b_np = rng.integers(-1, 1, size=(64, 64)).astype(np.int8)
    expected = a_np.astype(np.int32) @ b_np.astype(np.int32)
    a = Tensor(a_np.copy(), device="METAL", dtype=dtypes.int8).realize()
    b = Tensor(b_np.copy(), device="METAL", dtype=dtypes.int8).realize()
    for out_dtype in (dtypes.int32, dtypes.int8):
      out = a.matmul(b, dtype=out_dtype).realize()
      Device["METAL"].synchronize()
      got = out.numpy()
      np.testing.assert_array_equal(got, expected.astype(np.int8) if out_dtype is dtypes.int8 else expected)

  def test_matmul_mpp(self):
    rng = np.random.default_rng(0)
    a_np = rng.integers(-1, 2, size=(128, 128)).astype(np.float32)
    b_np = rng.integers(-1, 2, size=(128, 128)).astype(np.float32)
    expected = a_np @ b_np
    for dt in (dtypes.bfloat16, dtypes.float32):
      a = Tensor(a_np.copy(), device="METAL", dtype=dt).realize()
      b = Tensor(b_np.copy(), device="METAL", dtype=dt).realize()
      out = (a @ b).realize()
      Device["METAL"].synchronize()
      got = out.float().numpy() if dt == dtypes.bfloat16 else out.numpy()
      self.assertEqual(got.shape, (128, 128))
      np.testing.assert_array_equal(got, expected)

  def test_alloc_oom(self):
    device = Device["METAL"]
    with self.assertRaises(MemoryError):
      device.allocator.alloc(10000000000000000000)

  def test_compile_error(self):
    compiler = MetalCompiler()
    with self.assertRaises(CompileError):
      compiler.compile("this is not valid metal")

  def test_compile_success(self):
    compiler = MetalCompiler()
    ret = compiler.compile("""
#include <metal_stdlib>
  using namespace metal;
  kernel void E_4n1(device int* data0, const device int* data1, const device int* data2,
          uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {
    int val0 = *(data1+0);
    int val1 = *(data1+1);
    int val2 = *(data1+2);
    int val3 = *(data1+3);
    int val4 = *(data2+0);
    int val5 = *(data2+1);
    int val6 = *(data2+2);
    int val7 = *(data2+3);
    *(data0+0) = (val0+val4);
    *(data0+1) = (val1+val5);
    *(data0+2) = (val2+val6);
    *(data0+3) = (val3+val7);
  }
""")
    assert ret is not None

  def test_failed_newLibraryWithData(self):
    device = Device["METAL"]
    compiler = MetalCompiler()
    compiled = compiler.compile("""
#include <metal_stdlib>
kernel void r_5(device int* data0, const device int* data1, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]){
  data0[0] = 0;
}
""")
    with self.assertRaises(RuntimeError):
      compiled = compiled[:40]  # corrupt the compiled program
      device.pipeline(compiled, "r_5")

  def test_cyclic_gc_keeps_cached_storage(self):
    device = Device["METAL"]
    device.synchronize()
    gc.collect()
    allocator = MetalAllocator(device)
    with Context(LRU=1):
      # Like an LRU hit, storage predates its new Buffer and can be finalized first by cyclic GC.
      storage = allocator.alloc(4096)
      with patch.object(allocator, "alloc", return_value=storage):
        buf = Buffer("METAL", 4096, allocator=allocator, preallocate=True)
      del storage
      holder = [buf]
      holder.append(holder)
      try:
        # Intercept release so a failing test doesn't leave a freed native resource in the allocator cache.
        with patch.object(type(buf.meta), "release", autospec=True) as release:
          del buf, holder
          gc.collect()
          release.assert_not_called()
        self.assertEqual(len(allocator.cache[(4096, BufferSpec())]), 1)
      finally:
        allocator.free_cache()

  def test_multi_device_profile_synchronize(self):
    # the autorelease pool is shared by every METAL device, synchronizing one must not free the command buffers the other still profiles
    with Context(PROFILE=1):
      for _ in range(3):
        Tensor.ones(4, device="METAL:0").contiguous().realize()
        Tensor.ones(4, device="METAL:1").contiguous().realize()
        Device["METAL:1"].synchronize()
        Device["METAL:0"].synchronize()

  def test_free(self):
    size = 2**16
    device = Device["METAL"]
    device.synchronize()  # the device's timeline buffer is allocated on first use
    before = device.sysdevice.currentAllocatedSize()

    buf = device.allocator.alloc(size, BufferSpec(nolru=True))
    self.assertEqual(curr := device.sysdevice.currentAllocatedSize(), before + size, msg=f"{curr=} - {before=}")
    device.allocator.free(buf, size, BufferSpec(nolru=True))
    self.assertEqual(curr := device.sysdevice.currentAllocatedSize(), before, msg=f"{curr=} - {before=}")
