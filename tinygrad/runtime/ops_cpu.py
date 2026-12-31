from __future__ import annotations
import platform, ctypes, struct
from tinygrad.helpers import OSX, unwrap, cpu_profile
from tinygrad.device import Compiled, Program, HostAllocator, BufferSpec
from tinygrad.renderer import TinyELF
from tinygrad.runtime.support.c import DLL
from tinygrad.renderer.cstyle import ClangRenderer
from tinygrad.runtime.support.elf import jit_loader
from tinygrad.runtime.autogen import libc


class CPUProgram(Program["CPUDevice"]):
  rt_lib, libm = DLL("rt", "System" if OSX else "gcc_s"), DLL("m", "m")

  def __init__(self, dev: CPUDevice, obj: TinyELF, links: dict[str, CPUProgram]):
    self.dev, self.name, self.signature, self.profile_key, self.links = dev, obj.name, obj.signature, obj.profile_key, links
    self.packer = struct.Struct("".join(unwrap(dt.fmt) for _, dt in TinyELF.iter_sig(self.signature)))
    self.buf = dev.allocator.alloc(len(obj.lib), BufferSpec(nolru=True))
    loaded = jit_loader(obj.lib, base=self.buf.buf, link_libs=list(DLL._loaded_.values()), link_syms={n: p.buf.buf for n, p in links.items()})
    unwrap(self.buf.host)[: len(loaded)] = loaded

    # Apple silicon requires separate write and execute permissions.
    libc.mprotect(ctypes.c_void_p(self.buf.buf), len(obj.lib), libc.PROT_READ | libc.PROT_EXEC)

    # libSystem and libgcc_s export the compiler's instruction cache flush routine.
    if "rt" in DLL._loaded_:
      CPUProgram.rt_lib["__clear_cache"](ctypes.c_void_p(self.buf.buf), ctypes.c_void_p(self.buf.buf + len(loaded)))
    else:
      libc.msync(ctypes.c_void_p(self.buf.buf), len(loaded), libc.MS_SYNC | libc.MS_INVALIDATE)

    self.fxn = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(self.buf.buf)

  def __call__(
    self,
    *args: int,
    global_size: tuple[int, int, int] = (1, 1, 1),
    local_size: tuple[int, int, int] = (1, 1, 1),
    wait: bool = False,
    timeout: int | None = None,
  ) -> float | None:
    kernargs = ctypes.create_string_buffer(len(args) * 8)
    self.packer.pack_into(kernargs, 0, *args)
    with cpu_profile(self.name, self.dev.device, profile_key=self.profile_key) as prof:
      self.fxn(kernargs)
    return float(unwrap(prof.en) - prof.st) * 1e-6 if wait else None


class CPUDevice(Compiled):
  renderers = [ClangRenderer]

  def __init__(self, device: str = ""):
    arch = {"amd64": "x86_64", "aarch64": "arm64"}.get(m := platform.machine().lower(), m) + ",native"
    super().__init__(device, HostAllocator(self), CPUProgram, arch=arch, props={"copy": 0, "hcq": "CLANG"})
