from tinygrad.tensor import Tensor
from tinygrad.dtype import DTypeLike, dtypes, to_dtype


def _dequantize(packed: Tensor, scales: Tensor, biases: Tensor, group_size: int, bits: int) -> Tensor:
  if bits <= 0 or 32 % bits != 0:
    raise ValueError(f"bits must be a positive divisor of 32, got {bits}")
  elems_per_word = 32 // bits
  if group_size % elems_per_word != 0:
    raise ValueError(f"group_size must be a multiple of {elems_per_word} for {bits}-bit quantization, got {group_size}")
  if packed.shape[-1] % (group_size // elems_per_word) != 0:
    raise ValueError(f"packed last dimension {packed.shape[-1]} is not a multiple of {group_size // elems_per_word}")

  mask = (1 << bits) - 1
  parts = [(packed >> (bits * i)) & mask for i in range(elems_per_word)]
  unpacked = parts[0].stack(*parts[1:], dim=-1) if len(parts) > 1 else parts[0].unsqueeze(-1)
  n_groups = packed.shape[-1] // (group_size // elems_per_word)
  in_features = packed.shape[-1] * elems_per_word
  unpacked = unpacked.reshape(*packed.shape[:-1], n_groups, group_size)

  dequant = unpacked.cast(dtypes.float32) * scales.cast(dtypes.float32).unsqueeze(-1)
  dequant = dequant + biases.cast(dtypes.float32).unsqueeze(-1)
  return dequant.reshape(*packed.shape[:-1], in_features)


def dequantize_row(packed: Tensor, scales: Tensor, biases: Tensor, group_size: int = 64, bits: int = 4, dtype: DTypeLike = dtypes.float32) -> Tensor:
  return _dequantize(packed, scales, biases, group_size, bits).cast(dtype)


def quantized_linear(
  x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor, group_size: int = 64, bits: int = 4, dtype: DTypeLike | None = None
) -> Tensor:
  out_dtype = x.dtype if dtype is None else to_dtype(dtype)
  dequant = _dequantize(weight, scales, biases, group_size, bits)
  out = (x.cast(dtypes.float32).unsqueeze(-2) * dequant).sum(-1, dtype=dtypes.float32)
  return out.cast(out_dtype) if out.dtype != out_dtype else out
