import json
import math
import os
import pathlib

from tinygrad.dtype import dtypes
from tinygrad.engine.jit import TinyJit
from tinygrad.nn import state
from tinygrad.tensor import Tensor
from tinygrad.uop.ops import UOp, resolve, smax, ssimplify

from tinygrad.models.quantized import dequantize_row, quantized_linear


def _normalize_key(key: str) -> str | None:
  if key.startswith(("vision_tower", "vision_adapter", "vision_projection")):
    return None
  if key.startswith("language_model.model."):
    return "model." + key[len("language_model.model.") :]
  if key.startswith("language_model.lm_head."):
    return "lm_head." + key[len("language_model.lm_head.") :]
  if key.startswith("model.language_model."):
    return "model." + key[len("model.language_model.") :]
  if key.startswith(("model.", "lm_head.")):
    return key
  return None


def load_weights(model_dir: str, device: str = "CUDA") -> dict[str, Tensor]:
  model_dir = pathlib.Path(model_dir)
  index = json.loads((model_dir / "model.safetensors.index.json").read_text())
  by_shard: dict[str, list[tuple[str, str]]] = {}
  for raw_key, shard in index["weight_map"].items():
    key = _normalize_key(raw_key)
    if key is not None:
      by_shard.setdefault(shard, []).append((raw_key, key))

  weights: dict[str, Tensor] = {}
  for shard, items in by_shard.items():
    source, data_start, metadata = state.safe_load_metadata(Tensor(model_dir / shard))
    for raw_key, key in items:
      info = metadata[raw_key]
      start, end = info["data_offsets"]
      dtype = state.safe_dtypes[info["dtype"]]
      shape = tuple(info["shape"])
      view = source[data_start + start : data_start + end].bitcast(dtype).reshape(shape).to(device)
      if dtype == dtypes.bfloat16 and not key.endswith((".scales", ".biases")):
        view = view.cast(dtypes.float32)
      weights[key] = view.realize()
    del source
  return weights


def _rms_norm(x: Tensor, weight: Tensor | None, eps: float) -> Tensor:
  x = x.cast(dtypes.float32)
  y = x * ((x * x).mean(axis=-1, keepdim=True) + eps).rsqrt()
  return y * weight.cast(dtypes.float32) if weight is not None else y


def _centered_rms_norm(x: Tensor, weight: Tensor, eps: float, materialize: bool = False) -> Tensor:
  x = x.cast(dtypes.float32)
  y = x * ((x * x).mean(axis=-1, keepdim=True) + eps).rsqrt()
  y = y * (1.0 + weight.cast(dtypes.float32))
  return y.clone() if materialize else y


def _update_cache(cache: Tensor, value: Tensor, start_pos: int | UOp, dim: int) -> Tensor:
  def store(c: Tensor, v: Tensor, pos: int | UOp):
    bounds = tuple((pos, pos + v.shape[dim]) if i == dim else None for i in range(c.ndim))
    return c.shrink(bounds).uop.store(v.cast(c.dtype).uop)

  return Tensor(cache.uop.after(store(cache, value, start_pos)))


def _cache_prefix(cache: Tensor, start_pos: int | UOp, n_tokens: int | UOp, dim: int) -> Tensor:
  end = ssimplify(smax(start_pos) + n_tokens)
  return cache.shrink(tuple((0, end) if i == dim else None for i in range(cache.ndim)))


def _causal_mask(x: Tensor, start_pos: int | UOp, window: int = 0, causal: bool = True) -> Tensor | None:
  seq_len = x.shape[1]
  if not window and (not causal or not resolve(seq_len != 1)):
    return None
  sp = Tensor.stack(Tensor(start_pos)).reshape(-1, 1, 1, 1)
  q_pos = sp + Tensor.arange(seq_len).reshape(1, 1, seq_len, 1) if causal else sp
  k_pos = Tensor.arange(ssimplify(smax(start_pos) + seq_len)).reshape(1, 1, 1, -1)
  valid = (k_pos <= q_pos) if causal else (k_pos < sp + seq_len)
  if window:
    valid = valid & (k_pos > q_pos - window)
  return valid.where(0.0, -math.inf).cast(x.dtype)


class _LayerCache:
  __slots__ = ("kv",)

  def __init__(self):
    self.kv: Tensor | None = None


class MuseGlimmerCache:
  def __init__(self, num_layers: int):
    self.layers = [_LayerCache() for _ in range(num_layers)]
    self.pos = 0


class MuseGlimmer:
  def __init__(
    self,
    config: dict,
    weights: dict[str, Tensor],
    device: str = "CUDA",
    max_context: int | None = None,
    chunk_size: int = 256,
  ):
    root = dict(config)
    cfg = {**root, **root["text_config"]} if isinstance(root.get("text_config"), dict) else root

    self.device = device
    self.hidden_size = int(cfg.get("hidden_size", 6656))
    self.num_hidden_layers = int(cfg.get("num_hidden_layers", 52))
    self.intermediate_size = int(cfg.get("intermediate_size", 19968))
    self.num_attention_heads = int(cfg.get("num_attention_heads", 32))
    self.num_key_value_heads = int(cfg.get("num_key_value_heads", 2))
    self.head_dim = int(cfg.get("head_dim", 128))
    self.vocab_size = int(cfg.get("vocab_size", 202048))
    self.rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-5))
    self.post_norm_eps = float(cfg.get("post_norm_eps", 1e-8))
    self.sliding_window = int(cfg.get("sliding_window", 2048))
    self.qk_scale_factor = float(cfg.get("qk_scale_factor", 3.87))
    self.output_multiplier = float(cfg.get("output_multiplier", 0.19611613513818404))
    self.final_logit_softcapping = float(cfg.get("final_logit_softcapping", 20.0))
    self.max_context = int(max_context if max_context is not None else os.environ.get("MAX_CONTEXT", 1536))
    self.chunk_size = int(chunk_size)

    rope_parameters = cfg.get("rope_parameters") or {}
    rope_theta = float(rope_parameters.get("rope_theta", cfg.get("rope_theta", 500000.0)))
    layer_types = cfg.get("layer_types")
    if layer_types is None:
      pattern = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
      layer_types = (pattern * (self.num_hidden_layers // 4 + 1))[: self.num_hidden_layers]
    elif len(layer_types) != self.num_hidden_layers:
      raise ValueError(f"layer_types has {len(layer_types)} entries, expected {self.num_hidden_layers}")
    layer_rope_theta = cfg.get("layer_rope_theta")
    if layer_rope_theta is None:
      layer_rope_theta = [0.0 if t == "full_attention" else rope_theta for t in layer_types]
    elif len(layer_rope_theta) != self.num_hidden_layers:
      raise ValueError(f"layer_rope_theta has {len(layer_rope_theta)} entries, expected {self.num_hidden_layers}")

    quant = cfg.get("quantization") or cfg.get("quantization_config") or {}
    self.group_size = int(quant.get("group_size", 64))
    self.bits = int(quant.get("bits", 4))

    self.weights: dict[str, Tensor] = {}
    for key, value in weights.items():
      normalized = _normalize_key(key)
      if normalized is not None:
        self.weights[normalized] = value

    self.layers = []
    for i in range(self.num_hidden_layers):
      layer_type = layer_types[i]
      theta = float(layer_rope_theta[i])
      self.layers.append({
        "prefix": f"model.layers.{i}",
        "sliding": layer_type == "sliding_attention",
        "theta": theta,
        "use_rope": layer_type != "full_attention" and theta != 0.0,
      })
    self._inv_freq: dict[float, Tensor] = {}
    self._rope_tables: dict[float, tuple[Tensor, Tensor]] = {}

  def make_cache(self) -> MuseGlimmerCache:
    return MuseGlimmerCache(self.num_hidden_layers)

  def _qlinear(self, x: Tensor, prefix: str) -> Tensor:
    w = self.weights[prefix + ".weight"]
    scales = self.weights[prefix + ".scales"]
    biases = self.weights[prefix + ".biases"]
    return quantized_linear(x, w, scales, biases, self.group_size, self.bits, dtype=dtypes.float32)

  def _get_inv_freq(self, theta: float) -> Tensor:
    inv_freq = self._inv_freq.get(theta)
    if inv_freq is None:
      values = [1.0 / (theta ** (i / self.head_dim)) for i in range(0, self.head_dim, 2)]
      inv_freq = Tensor(values, device=self.device, dtype=dtypes.float32).realize()
      self._inv_freq[theta] = inv_freq
    return inv_freq

  def _get_rope_table(self, theta: float) -> tuple[Tensor, Tensor]:
    table = self._rope_tables.get(theta)
    if table is None:
      positions = Tensor.arange(self.max_context + self.chunk_size, dtype=dtypes.float32).to(self.device)
      angles = positions.unsqueeze(1) * self._get_inv_freq(theta).unsqueeze(0)
      emb = angles.cat(angles, dim=-1)
      table = (emb.cos().realize(), emb.sin().realize())
      self._rope_tables[theta] = table
    return table

  def _apply_rope(self, q: Tensor, k: Tensor, start_pos: int | UOp, theta: float, scalar: bool = False) -> tuple[Tensor, Tensor]:
    if scalar:
      seq_len = 1
      pos = Tensor(start_pos).cast(dtypes.float32)
      angles = self._get_inv_freq(theta) * pos
      emb = angles.cat(angles, dim=-1).reshape(1, 1, 1, self.head_dim)
      cos, sin = emb.cos(), emb.sin()
    else:
      cos_table, sin_table = self._get_rope_table(theta)
      seq_len = q.shape[2]
      cos = cos_table[start_pos : start_pos + seq_len].reshape(1, 1, seq_len, self.head_dim)
      sin = sin_table[start_pos : start_pos + seq_len].reshape(1, 1, seq_len, self.head_dim)
    half = self.head_dim // 2

    def rotate(x: Tensor) -> Tensor:
      x1, x2 = x[..., :half], x[..., half:]
      return x * cos + (-x2).cat(x1, dim=-1) * sin

    return rotate(q), rotate(k)

  def _embed(self, tokens: Tensor) -> Tensor:
    prefix = "model.embed_tokens"
    ids = tokens.reshape(-1)
    packed = self.weights[prefix + ".weight"][ids]
    scales = self.weights[prefix + ".scales"][ids]
    biases = self.weights[prefix + ".biases"][ids]
    rows = dequantize_row(packed, scales, biases, self.group_size, self.bits, dtype=dtypes.float32)
    return rows.reshape(1, tokens.shape[1], self.hidden_size)

  def _attention(self, x: Tensor, layer: dict, cache: _LayerCache, start_pos: int | UOp, full_cache: bool = False) -> Tensor:
    prefix = layer["prefix"] + ".self_attn."
    h, kv, hd = self.num_attention_heads, self.num_key_value_heads, self.head_dim
    batch, seq_len, _ = x.shape
    q = self._qlinear(x, prefix + "q_proj").reshape(batch, seq_len, h, hd)
    k = self._qlinear(x, prefix + "k_proj").reshape(batch, seq_len, kv, hd)
    v = self._qlinear(x, prefix + "v_proj").reshape(batch, seq_len, kv, hd)

    q = _rms_norm(q, None, self.rms_norm_eps) * self.qk_scale_factor
    k = _rms_norm(k, None, self.rms_norm_eps)

    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    if layer["use_rope"]:
      q, k = self._apply_rope(q, k, start_pos, layer["theta"], scalar=full_cache)

    if cache.kv is None:
      cache.kv = Tensor.zeros(2, batch, kv, self.max_context, hd, dtype=dtypes.float32, device=x.device).realize()

    cache_kv = _update_cache(cache.kv, Tensor.stack(k, v), start_pos, 3)
    if full_cache:
      k_all, v_all = cache_kv[0], cache_kv[1]
      pos = Tensor(start_pos).reshape(1, 1, 1, 1)
      positions = Tensor.arange(self.max_context).reshape(1, 1, 1, -1)
      valid = positions <= pos
      if layer["sliding"] and self.max_context > self.sliding_window:
        valid = valid & (positions > pos - self.sliding_window)
      mask = valid.where(0.0, -math.inf).cast(x.dtype)
    else:
      cache_kv = _cache_prefix(cache_kv, start_pos, seq_len, 3)
      k_all, v_all = cache_kv[0], cache_kv[1]
      mask = _causal_mask(x, start_pos, self.sliding_window if layer["sliding"] else 0)
    out = q.scaled_dot_product_attention(k_all, v_all, attn_mask=mask, is_causal=False, enable_gqa=True)
    out = out.transpose(1, 2).reshape(batch, seq_len, h * hd).clone()
    gate = self._qlinear(x, prefix + "gate_proj").clone()
    out = (out * gate.sigmoid()).clone()
    return self._qlinear(out, prefix + "o_proj")

  def _layer(self, x: Tensor, layer: dict, cache: _LayerCache, start_pos: int | UOp, full_cache: bool = False) -> Tensor:
    prefix = layer["prefix"]
    residual = x
    h = _centered_rms_norm(x, self.weights[prefix + ".input_layernorm.weight"], self.rms_norm_eps, materialize=True)
    h = self._attention(h, layer, cache, start_pos, full_cache)
    h = _centered_rms_norm(h, self.weights[prefix + ".post_attention_layernorm.weight"], self.post_norm_eps)
    x = residual + h

    residual = x
    h = _centered_rms_norm(x, self.weights[prefix + ".pre_feedforward_layernorm.weight"], self.rms_norm_eps, materialize=True)
    gate = self._qlinear(h, prefix + ".mlp.gate_proj").clone()
    h = gate.silu() * self._qlinear(h, prefix + ".mlp.up_proj")
    h = self._qlinear(h, prefix + ".mlp.down_proj")
    h = _centered_rms_norm(h, self.weights[prefix + ".post_feedforward_layernorm.weight"], self.post_norm_eps)
    return residual + h

  def forward(self, tokens: Tensor, start_pos: int | UOp, cache: MuseGlimmerCache | None = None, full_cache: bool = False) -> Tensor:
    if cache is None:
      cache = self.make_cache()
    h = _rms_norm(self._embed(tokens), None, self.rms_norm_eps)
    for layer, layer_cache in zip(self.layers, cache.layers, strict=True):
      h = self._layer(h, layer, layer_cache, start_pos, full_cache)

    h = _rms_norm(h, self.weights.get("model.norm.weight"), self.rms_norm_eps)
    logits = self._qlinear(h[:, -1:, :], "lm_head").reshape(self.vocab_size)
    logits = logits * self.output_multiplier
    cap = self.final_logit_softcapping
    return (logits / cap).tanh() * cap

  def _token_tensor(self, token_ids: int | list[int]) -> Tensor:
    ids = [int(token_ids)] if isinstance(token_ids, int) else [int(i) for i in token_ids]
    return Tensor([ids], device=self.device, dtype=dtypes.int32)

  def prefill(self, token_ids: list[int], cache: MuseGlimmerCache | None = None) -> Tensor:
    if cache is None:
      cache = self.make_cache()
    tokens = self._token_tensor(token_ids)
    logits = self.forward(tokens, int(cache.pos), cache).realize()
    cache.pos += len(token_ids)
    return logits

  def step(self, token_id: int, cache: MuseGlimmerCache | None = None) -> Tensor:
    if cache is None:
      cache = self.make_cache()
    tokens = self._token_tensor(int(token_id))
    logits = self.forward(tokens, int(cache.pos), cache).realize()
    cache.pos += 1
    return logits


class MuseGlimmerSession:
  def __init__(self, model: MuseGlimmer):
    self.model = model
    self.cache = model.make_cache()
    self.max_context = model.max_context
    self.chunk_size = model.chunk_size
    self.decode_jit = TinyJit(self._decode_forward)
    self.v_pos = UOp.variable("start_pos", 0, self.max_context - 1)
    self.v_token = UOp.variable("token_id", 0, self.model.vocab_size - 1)

  def _decode_forward(self, token_id: UOp, start_pos: UOp) -> Tensor:
    tokens = Tensor(token_id, dtype=dtypes.int32).reshape(1, 1)
    return self.model.forward(tokens, start_pos, self.cache, full_cache=True)

  def prefill(self, token_ids: list[int], start_pos: int = 0) -> Tensor:
    if not token_ids:
      raise ValueError("empty prompt")
    logits = None
    pos = start_pos
    for i in range(0, len(token_ids), self.chunk_size):
      chunk = token_ids[i : i + self.chunk_size]
      if pos + len(chunk) > self.max_context:
        raise ValueError(f"prompt exceeds max_context={self.max_context}")
      self.cache.pos = pos
      logits = self.model.prefill(chunk, self.cache)
      pos += len(chunk)
    return logits

  def decode(self, token_id: int, start_pos: int) -> Tensor:
    if start_pos >= self.max_context:
      raise ValueError(f"generation exceeds max_context={self.max_context}")
    return self.decode_jit(self.v_token.bind(token_id), self.v_pos.bind(start_pos)).realize()

  def warmup(self):
    from tinygrad.helpers import BEAM

    prev = BEAM.value
    BEAM.value = max(prev, int(os.environ.get("DECODE_BEAM", "16")))
    try:
      for pos in range(10):
        self.decode(pos & 1, pos)
    finally:
      BEAM.value = prev
