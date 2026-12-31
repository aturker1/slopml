import argparse
import datetime
import json
import os
import random
import re

import numpy as np


def load_tokenizer(model_dir):
  try:
    from transformers import AutoTokenizer

    try:
      return AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    except Exception:
      pass
  except ImportError:
    pass
  return _FallbackTokenizer(model_dir)


class _FallbackTokenizer:
  def __init__(self, model_dir):
    from tokenizers import Tokenizer

    self._tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    config_path = os.path.join(model_dir, "tokenizer_config.json")
    config = {}
    if os.path.exists(config_path):
      with open(config_path) as f:
        config = json.load(f)
    self.bos_token = config.get("bos_token", "<|begin_of_text|>")
    self.eos_token = config.get("eos_token", "<|end_of_text|>")
    self.eos_token_id = self._tok.token_to_id(self.eos_token)
    self.name_or_path = model_dir
    template_path = os.path.join(model_dir, "chat_template.jinja")
    self.chat_template = None
    if os.path.exists(template_path):
      with open(template_path) as f:
        template = f.read()
      # transformers treats {% generation %} as a metadata marker.
      template = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", template)
      from jinja2 import Environment

      env = Environment(trim_blocks=False, lstrip_blocks=False)
      self.chat_template = env.from_string(template)

  def encode(self, text, add_special_tokens=True):
    return self._tok.encode(text, add_special_tokens=add_special_tokens).ids

  def decode(self, ids, skip_special_tokens=False):
    return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

  def convert_tokens_to_ids(self, token):
    return self._tok.token_to_id(token)

  def token_to_id(self, token):
    return self._tok.token_to_id(token)

  def apply_chat_template(
    self,
    messages,
    tokenize=True,
    add_generation_prompt=False,
    return_dict=False,
    **kwargs,
  ):
    if self.chat_template is None:
      raise ValueError("tokenizer has no chat template")
    text = self.chat_template.render(
      messages=messages,
      add_generation_prompt=add_generation_prompt,
      bos_token=self.bos_token,
      strftime_now=lambda fmt: datetime.datetime.now().strftime(fmt),
      **kwargs,
    )
    if not tokenize:
      return text
    return self.encode(text, add_special_tokens=False)


def _messages(prompt):
  if isinstance(prompt, str):
    return [{"role": "user", "content": prompt}]
  if isinstance(prompt, dict):
    return [prompt]
  return list(prompt)


def format_prompt(tokenizer, prompt, **kwargs):
  kwargs.setdefault("reasoning_effort", "low")
  ids = tokenizer.apply_chat_template(
    _messages(prompt),
    tokenize=True,
    add_generation_prompt=True,
    return_dict=False,
    **kwargs,
  )
  if isinstance(ids, dict):
    ids = ids["input_ids"]
  if ids and isinstance(ids[0], (list, tuple)):
    ids = ids[0]
  return list(ids)


def _logits_1d(logits):
  if hasattr(logits, "numpy"):
    arr = logits.numpy()
  else:
    arr = np.asarray(logits)
  arr = np.asarray(arr, dtype=np.float64)
  while arr.ndim > 1:
    arr = arr[-1]
  if arr.ndim != 1:
    raise ValueError(f"expected 1-D logits, got shape {arr.shape}")
  return arr


def _uniform(rng):
  if rng is None:
    return float(np.random.random())
  if isinstance(rng, random.Random):
    return rng.random()
  return float(rng.random())


def _softmax(logits):
  shifted = logits - np.max(logits)
  exps = np.exp(shifted)
  return exps / np.sum(exps)


def sample_next(logits, temperature=0.0, top_k=None, top_p=None, rng=None):
  if temperature <= 0:
    arr = logits.numpy() if hasattr(logits, "numpy") else np.asarray(logits)
    while arr.ndim > 1:
      arr = arr[-1]
    return int(np.argmax(arr))
  arr = _logits_1d(logits)

  arr = arr / float(temperature)
  if top_p is not None and 0.0 < top_p < 1.0:
    probs = _softmax(arr)
    order = np.argsort(-probs)
    sorted_probs = probs[order]
    mass_above = np.cumsum(sorted_probs) - sorted_probs
    arr[order[mass_above >= top_p]] = -np.inf
  if top_k is not None:
    top_k = int(top_k)
    if 0 < top_k < arr.size:
      cutoff = np.partition(arr, -top_k)[-top_k]
      arr = np.where(arr >= cutoff, arr, -np.inf)

  probs = _softmax(arr)
  cdf = np.cumsum(probs)
  u = _uniform(rng)
  idx = int(np.searchsorted(cdf, u, side="right"))
  return min(idx, arr.size - 1)


def _special_id(tokenizer, text):
  for attr in ("convert_tokens_to_ids", "token_to_id"):
    fn = getattr(tokenizer, attr, None)
    if fn is None:
      continue
    try:
      value = fn(text)
    except Exception:
      continue
    if isinstance(value, int):
      return value
  return None


class AssistantDecoder:
  """Parses Muse Glimmer's `<|start|>assistant to=<recipient><|message|>...<|eom|>` protocol."""

  def __init__(self, tokenizer):
    self.tokenizer = tokenizer
    self.start = _special_id(tokenizer, "<|start|>")
    self.message = _special_id(tokenizer, "<|message|>")
    self.eom = _special_id(tokenizer, "<|eom|>")
    self.eot = _special_id(tokenizer, "<|eot|>")
    self.end = _special_id(tokenizer, "<|end_of_text|>")
    self.state = "header"
    self.header_ids: list[int] = []
    self.content_ids: list[int] = []
    self.recipient = None
    self.current_text = ""
    self.content_parts: list[str] = []
    self.reasoning_parts: list[str] = []
    self.finished = False

  def _parse_header(self):
    header = self.tokenizer.decode(self.header_ids, skip_special_tokens=True)
    match = re.search(r"to=([^\s<]+)", header)
    self.recipient = match.group(1) if match else "user"

  def _decode_current(self):
    return self.tokenizer.decode(self.content_ids, skip_special_tokens=True)

  def _finish_message(self):
    if self.state != "content":
      return
    text = self._decode_current()
    if self.recipient == "self":
      self.reasoning_parts.append(text)
    else:
      self.content_parts.append(text)
    self.state = "header"
    self.header_ids = []
    self.content_ids = []
    self.current_text = ""

  def _visible(self):
    return self.recipient != "self"

  def feed(self, token_id: int) -> str:
    if self.finished:
      return ""
    if token_id in (self.eot, self.end):
      self._finish_message()
      self.finished = True
      return ""
    if token_id == self.eom:
      self._finish_message()
      return ""
    if token_id == self.start:
      self._finish_message()
      self.state = "header"
      self.header_ids = []
      return ""
    if token_id == self.message:
      self._parse_header()
      self.state = "content"
      self.content_ids = []
      self.current_text = ""
      return ""
    if self.state == "header":
      self.header_ids.append(token_id)
      return ""
    self.content_ids.append(token_id)
    if not self._visible():
      return ""
    text = self._decode_current()
    if text.startswith(self.current_text):
      delta = text[len(self.current_text) :]
      self.current_text = text
      return delta
    self.current_text = text
    return text

  @property
  def visible_text(self) -> str:
    parts = list(self.content_parts)
    if self.state == "content" and self._visible():
      parts.append(self._decode_current())
    return "".join(parts)

  @property
  def reasoning_text(self) -> str:
    parts = list(self.reasoning_parts)
    if self.state == "content" and self.recipient == "self":
      parts.append(self._decode_current())
    return "".join(parts)


def _eos_ids(tokenizer):
  ids = set()

  def add(value):
    if isinstance(value, int):
      ids.add(value)
    elif isinstance(value, (list, tuple)):
      ids.update(int(v) for v in value if isinstance(v, int))

  add(getattr(tokenizer, "eos_token_id", None))
  model_dir = getattr(tokenizer, "name_or_path", None)
  if model_dir:
    for filename in ("generation_config.json", "config.json"):
      path = os.path.join(model_dir, filename)
      if not os.path.exists(path):
        continue
      with open(path) as f:
        config = json.load(f)
      add(config.get("eos_token_id"))
      text_config = config.get("text_config")
      if isinstance(text_config, dict):
        add(text_config.get("eos_token_id"))
      gen_config = config.get("generation_config")
      if isinstance(gen_config, dict):
        add(gen_config.get("eos_token_id"))
  return ids


def generate(model, tokenizer, prompt, max_new_tokens=32, **sampling):
  prompt_ids = format_prompt(tokenizer, prompt)
  if not prompt_ids:
    raise ValueError("prompt encoded to no tokens")
  eos_ids = _eos_ids(tokenizer)
  rng = sampling.pop("rng", None)
  if rng is None and sampling.get("temperature", 0.0) > 0:
    rng = np.random.default_rng()
  from tinygrad.models.muse_glimmer import MuseGlimmerSession

  session = MuseGlimmerSession(model)
  session.warmup()
  logits = session.prefill(prompt_ids, 0)
  decoder = AssistantDecoder(tokenizer)
  generated = []
  pos = len(prompt_ids)
  for _ in range(max_new_tokens):
    next_id = sample_next(logits, rng=rng, **sampling)
    if next_id in eos_ids:
      decoder.feed(next_id)
      break
    generated.append(next_id)
    decoder.feed(next_id)
    logits = session.decode(next_id, pos)
    pos += 1
  all_ids = prompt_ids + generated
  return all_ids, decoder.visible_text


def main(argv=None):
  parser = argparse.ArgumentParser(description="Generate with Muse-Glimmer")
  parser.add_argument("model_dir")
  parser.add_argument("prompt")
  parser.add_argument("--max-new-tokens", type=int, default=32)
  parser.add_argument("--temperature", type=float, default=0.0)
  parser.add_argument("--top-k", type=int, default=None)
  parser.add_argument("--top-p", type=float, default=None)
  parser.add_argument("--seed", type=int, default=None)
  args = parser.parse_args(argv)

  from tinygrad.models.muse_glimmer import MuseGlimmer, load_weights

  with open(os.path.join(args.model_dir, "config.json")) as f:
    config = json.load(f)
  tokenizer = load_tokenizer(args.model_dir)
  weights = load_weights(args.model_dir)
  model = MuseGlimmer(config, weights)
  rng = np.random.default_rng(args.seed) if args.seed is not None else None
  ids, text = generate(
    model,
    tokenizer,
    args.prompt,
    max_new_tokens=args.max_new_tokens,
    temperature=args.temperature,
    top_k=args.top_k,
    top_p=args.top_p,
    rng=rng,
  )
  print(text)


if __name__ == "__main__":
  main()
