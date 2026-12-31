import argparse
import json
import os
import threading
import time

import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from tinygrad import Device
from tinygrad.models.muse_glimmer import MuseGlimmer, MuseGlimmerSession, load_weights
from tinygrad.models.muse_glimmer_generate import (
  AssistantDecoder,
  _eos_ids,
  format_prompt,
  load_tokenizer,
  sample_next,
)

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>slopml · Muse Glimmer</title>
<style>
body{font:15px system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#1f2328;background:#fff}
#log{display:flex;flex-direction:column;gap:10px;margin:16px 0;min-height:40px}
.msg{padding:10px 12px;border-radius:10px;white-space:pre-wrap;line-height:1.4}
.user{background:#eef3ff;align-self:flex-end;max-width:80%}
.bot{background:#f4f4f5;align-self:flex-start;max-width:90%}
form{display:flex;gap:8px;position:sticky;bottom:0;background:#fff;padding:12px 0}
input{flex:1;padding:10px;border:1px solid #d0d7de;border-radius:8px;font:inherit}
button{padding:10px 16px;border:0;border-radius:8px;background:#1f2328;color:#fff;font:inherit;cursor:pointer}
button:disabled{opacity:.5;cursor:default}
#status{font-size:12px;color:#656d76;margin-left:4px}
</style></head><body>
<h2>slopml · Muse Glimmer 1.5 30B 4-bit</h2>
<div id="log"></div>
<form id="f"><input id="q" autocomplete="off" placeholder="Message..." required><button id="b">Send</button><span id="status"></span></form>
<script>
const sid = (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()));
const log = document.getElementById('log'), form = document.getElementById('f');
const q = document.getElementById('q'), b = document.getElementById('b'), status = document.getElementById('status');
function add(cls){const d=document.createElement('div');d.className='msg '+cls;log.appendChild(d);log.scrollTop=log.scrollHeight;return d;}
form.onsubmit = async (e) => {
  e.preventDefault();
  const text = q.value.trim(); if(!text) return;
  q.value=''; b.disabled=true; status.textContent='generating...';
  add('user').textContent=text;
  const bot=add('bot'); bot.textContent='';
  const t0=performance.now();
  try {
    const res=await fetch('/chat/stream',{
      method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:text,session_id:sid})
    });
    if(!res.ok) throw new Error(await res.text());
    const rd=res.body.getReader(), dec=new TextDecoder(); let buf='', doneStats=null;
    while(true){
      const {done,value}=await rd.read(); if(done) break;
      buf += dec.decode(value,{stream:true});
      let lines = buf.split('\\n'); buf = lines.pop();
      for(const line of lines){
        if(!line.trim()) continue;
        const ev=JSON.parse(line);
        if(ev.error) throw new Error(ev.error);
        if(ev.delta){ bot.textContent += ev.delta; }
        if(ev.done) doneStats=ev;
      }
    }
    const elapsed=((performance.now()-t0)/1000).toFixed(1);
    status.textContent = doneStats && doneStats.decode_tokens
      ? doneStats.decode_tok_s.toFixed(1)+' tok/s · '+doneStats.decode_tokens+' tok · '+elapsed+'s'
      : elapsed+'s';
  } catch(err) { bot.textContent='Error: '+err.message; status.textContent=''; }
  b.disabled=false; q.focus();
};
</script></body></html>"""


class ChatRequest(BaseModel):
  message: str
  session_id: str = "default"
  max_new_tokens: int = 128
  temperature: float = 0.0
  top_k: int | None = None
  top_p: float | None = None


class _Session:
  def __init__(self):
    self.messages: list[dict] = []
    self.token_ids: list[int] = []
    self.logits = None


def create_app(model_dir: str):
  with open(os.path.join(model_dir, "config.json")) as f:
    config = json.load(f)
  tokenizer = load_tokenizer(model_dir)
  weights = load_weights(model_dir)
  model = MuseGlimmer(config, weights)
  runtime = MuseGlimmerSession(model)
  runtime.warmup()
  eos_ids = _eos_ids(tokenizer)
  sessions: dict[str, _Session] = {}
  active_session: list[str | None] = [None]
  lock = threading.Lock()

  app = FastAPI()

  def get_session(session_id: str) -> _Session:
    if active_session[0] != session_id:
      active_session[0] = session_id
      sessions.clear()
    session = sessions.get(session_id)
    if session is None:
      session = _Session()
      sessions[session_id] = session
    return session

  def start_turn(session: _Session, req: ChatRequest):
    session.messages.append({"role": "user", "content": req.message})
    prompt_ids = format_prompt(tokenizer, session.messages)
    common = 0
    for a, b in zip(session.token_ids, prompt_ids):
      if a != b:
        break
      common += 1
    session.token_ids = session.token_ids[:common]
    new_ids = prompt_ids[common:]
    if new_ids:
      if not session.token_ids and len(new_ids) > 16:
        session.logits = runtime.prefill(new_ids, 0)
        session.token_ids.extend(new_ids)
      else:
        pos = common
        for token_id in new_ids:
          session.logits = runtime.decode(token_id, pos)
          session.token_ids.append(token_id)
          pos += 1
    elif session.logits is None:
      raise RuntimeError("empty prompt")
    return session.logits

  def generate(session: _Session, req: ChatRequest, stats: dict | None = None):
    logits = start_turn(session, req)
    rng = np.random.default_rng() if req.temperature > 0 else None
    decoder = AssistantDecoder(tokenizer)
    decode_sec = 0.0
    decode_tokens = 0
    for _ in range(max(0, req.max_new_tokens)):
      next_id = sample_next(
        logits,
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        rng=rng,
      )
      if next_id in eos_ids:
        decoder.feed(next_id)
        break
      t0 = time.perf_counter()
      logits = runtime.decode(next_id, len(session.token_ids))
      Device[runtime.model.device].synchronize()
      decode_sec += time.perf_counter() - t0
      decode_tokens += 1
      session.token_ids.append(next_id)
      session.logits = logits
      delta = decoder.feed(next_id)
      if delta:
        yield delta
    if stats is not None:
      stats.update(decode_tokens=decode_tokens, decode_sec=decode_sec, decode_tok_s=decode_tokens / decode_sec if decode_sec > 0 else 0.0)
    message = {"role": "assistant", "content": decoder.visible_text}
    if decoder.reasoning_text:
      message["reasoning_content"] = decoder.reasoning_text
    session.messages.append(message)

  @app.get("/", response_class=HTMLResponse)
  def index():
    return PAGE

  @app.post("/chat")
  def chat(req: ChatRequest):
    with lock:
      session = get_session(req.session_id)
      stats = {}
      reply = "".join(generate(session, req, stats))
      return {"reply": reply, "session_id": req.session_id, **stats}

  @app.post("/chat/stream")
  def chat_stream(req: ChatRequest):
    def stream():
      with lock:
        try:
          session = get_session(req.session_id)
          stats = {}
          for delta in generate(session, req, stats):
            yield json.dumps({"delta": delta}) + "\n"
          yield json.dumps({"done": True, **stats}) + "\n"
        except Exception as exc:
          yield json.dumps({"error": str(exc)}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")

  return app


def main(argv=None):
  parser = argparse.ArgumentParser(description="Serve Muse-Glimmer chat")
  parser.add_argument("model_dir")
  parser.add_argument("--host", default="127.0.0.1")
  parser.add_argument("--port", type=int, default=8000)
  args = parser.parse_args(argv)

  import uvicorn

  start = time.time()
  app = create_app(args.model_dir)
  print(f"loaded in {time.time() - start:.1f}s, listening on http://{args.host}:{args.port}", flush=True)
  uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
  main()
