#!/usr/bin/env python3
"""OpenAI-kompatibler Chat-Endpunkt für black-forest-labs/flung-8b über transformers.

FLUNG ist ein Sprach-Flow-Modell: Es entrauscht Blöcke von 128 Token parallel,
statt Token für Token zu schreiben. vLLM kennt die Architektur nicht (Stand
05.12.2026, kein Eintrag in der Registry, kein Rezept auf recipes.vllm.ai); die
Modellkarte nennt nur den transformers-Weg (getestet mit 4.57.6). Eine Anfrage
nach der anderen:

  POST /v1/chat/completions   Text-Chat; temperature, top_p, max_tokens, seed
                              werden an generate_chat durchgereicht.
                              stream=true liefert die fertige Antwort als EINEN
                              Abschnitt — das Modell erzeugt ohnehin ganze Blöcke,
                              die TTFT entspricht damit der Gesamtlatenz.
  GET  /v1/models, /health

Kontext: 16384 Token für Prompt plus Antwort (Trainingslänge), das Modell kappt
das Antwortbudget selbst. temperature muss > 0 sein; 0 wird auf 0.01 gehoben.
"""
from __future__ import annotations

import json
import os
import threading
import time

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from transformers import AutoModel, AutoTokenizer

MODELL = os.environ.get("FLUNG_PATH", "/hf_models/black-forest-labs--flung-8b")
NAME = os.environ.get("SERVED_NAME", "flung-8b")
KONTEXT = 16384

app = FastAPI(title="flung", version="0.1.0")
tok = AutoTokenizer.from_pretrained(MODELL, trust_remote_code=True)
modell = AutoModel.from_pretrained(MODELL, trust_remote_code=True, dtype=torch.bfloat16).to("cuda").eval()
sperre = threading.Lock()


def _text(inhalt) -> str:
    if isinstance(inhalt, str):
        return inhalt
    if isinstance(inhalt, list):
        return "\n".join(t.get("text", "") for t in inhalt if t.get("type") == "text")
    return ""


def _nachrichten(roh: list[dict]) -> list[dict]:
    """Auf system/user/assistant mit reinem Text abbilden; gleiche Rollen zusammenlegen."""
    aus: list[dict] = []
    for m in roh:
        rolle = m.get("role")
        if rolle not in ("system", "user", "assistant"):
            continue
        text = _text(m.get("content"))
        if aus and aus[-1]["role"] == rolle:
            aus[-1]["content"] += "\n\n" + text
        else:
            aus.append({"role": rolle, "content": text})
    if not aus or aus[-1]["role"] != "user":
        raise HTTPException(400, "die letzte Nachricht muss vom Nutzer kommen")
    return aus


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": MODELL}


@app.get("/v1/models")
def models() -> dict:
    return {"object": "list", "data": [{"id": NAME, "object": "model", "max_model_len": KONTEXT}]}


@app.post("/v1/chat/completions")
def chat(anfrage: dict):
    msgs = _nachrichten(anfrage.get("messages") or [])
    ueber: dict = {}
    if anfrage.get("temperature") is not None:
        ueber["temperature"] = max(0.01, float(anfrage["temperature"]))
    if anfrage.get("top_p") is not None:
        ueber["top_p"] = min(1.0, max(0.01, float(anfrage["top_p"])))
    if anfrage.get("max_tokens") or anfrage.get("max_completion_tokens"):
        ueber["max_new_tokens"] = int(anfrage.get("max_tokens") or anfrage["max_completion_tokens"])
    else:
        ueber["max_new_tokens"] = KONTEXT
    if anfrage.get("seed") is not None:
        ueber["seed"] = int(anfrage["seed"])
    n_prompt = int(modell.render(tok, msgs).numel())
    if n_prompt >= KONTEXT:
        raise HTTPException(400, f"Prompt mit {n_prompt} Token passt nicht in {KONTEXT}")
    t0 = time.time()
    with sperre:
        erg = modell.generate_chat(msgs, tok, **ueber)
    n = int(erg["n_tokens"])
    budget = min(ueber["max_new_tokens"], KONTEXT - n_prompt)
    grund = "length" if n >= budget else "stop"
    nutzung = {"prompt_tokens": n_prompt, "completion_tokens": n, "total_tokens": n_prompt + n}
    kennung, erstellt = f"flung-{int(t0 * 1000)}", int(t0)
    if anfrage.get("stream"):
        def abschnitte():
            kopf = {"id": kennung, "object": "chat.completion.chunk", "created": erstellt, "model": NAME}
            yield "data: " + json.dumps({**kopf, "choices": [{"index": 0, "delta": {"role": "assistant", "content": erg["text"]}, "finish_reason": None}]}) + "\n\n"
            yield "data: " + json.dumps({**kopf, "choices": [{"index": 0, "delta": {}, "finish_reason": grund}], "usage": nutzung}) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(abschnitte(), media_type="text/event-stream")
    return {"id": kennung, "object": "chat.completion", "created": erstellt, "model": NAME,
            "choices": [{"index": 0, "finish_reason": grund,
                         "message": {"role": "assistant", "content": erg["text"]}}],
            "usage": nutzung, "gen_seconds": round(time.time() - t0, 2),
            "nfe_per_block": round(float(erg["nfe_per_block"]), 2)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
