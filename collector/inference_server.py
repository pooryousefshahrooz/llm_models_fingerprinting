#!/usr/bin/env python3
"""
inference_server.py
Runs inside the llm-toolbox container. Loads a model from a host-mounted
read-only path (fully offline) and serves it over HTTPS with token-by-token
SSE streaming, mirroring a real chat-product wire format.

Usage (inside container):
    python3 inference_server.py \
        --model-name  Qwen/Qwen2.5-0.5B-Instruct \
        --model-path  /models/Qwen-Qwen2.5-0.5B-Instruct \
        --ssl-certfile /certs/server.crt \
        --ssl-keyfile  /certs/server.key
"""

import argparse
import json
from threading import Thread

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TextIteratorStreamer,
)
import uvicorn

app = FastAPI()

MODEL_NAME = None
model = None
tokenizer = None


class PromptRequest(BaseModel):
    prompt: str
    max_tokens: int = 512
    temperature: float = 0.7
    stream: bool = True


@app.get("/health")
async def health():
    return {"status": "healthy", "model": MODEL_NAME}


@app.post("/generate")
async def generate_text(req: PromptRequest):
    """
    Streams tokens as Server-Sent Events, same `data: {...}` / `data: [DONE]`
    wire format as the OpenAI Chat API. `temperature` is set per-request so a
    single running server can be reused across a temperature sweep without
    reloading model weights between values.
    """
    inputs = tokenizer(req.prompt, return_tensors="pt", padding=True).to(model.device)

    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )

    do_sample = req.temperature > 0.0
    generation_kwargs = dict(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=req.max_tokens,
        do_sample=do_sample,
        temperature=req.temperature if do_sample else None,
        pad_token_id=tokenizer.eos_token_id,
        streamer=streamer,
    )
    generation_kwargs = {k: v for k, v in generation_kwargs.items() if v is not None}

    thread = Thread(target=model.generate, kwargs=generation_kwargs, daemon=True)
    thread.start()

    async def event_stream():
        try:
            for token_text in streamer:
                if token_text:
                    chunk = {
                        "choices": [{
                            "delta": {"content": token_text},
                            "index": 0,
                            "finish_reason": None,
                        }]
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
        finally:
            thread.join(timeout=0)
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def load_model(model_path: str, model_name: str):
    global model, tokenizer, MODEL_NAME
    MODEL_NAME = model_name

    print(f"[server] Loading tokenizer from: {model_path}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("[server] Loading model weights...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype="auto",
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    print(f"[server] Model ready: {model_name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True, help="Human-readable model label")
    ap.add_argument("--model-path", required=True, help="Absolute path inside container")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8443)
    ap.add_argument("--ssl-certfile", default=None, help="Path to TLS certificate")
    ap.add_argument("--ssl-keyfile", default=None, help="Path to TLS private key")
    args = ap.parse_args()

    load_model(args.model_path, args.model_name)

    uvicorn_kwargs = dict(host=args.host, port=args.port)
    if args.ssl_certfile and args.ssl_keyfile:
        uvicorn_kwargs["ssl_certfile"] = args.ssl_certfile
        uvicorn_kwargs["ssl_keyfile"] = args.ssl_keyfile
        print("[server] TLS enabled", flush=True)
    else:
        print("[server] WARNING: running without TLS (plaintext HTTP)", flush=True)

    uvicorn.run(app, **uvicorn_kwargs)


if __name__ == "__main__":
    main()
