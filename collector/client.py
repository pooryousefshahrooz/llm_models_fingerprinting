#!/usr/bin/env python3
"""
client.py
Runs inside the llm-toolbox container. Waits for the inference server, then
sends a SESSION -- an ordered list of one or more turns -- over a single
HTTPS connection, consuming each SSE stream token-by-token before sending
the next turn. A one-turn session is a single-turn interaction; a
multi-turn session carries the growing conversation as context on each
turn, exactly like a real chat UI.

Usage (inside container):
    python3 client.py \
        --host llm-server \
        --port 8443 \
        --index 1 \
        --turns-file /prompts/session_01.json \
        --temperature 0.7
"""

import argparse
import json
import ssl
import sys
import time
import http.client


def wait_for_server(host: str, port: int, timeout: int = 900) -> bool:
    ctx = ssl._create_unverified_context()
    deadline = time.time() + timeout
    print(f"[client] Waiting for server at {host}:{port} ...", flush=True)
    while time.time() < deadline:
        try:
            conn = http.client.HTTPSConnection(host, port, timeout=5, context=ctx)
            conn.request("GET", "/health")
            r = conn.getresponse()
            if r.status == 200:
                info = json.loads(r.read().decode())
                print(f"[client] Server ready - model: {info.get('model')}", flush=True)
                conn.close()
                return True
            conn.close()
        except Exception:
            pass
        time.sleep(5)
    print(f"[client] Server timeout after {timeout}s", flush=True)
    return False


def send_turn(conn, prompt: str, max_tokens: int, temperature: float):
    """
    Sends one turn over an already-open HTTPS connection and reads the SSE
    stream byte-by-byte (matching browser EventSource behaviour: no internal
    buffering). Returns (response_text, per_token_timing).
    """
    body = json.dumps({
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }).encode("utf-8")

    conn.request(
        "POST", "/generate", body=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Cache-Control": "no-cache",
        },
    )
    resp = conn.getresponse()
    if resp.status != 200:
        err = resp.read().decode()
        raise RuntimeError(f"HTTP {resp.status}: {err}")

    tokens = []
    timing = []
    buf = b""
    t0 = time.time()
    t_prev = None
    while True:
        chunk = resp.read(1)
        if not chunk:
            break
        buf += chunk
        if buf.endswith(b"\n"):
            line = buf.decode("utf-8").rstrip("\r\n")
            buf = b""
            if not line or not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            try:
                event = json.loads(payload)
                token_text = event.get("choices", [{}])[0].get("delta", {}).get("content", "")
                if token_text:
                    t_now = time.time()
                    dt = t_now - t_prev if t_prev is not None else 0.0
                    t_prev = t_now
                    tokens.append(token_text)
                    timing.append({"t": t_now - t0, "dt": dt, "text": token_text})
            except json.JSONDecodeError:
                pass

    return "".join(tokens), timing


def build_context(history, next_prompt):
    """
    Formats the running conversation as plain text context prepended to the
    next prompt, since the server is stateless per-request. `history` is a
    list of (prompt, response) tuples for turns already completed.
    """
    if not history:
        return next_prompt
    parts = []
    for q, a in history:
        parts.append(f"User: {q}\nAssistant: {a}")
    parts.append(f"User: {next_prompt}\nAssistant:")
    return "\n\n".join(parts)


def run_session(host, port, index, turns, max_tokens, temperature):
    ctx = ssl._create_unverified_context()
    conn = http.client.HTTPSConnection(host, port, timeout=300, context=ctx)

    history = []
    turn_results = []

    for turn_idx, prompt in enumerate(turns, start=1):
        full_prompt = build_context(history, prompt)
        print(f"[client] Session #{index} turn {turn_idx}/{len(turns)} "
              f"({len(full_prompt)} chars, temp={temperature}) ...", flush=True)
        response, timing = send_turn(conn, full_prompt, max_tokens, temperature)
        history.append((prompt, response))
        turn_results.append({
            "turn": turn_idx,
            "prompt": prompt,
            "response": response,
            "timing": timing,
        })
        print(f"[client] Turn {turn_idx} complete - {len(timing)} tokens, "
              f"{len(response)} chars", flush=True)

    conn.close()
    return turn_results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", type=int, default=8443)
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--turns-file", required=True, help="Path to JSON list of turn strings")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()

    turns = json.loads(open(args.turns_file).read())
    if not isinstance(turns, list) or not turns:
        print(json.dumps({"index": args.index, "error": "turns-file must be a non-empty JSON list"}))
        sys.exit(1)

    if not wait_for_server(args.host, args.port):
        sys.exit(1)

    try:
        turn_results = run_session(args.host, args.port, args.index, turns,
                                    args.max_tokens, args.temperature)
    except Exception as e:
        print(json.dumps({"index": args.index, "error": str(e)}), flush=True)
        sys.exit(1)

    print(json.dumps({
        "index": args.index,
        "n_turns": len(turns),
        "temperature": args.temperature,
        "turns": turn_results,
    }), flush=True)


if __name__ == "__main__":
    main()
