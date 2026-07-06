#!/usr/bin/env python3
"""
fetch_public_conversations.py
Samples real multi-turn user conversations from LMSYS-Chat-1M (logs of real
users chatting with 25 different LLMs on Chatbot Arena) and writes them as
sessions in the same format used by prompts/prompts.py: a list of sessions,
each session a list of turn strings.

Only the HUMAN turns are kept -- the original assistant replies in the
dataset are discarded, since our own test models generate fresh responses
during traffic capture. This gives multi-turn sessions with real user
phrasing and follow-up structure, instead of the hand-written ones in
prompts/prompts.py.

LMSYS-Chat-1M is a GATED dataset. Before running this:
  1. Request access at https://huggingface.co/datasets/lmsys/lmsys-chat-1m
     (usually approved quickly, but is a manual step on HuggingFace's side).
  2. Either run `huggingface-cli login`, set HF_TOKEN, or pass --token.

Usage:
    python3 fetch_public_conversations.py --n-sessions 20
    python3 fetch_public_conversations.py --n-sessions 30 --min-turns 2 --max-turns 4

Output:
    prompts/real_sessions.json -- picked up automatically by prompts.py as
    the "real_conversations" category, alongside the hand-written ones.
"""

import argparse
import json
import os
from pathlib import Path

from datasets import load_dataset

OUTPUT = Path(__file__).resolve().parent / "real_sessions.json"


def extract_human_turns(conversation: list) -> list:
    return [turn["content"].strip() for turn in conversation if turn.get("role") == "user"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sessions", type=int, default=20, help="How many sessions to sample")
    ap.add_argument("--min-turns", type=int, default=1)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-chars-per-turn", type=int, default=1500,
                     help="Skip conversations with any turn longer than this")
    ap.add_argument("--language", default="English")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"),
                     help="HF token with accepted access to lmsys/lmsys-chat-1m")
    args = ap.parse_args()

    print("Streaming lmsys/lmsys-chat-1m (gated dataset -- requires accepted access) ...")
    ds = load_dataset("lmsys/lmsys-chat-1m", split="train", streaming=True, token=args.token)

    sessions = []
    seen = 0
    for row in ds:
        seen += 1
        if row.get("language") != args.language:
            continue
        if row.get("redacted"):
            continue

        turns = extract_human_turns(row["conversation"])
        n = len(turns)
        if n < args.min_turns or n > args.max_turns:
            continue
        if any(len(t) == 0 or len(t) > args.max_chars_per_turn for t in turns):
            continue

        sessions.append(turns)
        print(f"[{len(sessions)}/{args.n_sessions}] kept a {n}-turn conversation "
              f"(scanned {seen} rows so far)")
        if len(sessions) >= args.n_sessions:
            break

    if not sessions:
        raise SystemExit("No matching conversations found - try relaxing --min-turns/--max-turns.")

    OUTPUT.write_text(json.dumps(sessions, indent=2))
    print(f"\nWrote {len(sessions)} real sessions -> {OUTPUT}")
    print("prompts.py will pick these up automatically as the 'real_conversations' category.")


if __name__ == "__main__":
    main()
