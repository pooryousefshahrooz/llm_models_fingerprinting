#!/usr/bin/env python3
"""
downloader.py
Downloads a HuggingFace model to ./models/<safe-name>/ so the inference
container can load it fully offline (HF_HUB_OFFLINE=1).

Usage:
    python3 downloader.py --model Qwen/Qwen2.5-0.5B-Instruct
    python3 downloader.py --model meta-llama/Llama-3.2-1B-Instruct --token hf_...
"""

import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HuggingFace model id")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="HF token for gated models")
    args = ap.parse_args()

    safe_name = args.model.replace("/", "-").replace(":", "-")
    dest = MODELS_DIR / safe_name
    dest.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {args.model} -> {dest}")
    snapshot_download(
        repo_id=args.model,
        local_dir=str(dest),
        token=args.token,
        ignore_patterns=["*.msgpack", "*.h5", "*.ot", "*.tflite"],
    )
    print("Done.")


if __name__ == "__main__":
    main()
