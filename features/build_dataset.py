#!/usr/bin/env python3
"""
build_dataset.py
Walks captures/*.pcap, extracts an aggregated feature row per session via
pcap_to_features.py, attaches ground-truth labels parsed from the filename
(model, category, session, turn count, temperature, repeat), and writes one
combined features/dataset.csv for the classifier / ablation scripts.

Filename convention (produced by collector/main.py):
    <model_safe>__<category>__s<session_idx>__turns<N>__t<temperature>__r<repeat>.pcap

Usage:
    python3 build_dataset.py --server-port 8443
"""

import argparse
import re
from pathlib import Path

import pandas as pd

from pcap_to_features import extract_features

ROOT_DIR = Path(__file__).resolve().parent.parent
CAPTURES_DIR = ROOT_DIR / "captures"
OUTPUT_CSV = ROOT_DIR / "features" / "dataset.csv"

NAME_RE = re.compile(
    r"^(?P<model>.+)__(?P<category>[a-z_]+)__s(?P<session>\d+)"
    r"__turns(?P<turns>\d+)__t(?P<temp>[0-9p]+)__r(?P<repeat>\d+)$"
)


def parse_filename(stem: str) -> dict | None:
    m = NAME_RE.match(stem)
    if not m:
        return None
    return {
        "model": m.group("model"),
        "category": m.group("category"),
        "session_idx": int(m.group("session")),
        "n_turns": int(m.group("turns")),
        "temperature": float(m.group("temp").replace("p", ".")),
        "repeat": int(m.group("repeat")),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-port", type=int, default=8443)
    ap.add_argument("--captures-dir", default=str(CAPTURES_DIR))
    ap.add_argument("--output", default=str(OUTPUT_CSV))
    args = ap.parse_args()

    pcaps = sorted(Path(args.captures_dir).glob("*.pcap"))
    if not pcaps:
        raise SystemExit(f"No PCAP files found in {args.captures_dir}")

    rows = []
    skipped = 0
    for pcap in pcaps:
        labels = parse_filename(pcap.stem)
        if labels is None:
            print(f"[skip] Filename doesn't match convention: {pcap.name}")
            skipped += 1
            continue
        try:
            feats = extract_features(str(pcap), server_port=args.server_port)
        except Exception as e:
            print(f"[skip] Failed to extract features from {pcap.name}: {e}")
            skipped += 1
            continue

        row = {**labels, **feats, "filename": pcap.name}
        rows.append(row)
        print(f"[ok] {pcap.name} -> {feats.get('meta_n_packets', 0)} packets")

    if not rows:
        raise SystemExit("No sessions could be parsed/extracted - nothing written.")

    df = pd.DataFrame(rows)
    df.to_csv(args.output, index=False)
    print(f"\nWrote {len(df)} sessions ({skipped} skipped) -> {args.output}")
    print("\nLabel distribution:")
    print(df["model"].value_counts())
    print(df["category"].value_counts())
    print(df["n_turns"].value_counts().sort_index())
    print(df["temperature"].value_counts().sort_index())


if __name__ == "__main__":
    main()
