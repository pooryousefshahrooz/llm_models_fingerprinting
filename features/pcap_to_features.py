#!/usr/bin/env python3
"""
pcap_to_features.py
Extracts ONE aggregated feature row per PCAP session (not per-packet), using
only network-observable metadata: packet sizes, directions, inter-arrival
times, and burst structure. No payload bytes are read -- this mirrors
exactly what a passive network adversary can observe on encrypted traffic.

Direction convention (relative to the client / "user"):
    OUT = client -> server  (the request / prompt)
    IN  = server -> client  (the streamed response tokens)
Direction is inferred from TCP port: packets whose destination port equals
`server_port` are OUT; packets whose source port equals `server_port` are IN.

Feature columns are prefixed by group so they can be selected or dropped for
ablation studies:
    size_*      packet-size statistics
    timing_*    inter-arrival-time statistics
    burst_*     burst-structure statistics
    dir_*       direction / volume-ratio statistics
    meta_*      bookkeeping (not intended as a classifier feature)

Usage:
    python3 pcap_to_features.py <input.pcap> --server-port 8443
"""

import argparse
import socket
from pathlib import Path

import numpy as np

try:
    import dpkt
except ImportError:
    raise SystemExit("Error: dpkt is required. Install it with: pip install dpkt")


def inet_to_str(inet):
    try:
        return socket.inet_ntop(socket.AF_INET, inet)
    except ValueError:
        return socket.inet_ntop(socket.AF_INET6, inet)


def open_pcap(path):
    with open(path, "rb") as f:
        magic = f.read(4)
    f = open(path, "rb")
    if magic == b"\x0a\x0d\x0d\x0a":
        return dpkt.pcapng.Reader(f), f
    return dpkt.pcap.Reader(f), f


def _stats(values, prefix):
    """Returns mean/std/min/max/median/sum/count for a list of numbers,
    each key prefixed, or zeros if the list is empty."""
    if len(values) == 0:
        return {
            f"{prefix}_mean": 0.0, f"{prefix}_std": 0.0, f"{prefix}_min": 0.0,
            f"{prefix}_max": 0.0, f"{prefix}_median": 0.0, f"{prefix}_sum": 0.0,
            f"{prefix}_count": 0,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        f"{prefix}_mean": float(arr.mean()),
        f"{prefix}_std": float(arr.std()),
        f"{prefix}_min": float(arr.min()),
        f"{prefix}_max": float(arr.max()),
        f"{prefix}_median": float(np.median(arr)),
        f"{prefix}_sum": float(arr.sum()),
        f"{prefix}_count": int(arr.shape[0]),
    }


def _bursts(directions):
    """Groups consecutive same-direction packets into bursts and returns
    (burst_lengths_in_packets,) for IN and OUT separately."""
    if not directions:
        return [], []
    burst_lengths = []
    current_dir = directions[0]
    current_len = 1
    for d in directions[1:]:
        if d == current_dir:
            current_len += 1
        else:
            burst_lengths.append((current_dir, current_len))
            current_dir = d
            current_len = 1
    burst_lengths.append((current_dir, current_len))

    in_bursts = [length for d, length in burst_lengths if d == 1]
    out_bursts = [length for d, length in burst_lengths if d == -1]
    return in_bursts, out_bursts


def extract_features(pcap_path: str, server_port: int = 8443) -> dict:
    reader, fp = open_pcap(pcap_path)

    times, dirs, sizes = [], [], []
    first_ts = None

    for ts, buf in reader:
        try:
            eth = dpkt.ethernet.Ethernet(buf)
            if not isinstance(eth.data, dpkt.ip.IP):
                continue
            ip = eth.data
            transport = ip.data
            if not isinstance(transport, (dpkt.tcp.TCP, dpkt.udp.UDP)):
                continue

            if first_ts is None:
                first_ts = ts
            rel_t = ts - first_ts

            if transport.dport == server_port:
                direction = -1  # OUT: client -> server (request)
            elif transport.sport == server_port:
                direction = 1   # IN: server -> client (response)
            else:
                continue

            times.append(rel_t)
            dirs.append(direction)
            sizes.append(len(buf))
        except Exception:
            continue

    fp.close()

    if not times:
        return {"meta_n_packets": 0, "meta_duration_s": 0.0}

    times_arr = np.asarray(times)
    dirs_arr = np.asarray(dirs)
    sizes_arr = np.asarray(sizes)

    in_mask = dirs_arr == 1
    out_mask = dirs_arr == -1

    features = {}

    # -- size features -------------------------------------------------------
    features.update(_stats(sizes_arr.tolist(), "size_all"))
    features.update(_stats(sizes_arr[in_mask].tolist(), "size_in"))
    features.update(_stats(sizes_arr[out_mask].tolist(), "size_out"))

    # -- timing features (inter-arrival times) --------------------------------
    iat_all = np.diff(times_arr) if len(times_arr) > 1 else np.array([])
    iat_in = np.diff(times_arr[in_mask]) if in_mask.sum() > 1 else np.array([])
    iat_out = np.diff(times_arr[out_mask]) if out_mask.sum() > 1 else np.array([])
    features.update(_stats(iat_all.tolist(), "timing_iat_all"))
    features.update(_stats(iat_in.tolist(), "timing_iat_in"))
    features.update(_stats(iat_out.tolist(), "timing_iat_out"))
    features["timing_ttfb"] = float(times_arr[in_mask][0]) if in_mask.any() else 0.0

    # -- burst features ---------------------------------------------------
    in_bursts, out_bursts = _bursts(dirs_arr.tolist())
    features.update(_stats([float(b) for b in in_bursts], "burst_in_len"))
    features.update(_stats([float(b) for b in out_bursts], "burst_out_len"))
    features["burst_in_count"] = len(in_bursts)
    features["burst_out_count"] = len(out_bursts)

    # -- direction / volume-ratio features ---------------------------------
    n_in, n_out = int(in_mask.sum()), int(out_mask.sum())
    bytes_in, bytes_out = float(sizes_arr[in_mask].sum()), float(sizes_arr[out_mask].sum())
    features["dir_packet_ratio_in_out"] = n_in / n_out if n_out else 0.0
    features["dir_byte_ratio_in_out"] = bytes_in / bytes_out if bytes_out else 0.0
    features["dir_n_packets_in"] = n_in
    features["dir_n_packets_out"] = n_out
    features["dir_bytes_in"] = bytes_in
    features["dir_bytes_out"] = bytes_out

    # -- bookkeeping (not a classifier feature) ----------------------------
    features["meta_n_packets"] = int(len(times_arr))
    features["meta_duration_s"] = float(times_arr.max() - times_arr.min())

    return features


def main():
    ap = argparse.ArgumentParser(description="Extract aggregated traffic features from one PCAP")
    ap.add_argument("input_pcap")
    ap.add_argument("--server-port", type=int, default=8443)
    args = ap.parse_args()

    if not Path(args.input_pcap).exists():
        raise SystemExit(f"Input file not found: {args.input_pcap}")

    feats = extract_features(args.input_pcap, args.server_port)
    for k, v in feats.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
