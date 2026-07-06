# LLM Model Fingerprinting — Traffic Capture Testbed

Goal: given only the **encrypted network traffic** of a session between a
client and an LLM inference server (packet sizes, directions, timing —
never the decrypted prompt or response), can we tell **which model**
produced it? This testbed collects that traffic and lets you measure how
classifier accuracy changes with:

1. **Sampling temperature** used during generation.
2. **Which traffic features** are given to the classifier (packet-size
   stats, timing stats, burst stats, direction/volume stats — alone or
   combined).
3. **Single-turn vs. multi-turn** conversations.

## How it works

```
[client container] --HTTPS (TLS)--> [inference server container: ONE LLM model]
        ^                                      |
        |                                      v
  tcpdump sidecar container (shares the inference container's network
  namespace) captures every packet of the session to a .pcap file
```

- Each run of `collector/main.py` targets **one model** (`MODEL` at the top
  of the file, or `--model` on the command line). The inference container
  is started once per run and stays up for every session in that run (the
  model is loaded once, not reloaded per session).
- To build a dataset that spans several models for model-fingerprinting,
  run `collector/main.py` once per model you want to include — captures
  accumulate in `captures/` across runs (filenames are namespaced by
  model), so `features/build_dataset.py` picks up all of them together
  afterwards.
- Each *session* (one category, one prompt sequence, one temperature) gets
  its own tcpdump sidecar, so each `.pcap` file is a clean, isolated trace.
- Traffic is real TLS (self-signed cert), not plaintext HTTP — this
  matches the threat model of a passive network observer who cannot
  decrypt payloads.
- A session can be **single-turn** (one prompt) or **multi-turn** (a list
  of prompts sent in sequence, each carrying the growing conversation as
  context) — see `prompts/prompts.py`. Turn count is recorded as a label.

## Prerequisites

- Docker (with GPU passthrough if `USE_GPU = True` in `collector/main.py`;
  set it to `False` to run on CPU)
- Python 3.10+ on the host, with `pip install -r requirements.txt`
- `openssl` available on the host (used once to generate a self-signed cert)

## Setup

**0. Quick smoke test (recommended first step):**

```bash
python3 collector/main.py --smoke-test
```

Downloads nothing by itself, but requires the tiny test model to already
be present: `python3 collector/downloader.py --model sshleifer/tiny-gpt2`.
This runs one tiny CPU model through 2 sessions at 1 temperature, to
confirm Docker, TLS, capture, and the client all work on your machine
before you commit to a real (much slower) run.

**1. Download the model you want to test:**

```bash
python3 collector/downloader.py --model Qwen/Qwen2.5-0.5B-Instruct
```

**2. Run the data collection sweep for that model:**

```bash
python3 collector/main.py --dry-run                          # sanity-check the plan first
python3 collector/main.py --model Qwen/Qwen2.5-0.5B-Instruct  # actually collect traffic
```

(`--model` overrides the `MODEL` constant at the top of `collector/main.py`
for this run; editing the constant directly works too.) This builds the
Docker image, creates an isolated `llm-net` network, generates a TLS cert
(first run only), then for every `(category, session, temperature,
repeat)` combination captures one labeled `.pcap` into `captures/` and a
matching ground-truth log into `logs/` (prompts, responses, per-token
timing — for your own analysis and debugging, **not** used as classifier
input).

**3. Repeat step 2 for each additional model** you want in the
fingerprinting dataset (download it, then run with `--model <id>`).
Captures from different models accumulate side by side in `captures/`
since filenames are namespaced by model.

**4. Build the feature dataset** (combines whichever models you've collected so far):

```bash
python3 features/build_dataset.py
```

Produces `features/dataset.csv`: one row per session, with label columns
(`model`, `category`, `session_idx`, `n_turns`, `temperature`, `repeat`)
and feature columns grouped by prefix (`size_*`, `timing_*`, `burst_*`,
`dir_*`). You need at least 2 distinct models collected for the
classifier to have something to distinguish.

**5. Train and evaluate the classifier:**

```bash
# baseline: all features, all temperatures, all turn counts
python3 classify/train_classifier.py

# accuracy vs. temperature
python3 classify/train_classifier.py --sweep-temperature

# accuracy vs. feature set
python3 classify/train_classifier.py --sweep-features

# accuracy vs. single-turn vs. multi-turn
python3 classify/train_classifier.py --sweep-turns
```

See `docs/EXPERIMENT_PLAN.md` for the concrete set of experiments and what
to report.

## Configuration

Edit the top of `collector/main.py`:

| Variable       | Default                                | Description                                   |
| -------------- | --------------------------------------- | ---------------------------------------------- |
| `MODEL`        | `Qwen/Qwen2.5-0.5B-Instruct`             | HuggingFace model ID this run collects (override with `--model`) |
| `TEMPERATURES` | `[0.0, 0.3, 0.7, 1.0, 1.3]`              | Sampling temperatures to sweep                 |
| `REPEATS`      | `3`                                      | Captures per (category, session, temperature)  |
| `MAX_TOKENS`   | `512`                                    | Max generated tokens per turn                  |
| `USE_GPU`      | `True`                                   | Set `False` for CPU-only hosts                 |

Edit `prompts/prompts.py` to add/change prompt categories or sessions.
Each category is a list of sessions; each session is a list of turns (1
turn = single-turn, 2+ turns = multi-turn).

**Optional: real multi-turn conversations instead of hand-written ones.**
The default sessions in `prompts/prompts.py` are hand-written. To use real
user conversations instead/in addition, sample some from LMSYS-Chat-1M
(gated dataset — request access at
https://huggingface.co/datasets/lmsys/lmsys-chat-1m first):

```bash
python3 prompts/fetch_public_conversations.py --n-sessions 20
```

This writes `prompts/real_sessions.json` (only the human turns are kept;
your own test model generates fresh responses). If that file exists,
`prompts.py` automatically adds it as a `real_conversations` category
alongside the hand-written ones — no other changes needed.

## Notes

- Network is `--internal` — no outbound internet from containers. Models
  must be downloaded to the host first (`collector/downloader.py`).
- The inference server runs fully offline (`HF_HUB_OFFLINE=1`,
  `local_files_only=True`).
- `logs/*.json` contain plaintext prompts/responses for your own
  ground-truth bookkeeping only — the classifier never sees them, only the
  `.pcap` metadata.
