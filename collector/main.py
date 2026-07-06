#!/usr/bin/env python3
"""
main.py
Orchestrates a data-collection run for ONE configured model:

  - Builds the llm-toolbox Docker image
  - Creates an isolated internal Docker network (llm-net)
  - Generates a self-signed TLS cert (once) so traffic is genuinely encrypted
  - Starts ONE inference container for MODEL (loaded once, reused)
  - For each (category, session, temperature, repeat):
      - Starts a sidecar tcpdump capture for the whole session
      - Sends the session's turns (1 = single-turn, 2+ = multi-turn)
        at the given temperature over TLS
      - Stops the capture, saves the labeled PCAP + a JSON log with
        ground-truth turn boundaries, prompts, and responses
  - Tears down the inference container

To build a model-fingerprinting dataset spanning several models: set MODEL
below, run this script, then edit MODEL to the next model and run it again.
Captures accumulate in captures/ across runs (filenames are namespaced by
model), so features/build_dataset.py picks up all of them together.

Prerequisites:
    python3 downloader.py --model Qwen/Qwen2.5-0.5B-Instruct
    bash gen_cert.sh                 # first run only (main.py also does this)
    python3 main.py

PCAP naming convention (parsed by features/build_dataset.py):
    <model_safe>__<category>__s<session_idx>__turns<N>__t<temperature>__r<repeat>.pcap
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from prompts.prompts import CATEGORIES  # noqa: E402

# =============================================================================
# Configuration -- edit this section for your setup
# =============================================================================

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"   # the one model this run collects traffic for

TEMPERATURES = [0.0, 0.3, 0.7, 1.0, 1.3]
REPEATS = 3          # sessions captured per (category, session, temperature)
MAX_TOKENS = 512

# Tiny public model used only by --smoke-test to validate the pipeline
# (Docker, TLS, capture, feature extraction) quickly and without a GPU,
# before committing to the real run above.
SMOKE_TEST_MODEL = "sshleifer/tiny-gpt2"
USE_GPU = True        # set False to run on CPU (slower, but works without a GPU)
GPU_DEVICE = "device=0"

DOCKER_NETWORK = "llm-net"
INFERENCE_PORT = 8443
SERVER_TIMEOUT = 900

ROOT_DIR = Path(__file__).resolve().parent.parent
CAPTURES_DIR = ROOT_DIR / "captures"
LOGS_DIR = ROOT_DIR / "logs"
MODELS_DIR = ROOT_DIR / "models"
CERTS_DIR = ROOT_DIR / "certs"

for d in (CAPTURES_DIR, LOGS_DIR, MODELS_DIR, CERTS_DIR):
    d.mkdir(exist_ok=True)


def log(msg: str):
    print(msg, flush=True)


def run_cmd(cmd: str):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return p.stdout, p.stderr, p.returncode


def must(cmd: str, ctx: str):
    out, err, rc = run_cmd(cmd)
    if rc != 0:
        raise RuntimeError(f"{ctx} failed (rc={rc})\nCMD: {cmd}\nSTDERR:\n{err}\nSTDOUT:\n{out}")
    return out, err


def docker_rm(name: str):
    run_cmd(f"docker rm -f {name} >/dev/null 2>&1 || true")


# =============================================================================
# Setup
# =============================================================================

def ensure_image():
    log("[setup] Building llm-toolbox Docker image...")
    must(f"docker build -t llm-toolbox -f {ROOT_DIR}/collector/Dockerfile {ROOT_DIR}/collector",
         "docker build llm-toolbox")
    run_cmd("docker pull nicolaka/netshoot >/dev/null 2>&1 || true")
    log("[setup] Images ready.")


def ensure_network():
    _, _, rc = run_cmd(f"docker network inspect {DOCKER_NETWORK} >/dev/null 2>&1")
    if rc != 0:
        must(f"docker network create --driver bridge --internal {DOCKER_NETWORK}",
             f"create network {DOCKER_NETWORK}")
        log(f"[setup] Created isolated network: {DOCKER_NETWORK}")
    else:
        log(f"[setup] Network '{DOCKER_NETWORK}' already exists - reusing.")


def ensure_certs():
    cert = CERTS_DIR / "server.crt"
    key = CERTS_DIR / "server.key"
    if cert.exists() and key.exists():
        log("[setup] TLS cert already present - reusing.")
        return
    log("[setup] Generating self-signed TLS certificate...")
    must(f"bash {ROOT_DIR}/collector/gen_cert.sh", "generate TLS cert")
    log("[setup] TLS cert ready.")


def validate_model_dir(model: str, model_dir_name: str):
    model_dir = MODELS_DIR / model_dir_name
    if not model_dir.exists():
        raise RuntimeError(
            f"Model directory not found: {model_dir}\n"
            f"Run: python3 collector/downloader.py --model {model}"
        )
    has_weights = any(model_dir.glob("*.safetensors")) or any(model_dir.glob("*.bin"))
    if not has_weights:
        raise RuntimeError(f"Model directory has no weight files: {model_dir}")
    log(f"[setup] Model directory valid: {model_dir}")


# =============================================================================
# Inference container (loaded once, reused across all sessions in this run)
# =============================================================================

def start_inference(model: str, model_safe: str) -> str:
    cname = f"llm-{model_safe}"
    docker_rm(cname)
    gpu_flag = f'--gpus "{GPU_DEVICE}"' if USE_GPU else ""
    cmd = (
        f"docker run -d --name {cname} "
        f"--network {DOCKER_NETWORK} "
        f"{gpu_flag} "
        f'-v "{MODELS_DIR.resolve()}:/models:ro" '
        f'-v "{CERTS_DIR.resolve()}:/certs:ro" '
        f"-e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 "
        f"--shm-size 2g "
        f"llm-toolbox python /app/inference_server.py "
        f'--model-name "{model}" '
        f"--model-path /models/{model_safe} "
        f"--port {INFERENCE_PORT} "
        f"--ssl-certfile /certs/server.crt "
        f"--ssl-keyfile /certs/server.key"
    )
    must(cmd, "start inference server")
    log(f"[inference] Container started: {cname}")
    return cname


def wait_healthy(inf_container: str, timeout: int = SERVER_TIMEOUT):
    """Blocks until the server inside inf_container answers /health, or raises."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        out, _, rc = run_cmd(f"docker logs {inf_container} 2>&1")
        if "model ready" in out.lower():
            return
        if "traceback" in out.lower():
            raise RuntimeError(f"{inf_container} failed to start:\n{out[-2000:]}")
        time.sleep(3)
    raise RuntimeError(f"Timed out waiting for {inf_container} to become healthy")


# =============================================================================
# Per-session capture
# =============================================================================

def start_capture(inf_container: str, pcap_name: str) -> str:
    tc_cname = f"tcpdump-{pcap_name}"
    pcap_file = f"/captures/{pcap_name}.pcap"
    docker_rm(tc_cname)
    time.sleep(1)
    cmd = (
        f"docker run -d --name {tc_cname} "
        f"--network container:{inf_container} "
        f'-v "{CAPTURES_DIR.resolve()}:/captures" '
        f"--cap-add=NET_RAW --cap-add=NET_ADMIN "
        f"nicolaka/netshoot tcpdump -i eth0 -s0 -U -w {pcap_file}"
    )
    _, err, rc = run_cmd(cmd)
    if rc != 0:
        log(f"[capture] Failed to start sidecar: {err.strip()}")
    time.sleep(1)
    return tc_cname


def stop_capture(tc_cname: str):
    run_cmd(f"docker stop {tc_cname} >/dev/null 2>&1 || true")
    time.sleep(1)
    docker_rm(tc_cname)


def send_session(inf_container: str, turns: list, pcap_name: str,
                  temperature: float) -> dict | None:
    turns_file = LOGS_DIR / f"{pcap_name}.turns.json"
    turns_file.write_text(json.dumps(turns))
    cname = f"client-{pcap_name}"
    docker_rm(cname)
    cmd = (
        f"docker run --rm --name {cname} "
        f"--network {DOCKER_NETWORK} "
        f'-v "{LOGS_DIR.resolve()}:/prompts:ro" '
        f"llm-toolbox python /app/client.py "
        f"--host {inf_container} --port {INFERENCE_PORT} "
        f"--index 0 --max-tokens {MAX_TOKENS} "
        f"--temperature {temperature} "
        f"--turns-file /prompts/{pcap_name}.turns.json"
    )
    out, err, rc = run_cmd(cmd)
    if rc != 0:
        log(f"[client] Error on session {pcap_name}: {err.strip()[:300]}")
        return None
    try:
        last_json_line = [l for l in out.strip().splitlines() if l.startswith("{")][-1]
        return json.loads(last_json_line)
    except Exception:
        log(f"[client] Could not parse client output: {out[:300]}")
        return None


def run_experiment():
    ensure_image()
    ensure_network()
    ensure_certs()

    model_safe = MODEL.replace("/", "-").replace(":", "-")
    validate_model_dir(MODEL, model_safe)

    inf_container = start_inference(MODEL, model_safe)
    try:
        wait_healthy(inf_container)

        for category, sessions in CATEGORIES.items():
            for session_idx, turns in enumerate(sessions, start=1):
                n_turns = len(turns)
                for temperature in TEMPERATURES:
                    for repeat in range(1, REPEATS + 1):
                        t_str = str(temperature).replace(".", "p")
                        pcap_name = (
                            f"{model_safe}__{category}__s{session_idx:02d}"
                            f"__turns{n_turns}__t{t_str}__r{repeat:02d}"
                        )
                        log("=" * 70)
                        log(f"{MODEL} | {category} | session {session_idx} "
                            f"({n_turns} turn(s)) | temp={temperature} | repeat {repeat}")
                        log("=" * 70)

                        tc_cname = start_capture(inf_container, pcap_name)
                        result = send_session(inf_container, turns, pcap_name, temperature)
                        time.sleep(5)  # let tcpdump flush remaining packets
                        stop_capture(tc_cname)

                        log_path = LOGS_DIR / f"{pcap_name}.json"
                        log_path.write_text(json.dumps({
                            "model": MODEL,
                            "category": category,
                            "session_idx": session_idx,
                            "n_turns": n_turns,
                            "temperature": temperature,
                            "repeat": repeat,
                            "result": result,
                        }, indent=2))

                        pcap = CAPTURES_DIR / f"{pcap_name}.pcap"
                        if pcap.exists():
                            size_kb = pcap.stat().st_size / 1024
                            log(f"[capture] PCAP -> {pcap.name} ({size_kb:.1f} KB)")
                        else:
                            log(f"[capture] WARNING: PCAP not found for {pcap_name}")

    finally:
        docker_rm(inf_container)
        log(f"[inference] Torn down container for {MODEL}")


def main():
    global MODEL, TEMPERATURES, REPEATS, CATEGORIES, USE_GPU

    parser = argparse.ArgumentParser(description="LLM traffic capture run (one model per run)")
    parser.add_argument("--model", default=None,
                         help="Override MODEL for this run without editing the file")
    parser.add_argument("--dry-run", action="store_true",
                         help="Print the planned run without running Docker")
    parser.add_argument("--smoke-test", action="store_true",
                         help="Run one tiny, fast pass (1 tiny CPU model, 1 category, "
                              "1 temperature, 1 repeat) to validate the whole pipeline "
                              "before committing to the real run")
    args = parser.parse_args()

    if args.model:
        MODEL = args.model

    if args.smoke_test:
        MODEL = SMOKE_TEST_MODEL
        TEMPERATURES = [0.7]
        REPEATS = 1
        USE_GPU = False
        one_category = next(iter(CATEGORIES))
        CATEGORIES = {one_category: CATEGORIES[one_category][:2]}  # one single-turn + one multi-turn
        log(f"[smoke-test] Using tiny CPU model: {MODEL}")
        log(f"[smoke-test] Restricted to category '{one_category}', "
            f"{len(CATEGORIES[one_category])} session(s), 1 temperature, 1 repeat")

    n_sessions = sum(len(s) for s in CATEGORIES.values())
    total = n_sessions * len(TEMPERATURES) * REPEATS
    log("=" * 70)
    log("LLM Model Fingerprinting - Data Collection Run")
    log(f"Model        : {MODEL}")
    log(f"Temperatures : {TEMPERATURES}")
    log(f"Repeats      : {REPEATS}")
    log(f"Categories   : {list(CATEGORIES.keys())}")
    log(f"Sessions     : {n_sessions} (single- and multi-turn, see prompts/prompts.py)")
    log(f"Total captures to collect this run: {total}")
    log("=" * 70)

    if args.dry_run:
        return

    run_experiment()
    log("=" * 70)
    log("Run complete.")
    log("=" * 70)


if __name__ == "__main__":
    main()
