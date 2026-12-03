"""Prepare and run the evaluation batches in the Continuum report."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import subprocess
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "inputs"
HARNESS = ROOT / "harness"
RUNTIME = ROOT / ".runtime"
WHEELS = RUNTIME / "wheels"
CHECKOUT = RUNTIME / "vllm-continuum"
COMMIT = "316a58794a6ff86b216e579b74fd56ed0c5a911f"
MODEL = "NousResearch/Meta-Llama-3.1-8B-Instruct"
MODEL_REVISION = "d10aef7999a2b5ba950ab3974312feeedbfe0b77"
WHEEL = WHEELS / "vllm-0.10.2-cp38-abi3-manylinux1_x86_64.whl"
WHEEL_URL = (
    "https://files.pythonhosted.org/packages/a2/1a/"
    "365479f413e7408b314c0237d6c929569874d5c002bc7c8b5a7fbf40c7d9/" + WHEEL.name
)
WHEEL_SHA = "e0cba6110483d9bf25c4402d8655cf78d366dd13e4155210980cc3480ed98b7b"
PYTHON = ["uv", "run", "--no-project", "--python", "3.11", "python"]

from harness.replay import TRACE_ROOT
from harness.summarize_pilot import summarize_group


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def download(url, path, expected):
    if path.is_file() and digest(path) == expected:
        return
    temporary = path.with_suffix(".download")
    try:
        with urlopen(url, timeout=120) as response, temporary.open("wb") as target:
            shutil.copyfileobj(response, target)
        if digest(temporary) != expected:
            raise ValueError(f"checksum mismatch for {url}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def trace_inputs(workload):
    local = INPUTS / workload
    if local.is_dir():
        return local / "manifest.json", local
    return INPUTS / f"{workload}.json", RUNTIME / "traces" / workload


def audit(batches):
    for workload in dict.fromkeys(batch["workload"] for batch in batches):
        batch = next(batch for batch in batches if batch["workload"] == workload)
        manifest, traces = trace_inputs(workload)
        data = json.loads(manifest.read_text())
        if data.get("trace_source", TRACE_ROOT) == TRACE_ROOT:
            traces.mkdir(parents=True, exist_ok=True)

            def fetch(entry):
                instance, expected = entry
                name = f"{instance}.traj.json"
                download(f"{TRACE_ROOT}/{instance}/{name}", traces / name, expected)

            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(fetch, data["trace_hashes"].items()))
        result = subprocess.check_output(PYTHON + [
            str(HARNESS / "replay.py"), "--audit", "--manifest", str(manifest),
            "--trace-dir", str(traces), "--turns", str(batch["turns"]),
        ])
        report = json.loads(result)
        sessions = len(report["traces"])
        gaps = report["timed_tool_gaps"]
        if sessions != batch["sessions"] or gaps != sessions * (batch["turns"] - 1):
            raise ValueError(f"{workload}: unexpected session or tool-gap count")
        print(f"{workload}: verified {sessions} traces and {gaps} timed tool gaps", flush=True)


def environment():
    env = {key: value for key, value in os.environ.items() if not key.startswith("CONTINUUM_")}
    env.update(
        UV_CACHE_DIR=str(RUNTIME / "uv-cache"), UV_LINK_MODE="hardlink",
        UV_PYTHON_INSTALL_DIR=str(RUNTIME / "python"), HF_HOME=str(RUNTIME / "huggingface"),
        VLLM_USE_PRECOMPILED="1", VLLM_PRECOMPILED_WHEEL_LOCATION=str(WHEEL),
        PYTHONDONTWRITEBYTECODE="1",
    )
    return env


def prepare(batches, env):
    git = ["git", "-C", str(CHECKOUT)]
    CHECKOUT.mkdir(parents=True, exist_ok=True)
    if not (CHECKOUT / ".git").is_dir():
        subprocess.run(git + ["init", "-q"], check=True)
    head = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True)
    if head.stdout.strip() != COMMIT:
        subprocess.run(git + [
            "fetch", "--depth", "1", "https://github.com/Hanchenli/vllm-continuum.git", COMMIT,
        ], check=True)
        subprocess.run(git + ["checkout", "--detach", "FETCH_HEAD"], check=True)

    WHEELS.mkdir(parents=True, exist_ok=True)
    download(WHEEL_URL, WHEEL, WHEEL_SHA)
    modes = {mode for batch in batches for mode in batch["modes"]}
    builds = ["vllm", "continuum-preview"]
    if "cpu-offload" in modes:
        if not list(WHEELS.glob("lmcache-0.3.7-*.whl")):
            subprocess.run(PYTHON + [str(HARNESS / "build_lmcache_wheel.py"), str(WHEELS)], check=True, env=env)
        env["CONTINUUM_LMCACHE_WHEEL"] = str(next(WHEELS.glob("lmcache-0.3.7-*.whl")))
        builds.append("cpu-offload")
    subprocess.run([
        "uv", "run", "--no-project", "--python", "3.11", "--with", "huggingface-hub==0.34.4",
        "hf", "download", MODEL, "--revision", MODEL_REVISION,
        "--include", "*.json", "*.safetensors", "--exclude", "original/*",
    ], check=True, env=env)
    for mode in builds:
        subprocess.run(["bash", str(HARNESS / "serve.sh"), mode, str(CHECKOUT), "prepare"], check=True, env=env)


def run_batch(batch, output, env, smoke):
    name = batch["summary"]
    manifest, traces = trace_inputs(batch["workload"])
    long = batch["turns"] == 11
    chunk = batch["chunk_tokens"]
    profile_suffix = "-long" if long else f"-chunk{chunk}" if chunk != 2048 else ""
    source = batch["workload"]
    modes = batch["modes"]
    cells_path = output / "raw" / name
    summaries = output / "summaries"
    summaries.mkdir(parents=True, exist_ok=True)
    append_no_pin = name == "a100-pressure-sweep"
    batch_env = dict(
        env, CONTINUUM_SWEEP_LOAD=batch["load"], CONTINUUM_SWEEP_MANIFEST=str(manifest),
        CONTINUUM_SWEEP_TURNS=str(2 if smoke else batch["turns"]),
        CONTINUUM_SWEEP_SESSIONS=str(2 if smoke else batch["sessions"]),
        CONTINUUM_SWEEP_MODES=" ".join(modes[:-1] if append_no_pin else modes),
        CONTINUUM_PRESSURE_APPEND_NO_PIN=str(int(append_no_pin)),
        CONTINUUM_GPU_BLOCKS=str(batch["kv_blocks"]), CONTINUUM_MAX_MODEL_LEN=str(batch["max_context"]),
        CONTINUUM_BATCHED_TOKENS=str(chunk), CONTINUUM_MAX_NUM_SEQS=str(batch["max_sequences"] or ""),
        CONTINUUM_SWEEP_TIMEOUT=str(1800 if long else 360),
        CONTINUUM_REQUEST_TIMEOUT=str(900 if long else 180),
        CONTINUUM_PREFILL_PROFILE=str(INPUTS / "prefill" / f"a100-prefill-profile{profile_suffix}.json"),
        CONTINUUM_TOOL_HISTORY=str(INPUTS / f"{source}-tool-history.json"),
    )
    print(f"{name}: {source}, {batch['rate']:g} sessions/s, {batch['kv_blocks']} KV blocks", flush=True)
    subprocess.run([
        "bash", str(HARNESS / "run_pressure_sweep.sh"), str(CHECKOUT), str(traces),
        str(cells_path), *map(str, batch["seeds"]),
    ], check=True, env=batch_env)
    cells = [
        cell for seed in batch["seeds"]
        for cell in summarize_group(cells_path, batch["load"], modes, None, seed)
    ]
    for cell in cells:
        seed = str(cell["arrival_seed"])
        if not smoke and cell["workload_sha256"] != batch["workload_digests"][seed]:
            raise ValueError(f"{name}, seed {seed}: workload digest differs from the published run")
    target = summaries / f"{name}.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps({"cells": cells}, indent=2) + "\n")
    temporary.replace(target)
    print(target, flush=True)


def main():
    batches = json.loads((INPUTS / "report-batches.json").read_text())
    by_name = {batch["summary"].removeprefix("a100-"): batch for batch in batches}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batches", nargs="*", metavar="BATCH")
    parser.add_argument("--list", action="store_true", help="show available report batches")
    parser.add_argument("--audit", action="store_true", help="download and verify traces without a GPU")
    parser.add_argument("--smoke", action="store_true", help="run two sessions in stock, fixed and adaptive modes")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    if args.list:
        for name, batch in by_name.items():
            print(f"{name:21} {batch['workload']:22} {batch['rate']:4g} sessions/s   "
                  f"{len(batch['seeds']) * len(batch['modes']):2} cells")
        return
    unknown = set(args.batches) - by_name.keys() - {"all"}
    if unknown:
        parser.error(f"unknown batch: {', '.join(sorted(unknown))}")
    if args.smoke and (args.batches or args.audit):
        parser.error("--smoke runs its own batch")
    selected = batches if not args.batches or "all" in args.batches else [by_name[name] for name in args.batches]
    env = environment()
    os.environ.update({key: env[key] for key in ("UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR")})
    if args.smoke:
        selected = [dict(
            by_name["curve-pressure"], summary="smoke", seeds=[6803],
            modes=["vllm", "continuum-preview", "continuum-adaptive"],
        )]
    if not args.batches and not (args.smoke or args.audit):
        parser.error("choose a batch or use all")
    RUNTIME.mkdir(exist_ok=True)
    with (RUNTIME / "run.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "another reproduction run is active\n")
        audit(selected)
        if args.audit:
            return
        prepare(selected, env)
        for batch in selected:
            run_batch(batch, args.output.resolve(), env, args.smoke)


if __name__ == "__main__":
    main()
