import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
from statistics import mean, quantiles
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


TRACE_ROOT = (
    "https://swe-bench-submissions.s3.amazonaws.com/bash-only/"
    "20251211_mini-v1.17.2_gpt-5.2-2025-12-11/trajs"
)
TRACE_HASHES = {
    "astropy__astropy-12907": "81409c6857c5a0b77b85b6efbe74d76b00ce24584833e825235293f1ee7d7f12",
    "astropy__astropy-13033": "6b69069a0c3dc6dccd9ea18f4340d0e81029d3f3a5450d31f546b78ac61ae7e3",
    "astropy__astropy-13236": "481259b79fb8c1f1a54abbc7f4deb57e279bc685819739b439d90bf77a007198",
    "astropy__astropy-13398": "250c04d64cc39d3e93e98d0ba5f4579c069ed521f94a873ff3678670cc5b19a6",
    "astropy__astropy-13453": "3a1c635db64024b14ff58707968d187d84a57c9304f5efbd78062cb36445bff7",
}
MODES = ("vllm", "cpu-offload", "continuum-preview")
NO_PIN_MODE = "continuum-no-pin"
ADAPTIVE_MODES = ("continuum-adaptive", "continuum-adaptive-release")
CONTINUUM_MODES = ("continuum-preview", NO_PIN_MODE, *ADAPTIVE_MODES)
OFFLOAD_MODES = ("cpu-offload",)
ALL_MODES = (*MODES, NO_PIN_MODE, *ADAPTIVE_MODES)
BASH_BLOCK = re.compile(r"```bash\s*\n(.*?)\n```", re.DOTALL)
OBSERVATION = re.compile(r"<(returncode|exit_code|output|stdout)>", re.IGNORECASE)


@dataclass(frozen=True)
class RecordedTurn:
    assistant_text: str
    tool_name: str | None = None
    observation: str = ""
    delay_seconds: float = 0.0


@dataclass(frozen=True)
class Trace:
    instance_id: str
    initial_prompt: str
    turns: list[RecordedTurn]


@dataclass(frozen=True)
class ReplayTurn:
    prompt_tokens: list[int]
    decode_tokens: int
    tool_name: str | None
    delay_seconds: float


def load_trace(instance_id: str, trace_dir: Path | None,
               expected_hash: str, max_turns: int | None = None) -> Trace:
    filename = f"{instance_id}.traj.json"
    if trace_dir is None:
        with urlopen(f"{TRACE_ROOT}/{instance_id}/{filename}", timeout=30) as response:
            raw = response.read()
    else:
        raw = (trace_dir / filename).read_bytes()
    if sha256(raw).hexdigest() != expected_hash:
        raise ValueError(f"{instance_id}: trace checksum differs from the verified copy")

    return parse_trace(instance_id, raw, max_turns)


def parse_trace(instance_id: str, raw: bytes, max_turns: int | None = None) -> Trace:
    source = json.loads(raw)
    messages = source["messages"]
    assistant_indices = [
        i for i, message in enumerate(messages) if message["role"] == "assistant"
    ][:max_turns]
    if not assistant_indices:
        raise ValueError(f"{instance_id}: no assistant turns")

    initial_prompt = "".join(
        f"{message['role']}:\n{message['content']}\n" for message in messages[:assistant_indices[0]]
    ) + "assistant:\n"

    turns = []
    for index, next_index in zip(assistant_indices, assistant_indices[1:]):
        assistant = messages[index]
        observation = messages[index + 1]
        if next_index != index + 2 or observation["role"] not in ("user", "tool"):
            raise ValueError(f"{instance_id}: expected one observation at message {index}")
        tool_name = None
        if observation["role"] == "tool":
            tool_name = observation.get("name")
            if not isinstance(tool_name, str) or not tool_name.strip():
                raise ValueError(f"{instance_id}: missing tool name at message {index}")
        elif OBSERVATION.search(observation["content"]):
            commands = BASH_BLOCK.findall(assistant["content"])
            if len(commands) != 1 or not commands[0].strip():
                raise ValueError(f"{instance_id}: no single tool call at message {index}")
            tool_name = commands[0].split()[0]
        start, end = assistant.get("timestamp"), observation.get("timestamp")
        if not all(type(value) in (int, float) and math.isfinite(value) for value in (start, end)):
            raise ValueError(f"{instance_id}: missing tool timestamps at message {index}")
        if end < start:
            raise ValueError(f"{instance_id}: timestamps go backwards at message {index}")
        turns.append(RecordedTurn(
            assistant["content"], tool_name, observation["content"], end - start
        ))

    turns.append(RecordedTurn(messages[assistant_indices[-1]]["content"]))
    return Trace(instance_id, initial_prompt, turns)


def request_json(url: str, body: dict, timeout: float):
    return urlopen(Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    ), timeout=timeout)


def apply_tool_profile(trace: Trace, profile: dict) -> Trace:
    waits = profile["seconds_by_instance"][trace.instance_id]
    # a smoke run can request a prefix of a full-length profile.
    if len(waits) < len(trace.turns) - 1:
        raise ValueError(f"{trace.instance_id}: too few assigned tool waits")
    turns = []
    for turn, wait in zip(trace.turns[:-1], waits):
        if not turn.tool_name or type(wait) not in (int, float) or not math.isfinite(wait) or wait <= 0:
            raise ValueError(f"{trace.instance_id}: invalid profiled tool wait")
        turns.append(replace(turn, tool_name=profile["tool"], delay_seconds=wait))
    return replace(trace, turns=turns + [trace.turns[-1]])


def tokenize(args: argparse.Namespace, text: str, *, special_tokens: bool = False) -> list[int]:
    with request_json(f"{args.url}/tokenize", {
        "model": args.model, "prompt": text, "add_special_tokens": special_tokens,
    }, args.timeout) as response:
        return json.load(response)["tokens"]


def prepare_trace(args: argparse.Namespace, trace: Trace, filler_token: int) -> list[ReplayTurn]:
    prompt = tokenize(args, trace.initial_prompt, special_tokens=True)
    recorded_turns = trace.turns[:args.turns]
    replay_turns = []
    for index, turn in enumerate(recorded_turns):
        decode_tokens = len(tokenize(args, turn.assistant_text))
        if decode_tokens < 1:
            raise ValueError(f"{trace.instance_id}: empty response at turn {index + 1}")
        if args.max_model_len and len(prompt) + decode_tokens > args.max_model_len:
            raise ValueError(f"{trace.instance_id}: turn {index + 1} exceeds the context limit")
        last = index == len(recorded_turns) - 1
        replay_turns.append(ReplayTurn(
            prompt, decode_tokens, None if last else turn.tool_name,
            0.0 if last else turn.delay_seconds * args.tool_gap_scale,
        ))
        if not last:
            suffix = tokenize(args, f"\nuser:\n{turn.observation}\nassistant:\n")
            # repeat one allowed token so the next request has the exact generated prefix
            prompt = prompt + [filler_token] * decode_tokens + suffix
    return replay_turns


def complete(args: argparse.Namespace, instance_id: str, turn: ReplayTurn, filler_token: int,
             last: bool) -> dict:
    body = {
        "model": args.model,
        "prompt": turn.prompt_tokens,
        "max_tokens": turn.decode_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "allowed_token_ids": [filler_token],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if args.mode in CONTINUUM_MODES:
        body.update(job_id=instance_id, is_last_step=last, this_func_call=turn.tool_name)

    first_token = usage = request_id = None
    done = False
    start = time.monotonic()
    with request_json(f"{args.url}/v1/completions", body, args.timeout) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].strip()
            if payload == b"[DONE]":
                done = True
                break
            chunk = json.loads(payload)
            request_id = chunk.get("id", request_id)
            if "error" in chunk:
                raise ValueError(f"{instance_id}: server returned a streaming error")
            if first_token is None and any(choice.get("text") for choice in chunk.get("choices", [])):
                first_token = time.monotonic() - start
            if chunk.get("usage"):
                usage = chunk["usage"]

    if not done or usage is None or first_token is None:
        raise ValueError(f"{instance_id}: incomplete completion stream")
    if usage["completion_tokens"] != turn.decode_tokens or usage["prompt_tokens"] != len(turn.prompt_tokens):
        raise ValueError(f"{instance_id}: server token counts differ from the replay plan")
    return {
        "request_id": request_id,
        "latency_seconds": time.monotonic() - start,
        "ttft_seconds": first_token,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "server_reported_cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
        "tool_name": turn.tool_name,
        "inter_turn_gap_seconds": turn.delay_seconds,
    }


def replay_session(args: argparse.Namespace, instance_id: str, turns: list[ReplayTurn],
                   filler_token: int, arrival: float) -> dict:
    time.sleep(max(0, arrival - time.monotonic()))
    session_start = time.monotonic()
    results = []
    for index, turn in enumerate(turns):
        result = complete(args, instance_id, turn, filler_token, index == len(turns) - 1)
        if index:
            previous = turns[index - 1]
            prior_prefix = len(previous.prompt_tokens) + previous.decode_tokens - 1
        else:
            prior_prefix = 0
        result["prior_prefix_tokens"] = prior_prefix
        result["initial_prior_prefix_reprefill_tokens"] = max(
            0, prior_prefix - result["server_reported_cached_tokens"]
        )
        results.append(result)
        if turn.delay_seconds:
            time.sleep(turn.delay_seconds)
    return {
        "instance_id": instance_id,
        "arrival_lag_seconds": session_start - arrival,
        "completion_seconds": time.monotonic() - session_start,
        "turns": results,
    }


def workload_digest(plans: list[tuple[str, list[ReplayTurn]]], filler_token: int,
                    schedule: float | list[float]) -> str:
    digest = sha256()
    digest.update(json.dumps((filler_token, schedule)).encode())
    for instance_id, turns in plans:
        digest.update(json.dumps(instance_id).encode())
        for turn in turns:
            digest.update(json.dumps((turn.prompt_tokens, turn.decode_tokens, turn.tool_name,
                                      turn.delay_seconds)).encode())
    return digest.hexdigest()


def arrival_schedule(sessions: int, seed: int, rate: float) -> list[float]:
    rng = random.Random(seed)
    arrivals = [0.0]
    for _ in range(1, sessions):
        arrivals.append(arrivals[-1] + rng.expovariate(1.0) / rate)
    return arrivals


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay hash-verified trajectories and timed tool calls.")
    parser.add_argument("--mode", choices=ALL_MODES, default="vllm")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="NousResearch/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--sessions", type=int, help="default: two smoke sessions or the full manifest")
    parser.add_argument("--turns", type=int, default=2, help="turns per session, including its last request")
    parser.add_argument("--tool-gap-scale", type=float, default=1.0,
                        help="multiply recorded tool waits by this factor during replay")
    parser.add_argument("--arrival-spacing", type=float, default=0.1, help="seconds between session arrivals")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--trace-dir", type=Path, help="read hash-verified trajectories from this directory")
    parser.add_argument("--manifest", type=Path, help="JSON file with trace digests, seed, and arrival rates")
    parser.add_argument("--load", help="arrival rate label from the manifest")
    parser.add_argument("--seed", type=int, help="override the manifest's arrival seed")
    parser.add_argument("--shuffle-traces", action="store_true",
                        help="shuffle the trace-to-arrival assignment deterministically for each seed")
    parser.add_argument("--max-model-len", type=int, default=0, help="optional context limit check")
    parser.add_argument("--audit", action="store_true", help="verify the trace timings without a model server")
    args = parser.parse_args()
    if not math.isfinite(args.tool_gap_scale) or args.tool_gap_scale <= 0:
        parser.error("--tool-gap-scale must be finite and positive")
    if args.turns < 1 or not math.isfinite(args.arrival_spacing) or args.arrival_spacing < 0:
        parser.error("--turns must be positive and --arrival-spacing must be finite and nonnegative")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    args.url = args.url.rstrip("/")

    try:
        manifest = json.loads(args.manifest.read_text()) if args.manifest else None
        hashes = manifest["trace_hashes"] if manifest else TRACE_HASHES
        source = manifest.get("trace_source", TRACE_ROOT) if manifest else TRACE_ROOT
        if source != TRACE_ROOT and args.trace_dir is None:
            raise ValueError("a local trace source requires --trace-dir")
        count = args.sessions if args.sessions is not None else len(hashes) if manifest else 2
        if not 1 <= count <= len(hashes):
            raise ValueError(f"--sessions must be in 1..{len(hashes)}")
        if args.load and not manifest:
            raise ValueError("--load requires --manifest")
        if args.seed is not None and not args.load:
            raise ValueError("--seed requires --load")
        if args.shuffle_traces and not args.load:
            raise ValueError("--shuffle-traces requires --load")
        seed = args.seed
        if args.load and seed is None:
            seed = manifest["seed"]
        instances = list(hashes)[:count]
        if args.shuffle_traces:
            random.Random(f"trace-order:{seed}").shuffle(instances)
        traces = [
            load_trace(instance_id, args.trace_dir, hashes[instance_id],
                       args.turns if manifest else None)
            for instance_id in instances
        ]
        if manifest and any(len(trace.turns) != args.turns for trace in traces):
            raise ValueError("at least one trajectory is shorter than the requested replay")
        profile = manifest.get("tool_profile") if manifest else None
        if profile:
            traces = [apply_tool_profile(trace, profile) for trace in traces]
        report = {
            "tool_gap_scale": args.tool_gap_scale,
            "trace_source": source,
            "traces": [{
                "instance_id": trace.instance_id,
                "sha256": hashes[trace.instance_id],
                "timed_tool_gaps": sum(turn.tool_name is not None for turn in trace.turns),
            } for trace in traces],
        }
        if args.shuffle_traces:
            report["arrival_order_shuffled"] = True
        if profile:
            report["tool_profile"] = profile["name"]
        if args.audit:
            report["timed_tool_gaps"] = sum(row["timed_tool_gaps"] for row in report["traces"])
        else:
            filler_tokens = tokenize(args, "x")
            if len(filler_tokens) != 1:
                raise ValueError("the selected model must encode the replay filler as one token")
            filler_token = filler_tokens[0]
            plans = [(trace.instance_id, prepare_trace(args, trace, filler_token)) for trace in traces]
            if args.load:
                rate = manifest["arrival_rates"][args.load]
                offsets = arrival_schedule(count, seed, rate)
                report.update(load=args.load, arrival_rate_sessions_per_second=rate, arrival_seed=seed)
            else:
                offsets = [index * args.arrival_spacing for index in range(count)]
                report["arrival_spacing_seconds"] = args.arrival_spacing
            with ThreadPoolExecutor(max_workers=len(traces)) as pool:
                epoch = time.monotonic() + 0.1
                futures = [
                    pool.submit(replay_session, args, instance_id, turns, filler_token, epoch + offset)
                    for (instance_id, turns), offset in zip(plans, offsets)
                ]
                sessions = [future.result() for future in futures]
            durations = [session["completion_seconds"] for session in sessions]
            report.update(
                mode=args.mode, model=args.model, turns_per_session=args.turns,
                arrival_offsets_seconds=offsets,
                workload_sha256=workload_digest(plans, filler_token,
                                                offsets if args.load else args.arrival_spacing),
                sessions=sessions, mean_completion_seconds=mean(durations),
                p95_completion_seconds=quantiles(durations, n=20, method="inclusive")[-1]
                if len(durations) > 1 else durations[0],
            )
        print(json.dumps(report, indent=2))
    except (URLError, OSError, KeyError, ValueError) as error:
        parser.exit(1, f"replay failed: {error}\n")


if __name__ == "__main__":
    main()
