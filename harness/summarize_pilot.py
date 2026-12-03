import json
from pathlib import Path
import re
from statistics import mean, median, quantiles

from .replay import ADAPTIVE_MODES, CONTINUUM_MODES, NO_PIN_MODE, OFFLOAD_MODES


CPU_RETRIEVAL = re.compile(r"Retrieved (\d+) out of \d+ required tokens")
CPU_REQUEST_RETRIEVAL = re.compile(
    r"Retrieved (\d+) out of \d+ required tokens[^\n]*request_id=(cmpl-[\w-]+)"
)
# the preview's fixed ttl; adaptive runs log the ttl chosen for each pin.
PIN_TTL_SECONDS = 2.0


def core_request_id(request_id: str, records: dict) -> str:
    if request_id in records:
        return request_id
    if f"{request_id}-0" in records:
        return f"{request_id}-0"
    raise ValueError(f"missing instrumentation for request {request_id}")


def read_pins(path: Path, sessions: list[dict]) -> tuple[list[dict], list[dict], int]:
    """Return the pins, the adaptive TTL decisions, and pins released for space."""
    history = json.loads(path.read_text())
    decisions = []
    released_for_space = 0
    other_activity = sorted(
        (event["waiting_to_running"], instance_id)
        for instance_id, events in history.items()
        for event in events if "waiting_to_running" in event
    )
    pins = []
    for session in sessions:
        instance_id = session["instance_id"]
        active = None
        finished = 0
        decision = None
        for event in history[instance_id]:
            if "Request_departure_time" in event:
                finished += 1
            if "ttl_decision_time" in event:
                decision = {"instance_id": instance_id, "after_turn": finished, **event}
                decisions.append(decision)
            if "pin_released_for_space_time" in event:
                released_for_space += 1
            if "pinned_time" in event:
                if active is not None or not 1 <= finished < len(session["turns"]):
                    raise ValueError(f"{instance_id}: invalid pin sequence")
                if decision is not None and decision["after_turn"] != finished:
                    raise ValueError(f"{instance_id}: pin without a TTL decision for turn {finished}")
                ttl = decision["ttl_seconds"] if decision is not None else None
                active = finished, event["pinned_time"], ttl
            if "unpinned_time" in event:
                if active is None:
                    raise ValueError(f"{instance_id}: unpin without a matching pin")
                turn, pinned_at, ttl = active
                unpinned_at = event["unpinned_time"]
                pin = {
                    "instance_id": instance_id,
                    "after_turn": turn,
                    "seconds": unpinned_at - pinned_at,
                }
                if ttl is not None:
                    pin["ttl_seconds"] = ttl
                else:
                    ttl = PIN_TTL_SECONDS
                pins.append({
                    **pin,
                    "tool_gap_seconds": session["turns"][turn - 1]["inter_turn_gap_seconds"],
                    "other_session_admitted_after_ttl": any(
                        pinned_at + ttl < timestamp < unpinned_at
                        and other_id != instance_id
                        for timestamp, other_id in other_activity
                    ),
                })
                active = None
        if active is not None or finished != len(session["turns"]):
            raise ValueError(f"{instance_id}: incomplete scheduler history")
    return pins, decisions, released_for_space


def summarize_decisions(decisions: list[dict], pins: list[dict], released_for_space: int) -> dict:
    chosen = [decision["ttl_seconds"] for decision in decisions]
    pinned = [ttl for ttl in chosen if ttl > 0.01]
    sources = {}
    for decision in decisions:
        sources[decision["source"]] = sources.get(decision["source"], 0) + 1
    return {
        "ttl_decisions": len(decisions),
        "ttl_decisions_pinned": len(pinned),
        "ttl_sources": dict(sorted(sources.items())),
        "median_chosen_ttl_seconds": median(pinned) if pinned else None,
        "max_chosen_ttl_seconds": max(pinned) if pinned else None,
        "mean_benefit_seconds": mean(decision["benefit_seconds"] for decision in decisions),
        "mean_queue_delay_estimate_seconds": mean(
            decision["queue_delay_seconds"] for decision in decisions
        ),
        "final_queue_delay_estimate_seconds": max(
            decisions, key=lambda decision: decision["ttl_decision_time"]
        )["queue_delay_seconds"],
        "pins_over_ttl_plus_0_1_seconds": sum(
            pin["seconds"] > pin.get("ttl_seconds", PIN_TTL_SECONDS) + 0.1 for pin in pins
        ),
        "pins_released_for_space": released_for_space,
        "median_observed_pin_seconds": median(pin["seconds"] for pin in pins) if pins else None,
    }


def summarize(path: Path, load: str, mode: str) -> tuple[dict, dict]:
    replay = json.loads((path / "replay.json").read_text())
    if replay["load"] != load or replay["mode"] != mode:
        raise ValueError(f"{path}: replay metadata differs from the expected cell")
    spans = [json.loads(line) for line in (path / "queue.jsonl").read_text().splitlines()]
    queue = {span["request_id"]: span["queue_seconds"] for span in spans}
    cpu_retrievals = {}
    worker_retrieved = 0
    if mode in OFFLOAD_MODES:
        log = (path / "server.log").read_text()
        for tokens, request_id in CPU_REQUEST_RETRIEVAL.findall(log):
            cpu_retrievals[request_id] = cpu_retrievals.get(request_id, 0) + int(tokens)
        worker_retrieved = sum(map(int, CPU_RETRIEVAL.findall(log)))
    turns = []
    for session in replay["sessions"]:
        for turn in session["turns"]:
            request_id = core_request_id(turn["request_id"], queue)
            turn["queue_seconds"] = queue.pop(request_id)
            turn["cpu_kv_retrieved_tokens"] = cpu_retrievals.pop(request_id, 0)
            turns.append(turn)
    if cpu_retrievals or sum(turn["cpu_kv_retrieved_tokens"] for turn in turns) != worker_retrieved:
        raise ValueError(f"{path}: LMCache worker retrievals did not match the replay requests")
    # archived pilot replays predate turns_per_session and always ran four turns.
    per_session = replay.get("turns_per_session", 4)
    if any(len(session["turns"]) != per_session for session in replay["sessions"]):
        raise ValueError(f"{path}: a session did not finish all {per_session} turns")
    if len(spans) != len(turns) or queue or min(t["queue_seconds"] for t in turns) < 0:
        raise ValueError(f"{path}: queue instrumentation does not match the replayed requests")
    pins, decisions, released_for_space = (
        read_pins(path / "scheduler_timestamps", replay["sessions"])
        if mode in CONTINUUM_MODES else ([], [], 0)
    )
    if mode == NO_PIN_MODE and pins:
        raise ValueError(f"{path}: the no-pin condition logged active pins")
    instrumented = mode in ADAPTIVE_MODES
    if instrumented and not decisions:
        raise ValueError(f"{path}: missing ttl decisions")
    if not instrumented and decisions:
        raise ValueError(f"{path}: a fixed-TTL mode logged adaptive TTL decisions")
    if mode != "continuum-adaptive-release" and released_for_space:
        raise ValueError(f"{path}: pins were released for space without the Sec. 5.2 switch")
    replay["pins"] = pins
    busy_overruns = [pin for pin in pins if pin["other_session_admitted_after_ttl"]]
    queued = [turn["queue_seconds"] for turn in turns]
    reprefill = [turn["initial_prior_prefix_reprefill_tokens"] for turn in turns if turn["prior_prefix_tokens"]]
    summary = {
        "mode": mode,
        "load": load,
        "arrival_rate": replay["arrival_rate_sessions_per_second"],
        "workload_sha256": replay["workload_sha256"],
        "tool_gap_scale": replay.get("tool_gap_scale", 1.0),
        "sessions": len(replay["sessions"]),
        "requests": len(turns),
        "max_arrival_lag_seconds": max(s["arrival_lag_seconds"] for s in replay["sessions"]),
        "mean_session_seconds": replay["mean_completion_seconds"],
        "median_session_seconds": median(s["completion_seconds"] for s in replay["sessions"]),
        "p95_session_seconds": replay["p95_completion_seconds"],
        "median_queue_seconds": median(queued),
        "mean_queue_seconds": mean(queued),
        "p95_queue_seconds": quantiles(queued, n=20, method="inclusive")[-1],
        "mean_initial_reprefill_tokens_per_followup": mean(reprefill),
        "cpu_kv_worker_retrieved_tokens": worker_retrieved,
        "turns_with_cpu_retrieval": sum(turn["cpu_kv_retrieved_tokens"] > 0 for turn in turns),
        "pins": len(pins),
        "pins_over_2_1_seconds": sum(pin["seconds"] > PIN_TTL_SECONDS + 0.1 for pin in pins),
        "pins_past_ttl_with_other_session_admitted": len(busy_overruns),
        "longest_pin_with_other_session_admitted_after_ttl": max(
            busy_overruns, key=lambda pin: pin["seconds"], default=None
        ),
        "longest_pin": max(pins, key=lambda pin: pin["seconds"], default=None),
    }
    if instrumented:
        summary.update(summarize_decisions(decisions, pins, released_for_space))
    if replay.get("arrival_order_shuffled"):
        first_queue = [session["turns"][0]["queue_seconds"] for session in replay["sessions"]]
        followup_queue = [
            turn["queue_seconds"] for session in replay["sessions"] for turn in session["turns"][1:]
        ]
        summary.update(
            arrival_window_seconds=replay["arrival_offsets_seconds"][-1],
            p95_first_turn_queue_seconds=quantiles(first_queue, n=20, method="inclusive")[-1],
            p95_followup_queue_seconds=quantiles(followup_queue, n=20, method="inclusive")[-1],
        )
    return summary, replay


def summarize_group(results: Path, load: str, modes: tuple[str, ...],
                    joined_dir: Path | None, seed: int | None = None) -> list[dict]:
    prefix = f"{seed}-" if seed is not None else ""
    cells = []
    for mode in modes:
        name = f"{prefix}{load}-{mode}"
        summary, replay = summarize(results / name, load, mode)
        if seed is not None:
            if replay["arrival_seed"] != seed:
                raise ValueError(f"{name}: arrival seed differs from the expected cell")
            if load != "pressure" and not replay.get("arrival_order_shuffled"):
                raise ValueError(f"{name}: expected a shuffled trace order")
            summary["arrival_seed"] = seed
        cells.append(summary)
        if joined_dir:
            (joined_dir / f"{name}.json").write_text(json.dumps(replay, indent=2) + "\n")
    if len({cell["workload_sha256"] for cell in cells}) != 1:
        raise ValueError(f"{prefix}{load}: paired workload digests differ")
    return cells
