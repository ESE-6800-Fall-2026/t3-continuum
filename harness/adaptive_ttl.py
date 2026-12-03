"""Adaptive KV-cache time-to-live from the Continuum paper.

Implements the TTL choice in arXiv 2511.02230v7, Sec. 4.1-4.2 (Eq. 2):

    ttl = argmax over tau of  P(tau, f) * (T * eta + PrefillReload(r)) - tau

where P(tau, f) is the empirical CDF of recorded durations for tool f, T is a
sliding-window average queueing delay of evicted requests, eta is the
memoryfulness factor -Corr(k, N - k), and PrefillReload(r) is the profiled time to
recompute the request's context. The candidates for tau are 0 and every recorded
duration.

This module is plain Python with no vLLM imports, so it can be unit-tested
anywhere. serve.sh copies it into the authors' checkout as
vllm/v1/core/adaptive_ttl.py, where the continuum-adaptive-ttl patch imports it.
It must stay compatible with Python 3.11, the version the serving environment uses.

Where the paper does not specify a detail, the choice made here is marked
INTERPRETATION and should be reported as such.
"""

from __future__ import annotations

from bisect import bisect_right, insort
from collections import deque
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

# sec. 4.2: per-tool estimation needs more than k records.
DEFAULT_MIN_SAMPLES = 100
# interpretation: the paper does not state the window length used for t.
DEFAULT_QUEUE_WINDOW = 32


@dataclass(frozen=True)
class PrefillProfile:
    """Prefill time in seconds as c0 + c1 * n + c2 * n**2 for n context tokens."""

    coefficients: tuple[float, float, float]
    max_tokens: int

    def seconds(self, tokens: int) -> float:
        c0, c1, c2 = self.coefficients
        return max(0.0, c0 + c1 * tokens + c2 * tokens * tokens)


@dataclass(frozen=True)
class Decision:
    ttl_seconds: float
    tool: Optional[str]
    source: str
    samples: int
    probability: float
    benefit_seconds: float
    queue_delay_seconds: float
    eta: float
    reload_seconds: float
    reload_tokens: int

    def as_dict(self) -> dict:
        return asdict(self)


def fit_quadratic(points: Sequence[tuple[float, float]]) -> tuple[float, float, float]:
    """Least-squares fit of seconds = c0 + c1 * n + c2 * n**2."""
    if len({n for n, _ in points}) < 3:
        raise ValueError("a quadratic fit needs at least three distinct token counts")
    # fit in thousands of tokens so the normal equations stay well conditioned.
    scaled = [(n / 1000.0, seconds) for n, seconds in points]
    sums = [sum(x ** power for x, _ in scaled) for power in range(5)]
    rhs = [sum(seconds * x ** power for x, seconds in scaled) for power in range(3)]
    matrix = [[sums[row + col] for col in range(3)] + [rhs[row]] for row in range(3)]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda row: abs(matrix[row][col]))
        if abs(matrix[pivot][col]) < 1e-12:
            raise ValueError("the profile points do not determine a quadratic")
        matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
        for row in range(3):
            if row != col:
                factor = matrix[row][col] / matrix[col][col]
                matrix[row] = [a - factor * b for a, b in zip(matrix[row], matrix[col])]
    a0, a1, a2 = (matrix[row][3] / matrix[row][row] for row in range(3))
    return a0, a1 / 1000.0, a2 / 1_000_000.0


def _finite_nonnegative(values: Iterable[float], label: str) -> list[float]:
    result = []
    for value in values:
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{label}: expected finite nonnegative seconds, got {value!r}")
        result.append(float(value))
    return result


def load_prefill_profile(path: str | Path) -> PrefillProfile:
    data = json.loads(Path(path).read_text())
    coefficients = data["coefficients"]
    if len(coefficients) != 3 or not all(
        type(value) in (int, float) and math.isfinite(value) for value in coefficients
    ):
        raise ValueError(f"{path}: coefficients must be three finite numbers")
    max_tokens = int(data["max_tokens"])
    if max_tokens < 1:
        raise ValueError(f"{path}: max_tokens must be positive")
    profile = PrefillProfile(tuple(float(value) for value in coefficients), max_tokens)
    checkpoints = [max_tokens * step // 8 for step in range(1, 9)]
    if any(profile.seconds(tokens) <= 0 for tokens in checkpoints):
        raise ValueError(f"{path}: the fitted prefill time is not positive over the profiled range")
    return profile


def load_tool_history(path: str | Path) -> dict[str, list[float]]:
    data = json.loads(Path(path).read_text())
    tools = data["tools"]
    if not isinstance(tools, dict):
        raise ValueError(f"{path}: 'tools' must map tool names to duration lists")
    return {
        str(tool): _finite_nonnegative(durations, f"{path}: {tool}")
        for tool, durations in tools.items()
    }


def memoryfulness(turn_counts: Iterable[int]) -> float:
    """eta = -Corr(k, N - k) over every turn k of every completed program with N turns.

    Returns 1.0 when the correlation is undefined, which matches the eta=1
    cold-start assumption in Sec. 4.2. When every program has the same number of
    turns, N - k is a linear function of k and eta is exactly 1.
    """
    pairs = [(k, n - k) for n in turn_counts for k in range(1, n + 1)]
    if len(pairs) < 2:
        return 1.0
    mean_k = sum(k for k, _ in pairs) / len(pairs)
    mean_r = sum(r for _, r in pairs) / len(pairs)
    covariance = sum((k - mean_k) * (r - mean_r) for k, r in pairs)
    spread_k = math.sqrt(sum((k - mean_k) ** 2 for k, _ in pairs))
    spread_r = math.sqrt(sum((r - mean_r) ** 2 for _, r in pairs))
    if spread_k == 0 or spread_r == 0:
        return 1.0
    return -covariance / (spread_k * spread_r)


def best_ttl(sorted_durations: Sequence[float], benefit_seconds: float) -> tuple[float, float]:
    """Maximize P(tau) * benefit - tau over tau in {0} and the recorded durations.

    Returns (tau, P(tau)). Ties go to the shorter TTL, so tau = 0 wins whenever no
    candidate has a positive value.
    """
    best_value, best_ttl_seconds, best_probability = 0.0, 0.0, 0.0
    count = len(sorted_durations)
    index = 0
    while index < count:
        tau = sorted_durations[index]
        covered = bisect_right(sorted_durations, tau, lo=index)
        probability = covered / count
        value = probability * benefit_seconds - tau
        if value > best_value:
            best_value, best_ttl_seconds, best_probability = value, tau, probability
        index = covered
    return best_ttl_seconds, best_probability


def cold_start_ttl(benefit_seconds: float) -> tuple[float, float]:
    """Default TTL assuming Exp(1) tool durations (Sec. 4.2, cold-start handling).

    For P(tau) = 1 - exp(-tau), the value (1 - exp(-tau)) * B - tau peaks at
    tau = ln B when B > 1, and is never positive otherwise.
    INTERPRETATION: the paper calls this a fixed default but gives no number, so
    it is evaluated here with the current benefit B.
    """
    if benefit_seconds <= 1.0:
        return 0.0, 0.0
    tau = math.log(benefit_seconds)
    return tau, 1.0 - math.exp(-tau)


class AdaptiveTTL:
    def __init__(
        self,
        profile: PrefillProfile,
        history: Optional[Mapping[str, Iterable[float]]] = None,
        *,
        min_samples: int = DEFAULT_MIN_SAMPLES,
        queue_window: int = DEFAULT_QUEUE_WINDOW,
    ) -> None:
        if min_samples < 0 or queue_window < 1:
            raise ValueError("min_samples must be nonnegative and queue_window positive")
        self.profile = profile
        frozen = os.getenv("CONTINUUM_FROZEN_TTL_SECONDS")
        self.frozen_ttl = None if frozen is None else float(frozen)
        if self.frozen_ttl is not None and (not math.isfinite(self.frozen_ttl) or self.frozen_ttl < 0):
            raise ValueError("the frozen ttl must be finite and nonnegative")
        self.min_samples = min_samples
        self._by_tool: dict[str, list[float]] = {}
        self._all: list[float] = []
        self._eviction_delays: deque[float] = deque(maxlen=queue_window)
        self._turn_counts: list[int] = []
        for tool, durations in (history or {}).items():
            for seconds in _finite_nonnegative(durations, f"history for {tool}"):
                self.observe_tool_duration(tool, seconds)

    def observe_tool_duration(self, tool: Optional[str], seconds: float) -> None:
        if tool is None or not math.isfinite(seconds) or seconds < 0:
            return
        insort(self._by_tool.setdefault(tool, []), seconds)
        insort(self._all, seconds)

    def observe_eviction_delay(self, seconds: float) -> None:
        if math.isfinite(seconds) and seconds >= 0:
            self._eviction_delays.append(seconds)

    def observe_program_turns(self, turns: int) -> None:
        if turns >= 1:
            self._turn_counts.append(turns)

    @property
    def queue_delay_seconds(self) -> float:
        """T: mean queueing delay of recently evicted requests, initially 0 (Sec. 4.2)."""
        if not self._eviction_delays:
            return 0.0
        return sum(self._eviction_delays) / len(self._eviction_delays)

    @property
    def eta(self) -> float:
        return memoryfulness(self._turn_counts)

    def samples_for(self, tool: Optional[str]) -> int:
        return len(self._by_tool.get(tool, ())) if tool is not None else 0

    def choose(self, tool: Optional[str], context_tokens: int) -> Decision:
        reload_seconds = self.profile.seconds(context_tokens)
        queue_delay = self.queue_delay_seconds
        tool_samples = self._by_tool.get(tool, []) if tool is not None else []
        if len(tool_samples) > self.min_samples:
            source, durations, eta = "tool", tool_samples, self.eta
        elif len(self._all) > self.min_samples:
            source, durations, eta = "global", self._all, self.eta
        else:
            source, durations, eta = "cold-start", None, 1.0
        benefit = queue_delay * eta + reload_seconds
        if self.frozen_ttl is not None:
            ttl = self.frozen_ttl
            source, durations, eta = "calibrated-static", None, 1.0
            probability = -math.expm1(-ttl)
            benefit = queue_delay + reload_seconds
        elif durations is None:
            ttl, probability = cold_start_ttl(benefit)
        else:
            ttl, probability = best_ttl(durations, benefit)
        return Decision(
            ttl_seconds=ttl,
            tool=tool,
            source=source,
            samples=0 if self.frozen_ttl is not None else len(durations if durations is not None else self._all),
            probability=probability,
            benefit_seconds=benefit,
            queue_delay_seconds=queue_delay,
            eta=eta,
            reload_seconds=reload_seconds,
            reload_tokens=context_tokens,
        )
