import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


MODES = {
    "vllm": ("Stock vLLM", "#0072B2"),
    "cpu-offload": ("CPU offload", "#B74A17"),
    "continuum-preview": ("Preview, pins on", "#087F65"),
    "continuum-no-pin": ("Preview, pins off", "#6950A1"),
    "continuum-adaptive": ("Preview, adaptive TTL", "#C2417F"),
}
SEEDS = range(6803, 6808)
DOT_OFFSETS = (-0.16, -0.08, 0, 0.08, 0.16)


def read_cells(results, filename):
    cells = json.loads((results / filename).read_text())["cells"]
    return {(cell["arrival_seed"], cell["mode"]): cell for cell in cells}


def draw_panel(ax, modes, values_by_mode, title, *, show_labels, include_zero=False):
    for y, mode in enumerate(modes):
        _, color = MODES[mode]
        values = values_by_mode[mode]
        ax.axhline(y, color="#E5E9ED", linewidth=0.6)
        # spread the seeds over the same band whether there are three or five.
        shifts = DOT_OFFSETS if len(values) == len(DOT_OFFSETS) else [
            -0.16 + 0.32 * index / max(1, len(values) - 1) for index in range(len(values))]
        ax.scatter(values, [y + shift for shift in shifts], s=22,
                   facecolors="white", edgecolors=color, linewidths=1.05, zorder=3)
        ax.scatter(mean(values), y, s=49, color=color, marker="D",
                   edgecolors="white", linewidths=0.65, zorder=4)
    ax.set_title(title, loc="left", pad=5)
    ax.set_ylim(len(modes) - 0.45, -0.55)
    if include_zero:
        left, right = ax.get_xlim()
        ax.set_xlim(min(left, 0), max(right, 0))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_yticks(range(len(modes)), [MODES[mode][0] for mode in modes])
    ax.tick_params(axis="y", length=0, labelleft=show_labels, pad=6)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#9AA5AE")
    ax.grid(axis="x", color="#EBEEF1", linewidth=0.55)
    ax.set_axisbelow(True)


def save_svg(fig, plots, filename):
    fig.savefig(plots / filename, format="svg", metadata={"Date": None})
    plt.close(fig)


def pressure_figure(results, plots):
    cells = read_cells(results, "a100-pressure-sweep.json")
    modes = ("cpu-offload", "continuum-preview", "continuum-no-pin")
    fig, axes = plt.subplots(1, 2, figsize=(6.95, 1.88), layout="constrained")
    panels = (
        ("mean_session_seconds", "Mean session completion"),
        ("p95_session_seconds", "Session completion P95"),
    )
    for index, (ax, (field, title)) in enumerate(zip(axes, panels)):
        differences = {
            mode: [cells[seed, mode][field] - cells[seed, "vllm"][field] for seed in SEEDS]
            for mode in modes
        }
        draw_panel(ax, modes, differences, title, show_labels=index == 0, include_zero=True)
        ax.axvline(0, color="#697986", linestyle=(0, (3, 2)), linewidth=1.05, zorder=2)
    fig.supxlabel("Change from stock vLLM within each seed (s)", fontsize=8.5)
    save_svg(fig, plots, "pressure-deltas.svg")


def long_sessions_figure(results, plots):
    # 11-turn swe-bench at 0.5 sessions/s with 3,456 kv blocks: stock, pins on
    # and pins off in one batch (seeds 6803-6805), as absolute session times.
    cells = read_cells(results, "a100-long-high-nopin.json")
    seeds = range(6803, 6806)
    modes = ("vllm", "continuum-preview", "continuum-no-pin")
    fig, axes = plt.subplots(1, 2, figsize=(6.95, 1.88), layout="constrained")
    panels = (
        ("mean_session_seconds", "Mean session completion"),
        ("p95_session_seconds", "Session completion P95"),
    )
    for index, (ax, (field, title)) in enumerate(zip(axes, panels)):
        values = {mode: [cells[seed, mode][field] for seed in seeds] for mode in modes}
        draw_panel(ax, modes, values, title, show_labels=index == 0)
    fig.supxlabel("Session time within each seed (s)", fontsize=8.5)
    save_svg(fig, plots, "long-sessions.svg")


def rate_curve_figure(results, plots):
    # 0.5 sessions/s comes from the same-batch spread comparison (five seeds);
    # 1, 2, 4 and 7 sessions/s from the arrival-rate curve (seeds 6803-6805).
    points = (
        (0.5, "a100-adaptive-spread.json"),
        (1, "a100-curve-rate-1.json"),
        (2, "a100-curve-rate-2.json"),
        (4, "a100-curve-rate-4.json"),
        (7, "a100-curve-pressure.json"),
    )
    modes = ("vllm", "continuum-no-pin", "continuum-preview", "continuum-adaptive")
    markers = {"vllm": "o", "continuum-no-pin": "v", "continuum-preview": "s", "continuum-adaptive": "D"}
    series = {mode: [] for mode in modes}
    for rate, filename in points:
        cells = json.loads((results / filename).read_text())["cells"]
        for mode in modes:
            series[mode].append(mean(cell["mean_session_seconds"] for cell in cells if cell["mode"] == mode))
    rates = [rate for rate, _ in points]
    fig, ax = plt.subplots(figsize=(3.35, 2.2), layout="constrained")
    for mode in modes:
        label, color = MODES[mode]
        ax.plot(rates, series[mode], color=color, marker=markers[mode], markersize=4.2,
                linewidth=1.3, label=label, markeredgecolor="white", markeredgewidth=0.5)
    ax.set_xscale("log")
    ax.set_xticks(rates, ["0.5", "1", "2", "4", "7"])
    ax.minorticks_off()
    ax.set(xlabel="Arrival rate (sessions/s)", ylabel="Mean session (s)")
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color("#9AA5AE")
    ax.grid(color="#EBEEF1", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.4, loc="lower right", handlelength=1.6)
    save_svg(fig, plots, "rate-curve.svg")




def main():
    parser = argparse.ArgumentParser(description="Render the three plots in the report from replay summaries.")
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    results = output / "summaries"
    report_plots = [
        (pressure_figure, ["a100-pressure-sweep"]),
        (long_sessions_figure, ["a100-long-high-nopin"]),
        (rate_curve_figure, ["a100-adaptive-spread", "a100-curve-pressure",
                            "a100-curve-rate-1", "a100-curve-rate-2", "a100-curve-rate-4"]),
    ]
    for render, batches in report_plots:
        if all((results / f"{batch}.json").is_file() for batch in batches):
            plots = output / "figures"
            plots.mkdir(exist_ok=True)
            render(results, plots)


if __name__ == "__main__":
    main()
