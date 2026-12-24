"""Draw the report figures and print the numbers behind them, from the committed raw results only.

    pip install matplotlib
    python report/make_figures.py          # writes report/figures/*.png (300 dpi) and *.pdf (vector)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.metrics import summarize, trial_metrics  # noqa: E402

OUT = ROOT / "report" / "figures"
VARIANTS = ("baseline", "optimized", "ablation")
COLOR = {"optimized": "#257de0", "ablation": "#f47230", "baseline": "#00b894"}
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": ["Segoe UI"] if "Segoe UI" in font_manager.get_font_names() else ["DejaVu Sans"], "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
    "axes.titlesize": 10, "axes.titlelocation": "left", "axes.titleweight": "semibold", "axes.edgecolor": AXIS,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "xtick.color": MUTED,
    "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0, "grid.color": GRID, "grid.linewidth": 0.7,
    "legend.frameon": False, "legend.labelcolor": MUTED, "pdf.fonttype": 42,
})


def load() -> tuple[dict, dict, dict]:
    read = lambda p: json.loads((ROOT / p).read_text(encoding="utf-8"))  # noqa: E731
    return read("results/practice.json")["workloads"], read("public-inputs.json"), \
        read("results/oracle-public.json")["token_ids"]


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def headline(runs: dict, inputs: dict) -> None:
    """Medians as bars, the three runs as dots, and half the baseline (full marks) as the reference line."""
    steady = {r["request_id"] for r in inputs["pressure"] if r.get("steady")}
    panels = [("burst", "p95_ttft_ms", "Burst: p95 time to first token (ms)", set()),
              ("pressure", "p95_worst_gap_ms", "Pressure: p95 worst gap (ms)", steady)]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 1.95), layout="constrained")
    for ax, (workload, metric, title, ids) in zip(axes, panels):
        values = {v: [trial_metrics(t, ids)[metric] for t in runs[workload][v]["trials"]] for v in VARIANTS}
        top = max(max(x) for x in values.values())
        for y, v in enumerate(VARIANTS):
            mid = median(values[v])
            ax.barh(y, mid, height=0.5, color=COLOR[v])
            ax.plot(values[v], [y] * 3, "o", ms=4.5, color=INK, mec="white", mew=0.9, clip_on=False, zorder=4)
            ax.text(max(values[v]) + top * 0.035, y, f"{mid:,.0f}", va="center", weight="semibold")
        half = median(values["baseline"]) / 2
        ax.plot([half, half], [-0.45, 2.5], color=MUTED, lw=1.2, ls=(0, (5, 3)), zorder=3)
        ax.text(half, -0.5, f"half the baseline: {half:,.0f}", color=MUTED, fontsize=8, ha="center", va="bottom")
        ax.set(title=title, yticks=range(3), yticklabels=[v.capitalize() for v in VARIANTS], xlim=(0, top * 1.2))
        ax.set_ylim(2.5, -0.95)
        ax.tick_params(axis="y", labelcolor=INK)
        ax.grid(axis="x", zorder=0)
        ax.spines["left"].set_bounds(-0.45, 2.5)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
        ax.spines["bottom"].set_visible(False)
    save(fig, "fig1-headline")


def gaps_over_time(runs: dict) -> None:
    """One steady stream: each run faint, the per-token median solid. Spikes move between runs; the schedule does not."""
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.35), sharey=True, layout="constrained")
    for ax, v in zip(axes, VARIANTS):
        series = []
        for t in runs["pressure"][v]["trials"]:
            c = t["commit_ms"]["s0"]
            series.append([b - a for a, b in zip(c, c[1:])])
        tokens = range(2, len(series[0]) + 2)
        for s in series:
            ax.plot(tokens, s, color=COLOR[v], lw=0.9, alpha=0.45)
            worst = max(range(len(s)), key=s.__getitem__)
            ax.plot(worst + 2, s[worst], "o", ms=5, color=COLOR[v], mec="white", mew=1, zorder=4)
        ax.plot(tokens, [median(x) for x in zip(*series)], color=COLOR[v], lw=2, solid_capstyle="round")
        ax.set(title=v.capitalize(), xlim=(1, 49), ylim=(0, 700), xticks=[2, 16, 32, 48], xlabel="output token")
        ax.grid(axis="y")
        ax.spines["left"].set_visible(False)
    axes[0].set_ylabel("gap before this token (ms)")
    handles = [plt.Line2D([], [], color=MUTED, lw=2, label="median of 3 runs"),
               plt.Line2D([], [], color=MUTED, lw=0.9, alpha=0.6, label="single run"),
               plt.Line2D([], [], color=MUTED, marker="o", ls="", ms=5, label="worst gap of each run")]
    fig.legend(handles=handles, loc="outside upper left", ncols=3, fontsize=8)
    save(fig, "fig2-pressure-gaps")


def burst_ttft(runs: dict, inputs: dict) -> None:
    """First-token wait per request, in arrival order: the early ones lose, the queued ones win."""
    ids = [r["request_id"] for r in inputs["burst"]]
    fig, ax = plt.subplots(figsize=(6.5, 2.6), layout="constrained")
    for v in VARIANTS:
        mid = [median(t["commit_ms"][i][0] - t["scheduled_arrival_ms"][i] for t in runs["burst"][v]["trials"]) / 1000
               for i in ids]
        ax.plot(range(12), mid, "o-", color=COLOR[v], lw=2, ms=6, mec="white", mew=1.2, label=v.capitalize())
    ax.axvline(7.5, color=MUTED, lw=1.2, ls=(0, (5, 3)), zorder=1)
    ax.text(7.4, 10.9, "8 active requests: later ones wait for a slot", color=MUTED, fontsize=8, ha="right", va="center")
    ax.set(xticks=range(12), xticklabels=ids, ylim=(0, 11.6), ylabel="time to first token (s)",
           xlabel="request, in arrival order")
    ax.grid(axis="y")
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8, bbox_to_anchor=(0, 0.93))
    save(fig, "fig3-burst-ttft")


def probe_rows() -> dict[tuple[int, int], tuple[float, float]]:
    """(decodes, chunks) -> (total ms, GPU busy ms) of one lockstep pass, from the committed T4 log."""
    text = (ROOT / "results" / "t4-2026-12-19.log").read_text(encoding="utf-8")
    found = re.findall(r"lockstep (\d+) decode \+ (\d+) chunk\s+launch\s+[\d.]+\s+total\s+([\d.]+)\s+max\s+[\d.]+"
                       r"\s+gpu_busy ([\d.]+)", text)
    return {(int(d), int(c)): (float(total), float(busy)) for d, c, total, busy in found}


def pass_cost() -> None:
    rows = {d: t for (d, c), t in probe_rows().items() if c == 0}
    fig, ax = plt.subplots(figsize=(6.5, 2.2), layout="constrained")
    for x, (d, (total, busy)) in enumerate(sorted(rows.items())):
        for offset, value, color in ((-0.13, total, "#6a4ce2"), (0.13, busy, "#f2a600")):
            ax.bar(x + offset, value, width=0.235, color=color)
            ax.text(x + offset, value + 4, f"{value:.0f}", ha="center", weight="semibold")
    ax.set(xticks=range(len(rows)), xticklabels=[f"{d} request{'s' * (d > 1)}" for d in sorted(rows)], ylim=(0, 215),
           ylabel="ms per pass")
    ax.tick_params(axis="x", labelcolor=INK)
    ax.grid(axis="y")
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#6a4ce2", label="whole pass"),
                       plt.Rectangle((0, 0), 1, 1, color="#f2a600", label="GPU busy")], loc="upper left", fontsize=8)
    save(fig, "fig4-pass-cost")


def print_numbers(runs: dict, inputs: dict, oracle: dict) -> None:
    for workload, rows in summarize({"workloads": runs}, inputs, oracle).items():
        for v, row in rows.items():
            x = runs[workload][v]
            s = x["diagnostics"][0]["engine_stats"]
            assert all(d["engine_stats"] == s for d in x["diagnostics"]), "schedule differs between runs"
            forwards = s.get("forwards") or s["prefill_forwards"] + s["decode_forwards"]
            wall = median(d["wall_ms"] for d in x["diagnostics"])
            print(f"{workload:<9}{v:<10}" + "  ".join(f"{k} {row[k]:,.2f}" for k in row if k != "trials"))
            print(f"{'':19}steps {s['steps']}  forwards {forwards}  ms/step {wall / s['steps']:.0f}  "
                  f"ms/forward {wall / forwards:.1f}  prefill {s['prefill_tokens']}  reused {s.get('reused_tokens', 0)}")


if __name__ == "__main__":
    runs, inputs, oracle = load()
    headline(runs, inputs)
    gaps_over_time(runs)
    burst_ttft(runs, inputs)
    pass_cost()
    print_numbers(runs, inputs, oracle)
