"""Compare training runs: real miss rate and KL over training, and the validation trade-off.

    python edgemoe/scripts/plot_runs.py outputs/runs/<run A> outputs/runs/<run B> [--out plots/compare.png]
    python edgemoe/scripts/plot_runs.py <runs...> --sweep outputs/runs/<bias sweep>/sweep.jsonl --out compare.png

Each run is one color (fixed order); solid lines are training (10-row moving average), dots are validation.
A sweep from `sweep_bias.py` has no training, so it appears only in the trade-off panel, one dot per lambda.
"""

import argparse
import json
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# reference palette, light mode: categorical slots in fixed order, recessive ink and grid
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def load(run: Path):
    cfg = json.loads((run / "config.json").read_text())["config"]
    rows = [json.loads(line) for line in open(run / "metrics.jsonl")]
    gate = cfg.get("gate_type", "linear")
    if gate == "factored":
        gate += f" ({cfg.get('gate_bonus')})"
    label = f"{gate}, {cfg.get('miss_loss', 'all')} miss, λ={cfg['lam']}"
    return label, rows


def load_sweep(path: Path) -> list[tuple[str, list[dict]]]:
    """A bias sweep as one `(label, rows sorted by lambda)` per statistic."""
    rows = [json.loads(line) for line in open(path)]
    stats = sorted({r["stat"] for r in rows})
    return [(f"fixed bias ({s})", sorted((r for r in rows if r["stat"] == s), key=lambda r: r["lam"])) for s in stats]


def smooth(xs, window=10):
    return [sum(xs[max(0, i - window + 1) : i + 1]) / len(xs[max(0, i - window + 1) : i + 1]) for i in range(len(xs))]


def style():
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.titlecolor": INK, "axes.titleweight": "semibold", "axes.titlesize": 11, "axes.titlelocation": "left",
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False, "legend.labelcolor": INK2,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--sweep", type=Path, action="append", default=[], help="sweep.jsonl from sweep_bias.py")
    parser.add_argument("--out", type=Path, help="default: <last run>/plots/compare.png")
    parser.add_argument("--max-kl", type=float, help="right limit of the trade-off panel")
    args = parser.parse_args()
    if not args.runs and not args.out:
        parser.error("--out is required without runs")
    sweeps = [(name, rows) for path in args.sweep for name, rows in load_sweep(path)]
    if len(args.runs) + len(sweeps) > len(SERIES):
        parser.error(f"at most {len(SERIES)} series per figure")
    style()
    percent = matplotlib.ticker.PercentFormatter(1.0, decimals=0)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ax_miss, ax_kl, ax_trade = axes
    for color, run in zip(SERIES, args.runs):
        label, rows = load(run)
        steps = [r["step"] for r in rows]
        val = [r for r in rows if "val_loss" in r]
        for ax, key in ((ax_miss, "counted_miss"), (ax_kl, "kl")):
            ax.plot(steps, smooth([r[key] for r in rows]), color=color, linewidth=2, label=label)
            ax.plot([r["step"] for r in val], [r[f"val_{key}"] for r in val], linestyle="none", marker="o",
                    markersize=8, color=color, markeredgecolor=SURFACE, markeredgewidth=2)
        ax_trade.plot([r["val_kl"] for r in val], [r["val_counted_miss"] for r in val], color=color, linewidth=2,
                      marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=2, label=label)

    for color, (name, rows) in zip(SERIES[len(args.runs) :], sweeps):
        ax_trade.plot([r["val_kl"] for r in rows], [r["val_counted_miss"] for r in rows], color=color, linewidth=2,
                      marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=2, label=name)

    ax_miss.set_title("Real miss rate (training line, validation dots)")
    ax_miss.yaxis.set_major_formatter(percent)
    ax_kl.set_title("KL to the original model (nats / token)")
    ax_trade.set_title("Validation trade-off (lower-left is better)")
    ax_trade.set_xlabel("KL to the original model")
    ax_trade.set_ylabel("real miss rate")
    ax_trade.yaxis.set_major_formatter(percent)
    for ax in (ax_miss, ax_kl):
        ax.set_xlabel("optimizer step")
    for ax in axes:
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
    if args.max_kl is not None:
        ax_trade.set_xlim(right=args.max_kl)
    # one shared legend below the panels, so it never covers the curves
    handles, labels = ax_trade.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 3))
    rows = (len(labels) + 2) // 3
    fig.tight_layout(rect=(0, 0.05 + 0.04 * rows, 1, 1))

    out = args.out or args.runs[-1] / "plots" / "compare.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
