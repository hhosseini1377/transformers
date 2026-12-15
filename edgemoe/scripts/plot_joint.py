"""Training curves of gates trained with different cache policies: loss, KL, decode miss rate and (for joint training)
the eviction scorer's accuracy.

    python edgemoe/scripts/plot_joint.py                      # LRU-trained, sequential and simultaneous gates (cap 32)
    python edgemoe/scripts/plot_joint.py --runs "LRU:outputs/runs/<run>" "joint:outputs/runs/<run>" --out plot.png

Solid lines: training metrics (moving average over `--smooth` logged rows; logged every 10 steps); dots: closed-loop
validation (every 500 steps). Each run is measured under its own cache policy (LRU, its frozen scorer, or the scorer
trained alongside). The shaded band is the joint run's LRU warm-up.
"""

import argparse
import json
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


REPO = Path(__file__).resolve().parents[2]
# reference palette (dataviz skill), light mode, first three slots: validated together, all pairs
SERIES = ["#257de0", "#f47230", "#00b894"]
SURFACE, INK, INK2, GRID, BAND = "#ffffff", "#0b0b0b", "#52514e", "#e4e3df", "#f1f0ec"
DEFAULT_RUNS = [
    ("LRU-trained gate", "outputs/runs/factored_lru/20261104-181451_train_lam0.5_cap32"),
    ("sequential (gate under scorer 0)", "outputs/runs/factored_learned_evict/20261125-145139_train_lam0.5_cap32_learnedevict"),
    ("simultaneous (joint)", "outputs/runs/factored_learned_evict/20261125-145341_joint_lam0.5_cap32"),
]


def smooth(values, n):
    out, acc = [], []
    for v in values:
        acc.append(v)
        acc = acc[-n:]
        out.append(sum(acc) / len(acc))
    return out


def label_ends(ax, ends, gap_pt: float = 11.0):
    """Direct labels at the right of each line's end, pushed apart vertically so they never overlap."""
    if not ends:
        return
    ax.figure.canvas.draw()
    to_px = ax.transData.transform
    pts_per_px = 72.0 / ax.figure.dpi
    items = sorted(((to_px((x, y))[1] * pts_per_px, x, y, text) for x, y, text in ends))
    placed = []
    for want, x, y, text in items:
        pos = max(want, placed[-1][0] + gap_pt) if placed else want
        placed.append((pos, x, y, text, want))
    for pos, x, y, text, want in placed:
        ax.annotate(text, (x, y), xytext=(8, pos - want), textcoords="offset points", va="center", fontsize=9,
                    color=INK2, annotation_clip=False)


def load(path: Path):
    rows = [json.loads(line) for line in open(path / "metrics.jsonl")]
    train = [r for r in rows if "seconds" in r and "kl" in r]
    val = [r for r in rows if "val_kl" in r]
    return train, val


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", help="LABEL:run_dir entries (at most 3: one color each)")
    parser.add_argument("--smooth", type=int, default=10)
    parser.add_argument("--out", default=str(REPO / "outputs" / "runs" / "reports" / "eviction_joint_training.png"))
    args = parser.parse_args(argv)
    runs = [tuple(r.split(":", 1)) for r in args.runs] if args.runs else DEFAULT_RUNS
    if len(runs) > len(SERIES):
        raise SystemExit(f"At most {len(SERIES)} runs (validated colors)")
    data = [(label, *load(REPO / path if not Path(path).is_absolute() else Path(path))) for label, path in runs]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.titlecolor": INK})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor=SURFACE)
    panels = [
        (axes[0, 0], "Training loss  (KL + λ × expected miss)", "loss", "val_loss", None),
        (axes[0, 1], "KL to the original model (per answer token)", "kl", "val_kl", None),
        (axes[1, 0], "Decode miss rate (simulated cache, own policy)", "counted_miss", "val_counted_miss", None),
        (axes[1, 1], "Eviction scorer: Belady-optimal choices (joint run)", "scorer_accuracy", None, "joint"),
    ]
    joint_warmup = None
    for label, train, _ in data:
        active = [r["step"] for r in train if r.get("scorer_active") == 1.0]
        if active:
            joint_warmup = (0, min(active))
    for ax, title, key, val_key, only in panels:
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("gate training step")
        if joint_warmup:
            ax.axvspan(*joint_warmup, color=BAND, zorder=0)
        ends = []  # (x, y, label) of each line's end, labelled after the loop without collisions
        for (label, train, val), color in zip(data, SERIES):
            rows = [r for r in train if key in r]
            if not rows or (only == "joint" and "scorer_accuracy" not in rows[-1]):
                continue
            steps = [r["step"] for r in rows]
            ys = smooth([r[key] for r in rows], args.smooth)
            ax.plot(steps, ys, color=color, linewidth=2, label=label, zorder=3)
            ends.append((steps[-1], ys[-1], label.split(" (")[0]))
            if val_key:
                vs = [r for r in val if val_key in r]
                ax.scatter([r["step"] for r in vs], [r[val_key] for r in vs], s=40, color=color,
                           edgecolor=SURFACE, linewidth=2, zorder=4)
        ax.set_xlim(0, 3550)
        label_ends(ax, ends)
    axes[1, 1].set_ylim(0, 1)
    if joint_warmup:
        axes[1, 1].annotate("LRU warm-up", (joint_warmup[1] / 2, 0.92), ha="center", fontsize=9, color=INK2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="o", linestyle="", color=INK2, markeredgecolor=SURFACE, markersize=7))
    labels.append("closed-loop validation (64 val sequences)")
    fig.suptitle("Factored gate, cap 32, λ 0.5: trained under LRU vs with a learned eviction policy",
                 x=0.01, ha="left", y=0.995, fontsize=12.5, color=INK)
    fig.legend(handles, labels, loc="upper left", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.005, 0.965))
    fig.tight_layout(rect=(0, 0, 0.97, 0.93))
    fig.savefig(args.out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
