from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "results"
FIGS = ROOT / "results" / "figs"
DPI = 360
RNG = np.random.default_rng(20260707)

COL = {
    "blue": "#3568a8",
    "light_blue": "#a9c8e8",
    "orange": "#d98c28",
    "green": "#3f8f5f",
    "red": "#b5413c",
    "purple": "#7667a8",
    "gray": "#6b7280",
    "light_gray": "#d9dee7",
    "dark": "#1f2937",
    "sand": "#f0c36d",
}

CYCLE_COLORS = ["#466a9f", "#5b84b8", "#73a0ca", "#93bad8", "#e0b566", "#d49445", "#c26e37", "#a9463d"]


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.4,
        "legend.fontsize": 7.2,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#4b5563",
        "axes.linewidth": 0.8,
        "grid.color": "#d6dbe5",
        "grid.linewidth": 0.55,
        "grid.alpha": 0.85,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIGS / f"{name}.png", dpi=DPI, bbox_inches="tight", facecolor="white", pad_inches=0.05)
    plt.close(fig)

def panel_label(ax: plt.Axes, text: str) -> None:
    ax.text(0.0, 1.04, text, transform=ax.transAxes, ha="left", va="bottom", fontweight="bold", color=COL["dark"])


def pct_axis(ax: plt.Axes) -> None:
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100 * y:.0f}%"))


def read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def parse_channels(text: Any) -> list[int]:
    if not isinstance(text, str) or not text.strip():
        return []
    vals = []
    for part in text.split():
        try:
            vals.append(int(float(part)))
        except Exception:
            pass
    return vals


def is_pow2(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def pareto_frontier(df: pd.DataFrame, params_col: str, acc_col: str) -> pd.DataFrame:
    work = df[[params_col, acc_col, "cycle", "bid"]].dropna().sort_values(params_col).copy()
    rows = []
    best = -np.inf
    for row in work.itertuples(index=False):
        acc = float(getattr(row, acc_col))
        if acc > best:
            rows.append(row._asdict())
            best = acc
    return pd.DataFrame(rows)


def cycle_order(df: pd.DataFrame) -> list[str]:
    return sorted(df["cycle"].dropna().unique(), key=lambda c: int(str(c).replace("A", "")))


def plot_fig1_accounting() -> None:
    acc = pd.read_csv(PROCESSED / "rrpr_cycle_accounting.csv")
    cycles = acc["cycle"].tolist()
    x = np.arange(len(cycles))
    stacks = [
        ("strict_cifar100", "CIFAR-100 eval", "#3f8f5f"),
        ("other_dataset", "Other dataset", "#f0c36d"),
        ("code_error", "Code/error", "#b5413c"),
        ("no_output", "No output", "#9aa3b2"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.05), constrained_layout=True)
    bottom = np.zeros(len(acc))
    for col, label, color in stacks:
        vals = acc[col].to_numpy(dtype=float)
        ax.bar(x, vals, bottom=bottom, color=color, edgecolor="white", linewidth=0.7, label=label)
        bottom += vals
    for i, row in enumerate(acc.itertuples(index=False)):
        rate = 100 * row.strict_cifar100 / row.attempts
        ax.text(i, row.attempts + 4, f"{rate:.1f}%", ha="center", va="bottom", fontsize=7.2, color=COL["dark"])
    ax.set_xticks(x, cycles)
    ax.set_ylabel("Generated candidates")
    ax.set_ylim(0, max(acc["attempts"]) * 1.13)
    ax.set_title("Candidate accounting by complete cycle")
    ax.grid(axis="y")
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    save(fig, "fig1_accounting")

def plot_fig2_accuracy_frontier() -> None:
    strict = pd.read_csv(PROCESSED / "rrpr_strict_cifar100.csv")
    cyc = pd.read_csv(PROCESSED / "rrpr_cycle_accuracy.csv")
    cycles = cycle_order(strict)
    x = np.arange(len(cycles))

    ci95 = 1.96 * cyc["sem"].to_numpy(dtype=float)
    mean = cyc["mean"].to_numpy(dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(7.35, 3.15), gridspec_kw={"width_ratios": [1.18, 0.92]}, constrained_layout=True)

    axes[0].fill_between(x, cyc["q25"], cyc["q75"], color=COL["light_blue"], alpha=0.38, linewidth=0, label="IQR (Q25-Q75)")
    axes[0].fill_between(x, mean - ci95, mean + ci95, color=COL["blue"], alpha=0.16, linewidth=0, label="Mean 95% CI")
    axes[0].plot(x, mean, color=COL["blue"], marker="o", linewidth=1.7, markersize=4.0, label="Mean, all valid")
    axes[0].plot(x, cyc["median"], color="#536273", linestyle="--", linewidth=1.0, label="Median")
    axes[0].plot(x, cyc["top5_mean"], color=COL["orange"], marker="s", linewidth=1.65, markersize=3.8, label="Top-5 mean")
    axes[0].set_xticks(x, cycles)
    axes[0].set_ylabel("One-epoch CIFAR-100 accuracy")
    axes[0].set_ylim(0.16, 0.325)
    axes[0].set_title("A. Central trend and upper tail")
    axes[0].grid(axis="y")
    axes[0].legend(frameon=True, facecolor="white", edgecolor="#d1d5db", loc="lower left", fontsize=6.9)

    axes[1].text(0.5, 0.5, "HIGH-WATER\nMARK", transform=axes[1].transAxes, ha="center", va="center", fontsize=24, color="#cbd5e1", alpha=0.35, fontweight="bold", rotation=0)
    axes[1].plot(x, cyc["max"], color="#b7bdc7", marker="o", linewidth=1.1, markersize=3.8, label="Best in cycle")
    axes[1].step(x, cyc["cummax"], where="mid", color=COL["red"], linewidth=2.0, label="Cumulative best")
    axes[1].scatter(x, cyc["cummax"], color=COL["red"], s=22, zorder=3)
    axes[1].axhline(0.311, color="#6b7280", linestyle="--", linewidth=1.0, alpha=0.85, label="Prior best 0.311")
    axes[1].set_xticks(x, cycles)
    axes[1].set_ylim(0.285, 0.38)
    axes[1].set_title("B. Cumulative best frontier")
    axes[1].grid(axis="y")
    axes[1].legend(frameon=True, facecolor="white", edgecolor="#d1d5db", loc="upper left", fontsize=6.9)

    save(fig, "fig2_accuracy_frontier")


def plot_fig4b_depth_confound() -> None:
    strict = pd.read_csv(PROCESSED / "rrpr_strict_cifar100.csv")
    strict["depth"] = strict["channels"].apply(lambda c: len(parse_channels(c)))
    depths = [d for d, cnt in strict["depth"].value_counts().items() if cnt >= 10]
    depths = sorted(depths)
    n_panels = len(depths)
    ncols = 3
    nrows = -(-n_panels // ncols)  # ceil division

    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("acc", [(0.0, "#b5413c"), (0.5, "#e39863"), (1.0, "#3f8f5f")])

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.2 * nrows), constrained_layout=True, sharey=True)
    axes = axes.flatten()
    for ax in axes[n_panels:]:
        ax.set_visible(False)

    for ax, d in zip(axes, depths):
        depth_models = strict[strict["depth"] == d]
        top = depth_models.sort_values("acc", ascending=False).head(10)
        bot = depth_models.sort_values("acc", ascending=True).head(10)
        sub = pd.concat([bot, top]).sort_values("acc").reset_index(drop=True)
        n = len(sub)
        for rank, row in sub.iterrows():
            ch = parse_channels(row["channels"])
            if not ch:
                continue
            t = rank / (n - 1) if n > 1 else 0.5
            lw = 0.12 + t * 1.38
            alpha = 0.12 + t * 0.78
            ax.plot(np.arange(1, len(ch) + 1), ch, linewidth=lw, alpha=alpha, color=cmap(t))
        ax.set_yscale("log", base=2)
        ax.set_yticks([32, 64, 128, 256, 512, 1024, 2048, 4096])
        ax.set_ylim(bottom=16)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{int(y)}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Conv position")
        ax.set_title(f"Depth {d} (n={n})")
        ax.grid(True, which="major")
        ax.grid(True, which="minor", alpha=0.2, linewidth=0.35)

    axes[0].set_ylabel("Output channels (log2 scale)")
    fig.suptitle("Channel profiles by network depth (best = thick green)", fontsize=11, fontweight="bold", y=1.03)
    save(fig, "fig4b_depth_confound")
