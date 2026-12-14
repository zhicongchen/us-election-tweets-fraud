"""Manuscript figures from the v2 tables written by pipeline.py aggregate.

Run from the project root:
    python analysis/figures.py
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MultipleLocator, PercentFormatter

CODES_DIR = Path(__file__).resolve().parent
CYCLES = (2020, 2024)
LOW_COVERAGE_POSTS = 20000  # weekly original election posts below this are drawn hollow
# Volume (posts) in a cool slate blue; attention (retweets, likes) in one warm family, dark to light.
# Validated all-pairs on a light surface (CVD and normal-vision separation pass). The amber sits below
# 3:1 contrast, so every series also carries its own marker and line style (readable in grayscale print).
SERIES = {
    "posts": ("#2d65a3", "Posts"),
    "retweets": ("#ad3a20", "Retweets"),
    "likes": ("#d4842f", "Likes"),
}
MARKERS = {"posts": "o", "retweets": "s", "likes": "^"}
LINESTYLES = {"posts": "-", "retweets": "-", "likes": (0, (4, 2))}
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"
FAMILY_LABELS = {
    "voter_fraud": "Voter fraud",
    "other_explicit_fraud": "Election fraud (generic)",
    "stolen_election": "Stolen election",
    "stop_the_steal": "Stop the Steal",
    "illegal_ballots": "Illegal ballots",
    "ballot_stuffing": "Ballot stuffing / fake ballots",
    "rigged_election": "Rigged election",
}


def style_axis(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_SECONDARY)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_weekly(tables: Path, figures: Path) -> Path:
    weekly = pd.read_csv(tables / "weekly.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, cycle in zip(axes, CYCLES):
        data = weekly[weekly["cycle"] == cycle].sort_values("days_from_election_to_week_start")
        # Weeks with thin archive coverage keep their points but are drawn hollow.
        thin = data["election_posts"] < LOW_COVERAGE_POSTS
        x = data["days_from_election_to_week_start"] / 7
        for key, (color, label) in SERIES.items():
            y = data[f"fraud_share_{key}"]
            marker = MARKERS[key]
            ax.plot(x, y, color=color, linewidth=1.8, linestyle=LINESTYLES[key], marker=marker, markersize=0, label=label)
            ax.scatter(x[~thin], y[~thin], color=color, marker=marker, s=26, edgecolor="white", linewidth=0.8, zorder=3)
            ax.scatter(x[thin], y[thin], facecolor="white", edgecolor=color, marker=marker, s=30, linewidth=1.4, zorder=3)
        ax.axvline(0, color=INK_SECONDARY, linewidth=0.8, linestyle="--")
        ax.yaxis.set_major_locator(MultipleLocator(0.05))
        ax.set_title(f"{cycle}", color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Weeks relative to election day (week containing election day = 0)", color=INK_SECONDARY, fontsize=9)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        style_axis(ax)
    axes[0].set_ylabel("Explicit-fraud share of election posts / engagement", color=INK_SECONDARY, fontsize=9)
    handles = [plt.Line2D([], [], color=SERIES[k][0], linestyle=LINESTYLES[k], linewidth=1.8, marker=MARKERS[k],
                          markersize=6, markeredgecolor="white", label=SERIES[k][1]) for k in SERIES]
    axes[0].legend(handles=handles, frameon=False, fontsize=9, loc="upper left", handlelength=2.6)
    fig.tight_layout()
    fig.text(0.01, -0.02, f"Hollow markers: weeks with fewer than {LOW_COVERAGE_POSTS:,} original election posts in the archive.",
             color=INK_SECONDARY, fontsize=8)
    out = figures / "fig1_weekly_fraud_share.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def plot_families(tables: Path, figures: Path) -> Path:
    families = pd.read_csv(tables / "claim_families.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    order = (
        families.groupby("claim_family")["share_of_fraud_posts"].mean().sort_values().index.tolist()
    )
    for ax, cycle in zip(axes, CYCLES):
        data = families[families["cycle"] == cycle].set_index("claim_family").reindex(order)
        y = range(len(order))
        for key, column, offset in [("posts", "share_of_fraud_posts", -0.13), ("retweets", "share_of_fraud_retweets", 0.0),
                                    ("likes", "share_of_fraud_likes", 0.13)]:
            color, label = SERIES[key]
            ax.scatter(data[column], [v + offset for v in y], color=color, marker=MARKERS[key], s=44, label=label, zorder=3,
                       edgecolor="white", linewidth=0.8)
        ax.set_yticks(list(y))
        ax.set_yticklabels([FAMILY_LABELS.get(f, f) for f in order], fontsize=9, color=INK)
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.set_title(f"{cycle}", color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Share of all explicit-fraud posts / engagement", color=INK_SECONDARY, fontsize=9)
        style_axis(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
    axes[1].tick_params(labelleft=False)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    out = figures / "fig3_claim_families.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def plot_account_concentration(tables: Path, figures: Path) -> Path:
    summary = pd.read_csv(tables / "account_concentration.csv")
    labels = {"volume_elite": "Top 1% by number\nof fraud posts", "attention_elite": "Top 1% by fraud\nretweets or likes"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharex=True)
    for ax, cycle in zip(axes, CYCLES):
        data = summary[summary["cycle"] == cycle].set_index("elite_definition").loc[["volume_elite", "attention_elite"]]
        y = range(len(data))
        height = 0.36
        for key, column, offset in [("posts", "elite_share_of_fraud_posts", -height / 2), ("retweets", "elite_share_of_fraud_retweets", height / 2)]:
            color, label = SERIES[key]
            values = data[column].values
            bars = ax.barh([v + offset for v in y], values, height=height - 0.04, color=color, label=f"Share of fraud {label.lower()}",
                           edgecolor="white", linewidth=1)
            for bar, value in zip(bars, values):
                ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2, f"{value:.0%}", va="center", fontsize=8, color=INK)
        ax.set_yticks(list(y))
        ax.set_yticklabels([labels[i] for i in data.index], fontsize=9, color=INK)
        ax.set_xlim(0, 1.08)
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.set_title(f"{cycle}", color=INK, fontsize=11, loc="left")
        style_axis(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    axes[1].tick_params(labelleft=False)
    handles, labels_ = axes[0].get_legend_handles_labels()
    axes[0].legend(handles[::-1], labels_[::-1], frameon=False, fontsize=9, loc="lower right")  # same top-to-bottom order as the bars
    fig.tight_layout()
    out = figures / "fig2_account_concentration.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-dir", type=Path, default=CODES_DIR / "processed")
    parser.add_argument("--figures-dir", type=Path, default=CODES_DIR / "figures")
    args = parser.parse_args()
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    for path in (plot_weekly(args.tables_dir, args.figures_dir), plot_families(args.tables_dir, args.figures_dir),
                 plot_account_concentration(args.tables_dir, args.figures_dir)):
        print("wrote", path)


if __name__ == "__main__":
    main()
