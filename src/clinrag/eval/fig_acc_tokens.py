"""Single-column figure: answer accuracy vs mean evidence tokens per router, template and paraphrase sets.

Usage:
    python -m clinrag.eval.fig_acc_tokens
    python -m clinrag.eval.fig_acc_tokens --runs outputs/runs/v2 outputs/runs/baselines-v2 \\
        --out docs/figures/fig_acc_tokens.pdf

Each point is the "all" row of <run>/<split>/parts/<router>/results.csv, for the splits
template-test and paraphrase-test. For each split and router the first run directory in --runs
that holds the router is used, so the v2 routers come from outputs/runs/v2 and the LLM-router and
vector-only points appear once outputs/runs/baselines-v2 exists. A router with no results in any
run directory is left out of that panel and listed on stdout, as is the source of every point.

The figure is 3.3 in wide with 8 pt text. Routers whose points coincide share one label.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from clinrag.eval.sol_v2 import overall_points

RUNS: tuple[Path, ...] = (Path("outputs/runs/v2"), Path("outputs/runs/baselines-v2"))
OUT = Path("docs/figures/fig_acc_tokens.pdf")
PANELS: tuple[tuple[str, str], ...] = (("template-test", "Template test set"), ("paraphrase-test", "Paraphrase test set"))
# router: (label, color, marker). Order, color and marker stay with the router whichever are drawn.
STYLE: dict[str, tuple[str, str, str]] = {
    "p2_tfidf": ("P2", "#257de0", "o"),
    "p1": ("P1", "#f47230", "s"),
    "oracle": ("Oracle", "#00b894", "^"),
    "query_all": ("Query-all", "#f2a600", "D"),
    "always_filter_first": ("Filter-first", "#ee7fac", "v"),
    "always_search_first": ("Search-first", "#008a17", "P"),
    "llm_router": ("LLM router", "#6a4ce2", "X"),
    "vector_only": ("Vector-only", "#ec4647", "*"),
}
WIDTH_IN = 3.3
FONT_PT = 8
INK = "#191919"
MUTED = "#666666"


def collect(runs: Sequence[Path], routers: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    """Points per split: each router from the first run directory that has its results.csv."""
    panels: dict[str, list[dict[str, Any]]] = {}
    for split, _ in PANELS:
        points = []
        for router in routers:
            for run in runs:
                part_dir = Path(run) / split / "parts"
                if (part_dir / router / "results.csv").exists():
                    (point,) = overall_points(part_dir, [router])
                    points.append({**point, "run": Path(run).as_posix()})
                    break
        panels[split] = points
    return panels


def coincident(points: Sequence[dict[str, Any]], x_tol: float, y_tol: float) -> list[list[dict[str, Any]]]:
    """Groups of two or more routers whose points fall within the tolerances of the group's first point."""
    groups: list[list[dict[str, Any]]] = []
    for p in points:
        for g in groups:
            if abs(g[0]["mean_tokens"] - p["mean_tokens"]) <= x_tol and abs(
                    g[0]["answer_accuracy"] - p["answer_accuracy"]) <= y_tol:
                g.append(p)
                break
        else:
            groups.append([p])
    return [g for g in groups if len(g) > 1]


def figure(panels: dict[str, list[dict[str, Any]]], path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    drawn = [r for r in STYLE if any(p["router"] == r for pts in panels.values() for p in pts)]
    if not drawn:
        raise ValueError("no router results found in the run directories")
    x_max = max(p["mean_tokens"] for pts in panels.values() for p in pts) * 1.08
    y_max = min(1.0, max(p["answer_accuracy"] for pts in panels.values() for p in pts) + 0.18)

    rc = {"font.size": FONT_PT, "axes.titlesize": FONT_PT, "axes.labelsize": FONT_PT, "xtick.labelsize": FONT_PT,
          "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT, "pdf.fonttype": 42, "font.family": "sans-serif",
          "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
          "axes.edgecolor": MUTED, "axes.linewidth": 0.6}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(len(PANELS), 1, figsize=(WIDTH_IN, 4.3), sharex=True, sharey=True)
        for ax, (split, title) in zip(axes, PANELS):
            points = panels[split]
            for p in points:
                _, color, marker = STYLE[p["router"]]
                ax.scatter(p["mean_tokens"], p["answer_accuracy"], s=70 if marker == "*" else 34, color=color, marker=marker,
                           edgecolors="white", linewidths=0.6, zorder=3, clip_on=False)
            for group in coincident(points, x_tol=0.02 * x_max, y_tol=0.015):
                x = max(q["mean_tokens"] for q in group)
                y = sum(q["answer_accuracy"] for q in group) / len(group)
                names = [STYLE[q["router"]][0] for q in group]
                half = (len(names) + 1) // 2
                text = ", ".join(names) if len(names) < 4 else ", ".join(names[:half]) + ",\n" + ", ".join(names[half:])
                ax.annotate(text, (x, y), xytext=(7, 0), textcoords="offset points", ha="left", va="center",
                            fontsize=FONT_PT, color=INK)
            n = f", {points[0]['n']} questions" if points else ""
            ax.set_title(f"{title}{n}", loc="left", pad=3)
            ax.set_xlim(0, x_max)
            ax.set_ylim(0, y_max)
            ax.grid(color="#e4e4e4", linewidth=0.5, zorder=0)
            ax.set_axisbelow(True)
            ax.tick_params(length=2, width=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.set_ylabel("Answer accuracy")
        axes[-1].set_xlabel("Mean evidence tokens per question")
        handles = [Line2D([], [], linestyle="", marker=STYLE[r][2], color=STYLE[r][1], markeredgecolor="white",
                          markeredgewidth=0.6, markersize=8.5 if STYLE[r][2] == "*" else 6, label=STYLE[r][0]) for r in drawn]
        ncol = 3
        rows = -(-len(handles) // ncol)
        fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=False, handletextpad=0.2,
                   columnspacing=1.0, borderaxespad=0.2, labelcolor=INK)
        fig.tight_layout(pad=0.4, h_pad=0.8, rect=(0, 0.055 * rows, 1, 1))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", type=Path, default=list(RUNS),
                        help="run directories, in order of preference per router")
    parser.add_argument("--routers", nargs="+", choices=list(STYLE), default=list(STYLE))
    parser.add_argument("--out", type=Path, default=OUT, help="figure file; the suffix sets the format")
    args = parser.parse_args(argv)
    panels = collect(args.runs, args.routers)
    for split, points in panels.items():
        for p in points:
            print(f"{split} {p['router']}: accuracy {p['answer_accuracy']:.3f}, {p['mean_tokens']:.1f} tokens, "
                  f"n {p['n']} ({p['run']})")
        missing = [r for r in args.routers if r not in {p["router"] for p in points}]
        if missing:
            print(f"{split}: no results for {', '.join(missing)}")
    print(figure(panels, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
