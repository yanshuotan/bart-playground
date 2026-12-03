#!/usr/bin/env python3
"""Accepted tree moves per iteration of the Default and MTMH production chains.

Reads ``accept_counts/`` (written with ``run_fixed100.py --record-accept-counts``;
shape chain x iteration x move, moves grow, prune, change, swap). Swap here is
the tree move that exchanges a parent and a child rule, unrelated to the replica
exchanges of ``section7_swap_rates.py``.

The accepted share of an iteration is the number of trees whose proposal was
accepted divided by the number of trees. The acceptance rate of a move type is
its mean accepted count divided by the expected number of its proposals,
n_trees x p_move; proposals that have no valid candidate count as not accepted.
Entries average all iterations of the five runs and four chains.

Writes ``accept_counts_settings.csv`` (one row per setting: shares by method and
iteration window, rates by move, and the median pointwise R-hat of
``comparison_dataset_summary.csv`` when present), ``accept_counts_spearman.csv``
(rank correlations with R-hat over the standard-BART settings) and two figures
of the share against iteration. Supports the Section 7.2 text and
``notes/accept_counts.tex`` of the paper.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

HERE = Path(__file__).resolve().parent
DIAG = HERE.parent
sys.path[:0] = [str(HERE), str(DIAG)]
from core import load_with_shape  # noqa: E402
from section7_costs import DISPLAY  # noqa: E402
from section7_methods import DATASETS, METHOD_NAMES  # noqa: E402

sys.path.insert(0, str(DIAG.parent))
from bart_playground.samplers import ACCEPT_COUNT_MOVES, default_proposal_probs  # noqa: E402

ARMS = ("default", "mtmh")
N_TREES = 100
WINDOWS = {"1-1000": (0, 1000), "1001-5000": (1000, 5000), "5001-10000": (5000, 10000)}
COLORS = {"default": "#257de0", "mtmh": "#f47230"}
MOVE_PANELS = ("fixed100_QSARFishToxicity", "fixed100_Friedman", "fixed100_CPUAct",
               "fixed100_VideoTranscoding_subsample10000")


def parse_args(supplied: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store-root", type=Path, default=DIAG / "store")
    parser.add_argument("--table-dir", type=Path, default=HERE / "tables")
    parser.add_argument("--figure-dir", type=Path, default=HERE / "figures" / "accept_counts")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--runs", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--n-trees", type=int, default=N_TREES)
    parser.add_argument("--format", default="png", help="figure file format; pdf for the paper note")
    return parser.parse_args(supplied)


def load_counts(store_root: Path, dataset: str, runs: list[int], arm: str) -> np.ndarray:
    """Counts of one arm, shape (run, chain, iteration, move)."""
    folder = store_root / dataset / "accept_counts"
    stacked = []
    for run in runs:
        paths = sorted(folder.glob(f"*__run{run:03d}__{arm}__accept_counts.csv"))
        if len(paths) != 1:
            raise FileNotFoundError(f"{dataset} run {run} {arm}: {len(paths)} accept_counts files in {folder}")
        stacked.append(load_with_shape(paths[0]))
    return np.stack(stacked)


def setting_row(dataset: str, counts: dict[str, np.ndarray], probs: np.ndarray, n_trees: int) -> dict:
    row = dict(dataset=dataset, setting=DISPLAY.get(dataset, dataset), dart="SparseDir" in dataset)
    for arm, a in counts.items():
        share = a.sum(-1) / n_trees  # (run, chain, iteration)
        row[f"{arm}_share"] = float(share.mean())
        row[f"{arm}_share_run_sd"] = float(share.mean(axis=(1, 2)).std(ddof=1))
        for window, (lo, hi) in WINDOWS.items():
            row[f"{arm}_share_{window}"] = float(share[..., lo:hi].mean())
        for j, move in enumerate(ACCEPT_COUNT_MOVES):
            row[f"{arm}_{move}"] = float(a[..., j].mean() / (n_trees * probs[j]))
    row["share_ratio"] = row["mtmh_share"] / row["default_share"]
    return row


def spearman_table(frame: pd.DataFrame) -> pd.DataFrame:
    std = frame[~frame.dart]
    d, m, p = std["rhat_Default"], std["rhat_MTMH"], std["rhat_Default+PT"]
    pairs = {
        "Default share vs Default R-hat": (std.default_share, d),
        "MTMH share vs MTMH R-hat": (std.mtmh_share, m),
        "share ratio vs Default R-hat": (std.share_ratio, d),
        "share ratio vs R-hat reduction under MTMH": (std.share_ratio, d - m),
        "share ratio vs removed part of excess R-hat under MTMH": (std.share_ratio, (d - m) / (d - 1)),
        "share ratio vs R-hat reduction under Default+PT": (std.share_ratio, d - p),
    }
    rows = []
    for name, (x, y) in pairs.items():
        result = spearmanr(x, y)
        rows.append(dict(pair=name, n=len(x), spearman=float(result.statistic), p_value=float(result.pvalue)))
    return pd.DataFrame(rows)


def log_bins(n_iter: int) -> tuple[np.ndarray, np.ndarray]:
    edges = np.unique(np.round(np.logspace(0, np.log10(n_iter), 70)).astype(int)) - 1
    edges[-1] = n_iter
    edges = np.unique(np.r_[0, edges])
    return edges, np.sqrt(np.maximum(edges[:-1], 1) * edges[1:])


def draw(ax, series: dict[str, np.ndarray], denominator: float) -> None:
    """Mean over chains of the per-bin share, with a 10th-90th percentile band."""
    for arm, values in series.items():
        flat = values.reshape(-1, values.shape[-1])
        edges, centers = log_bins(flat.shape[1])
        cumulative = np.c_[np.zeros(len(flat)), np.cumsum(flat, axis=1)]
        binned = (cumulative[:, edges[1:]] - cumulative[:, edges[:-1]]) / np.diff(edges) / denominator
        lo, hi = np.percentile(binned, [10, 90], axis=0)
        ax.fill_between(centers, lo, hi, color=COLORS[arm], alpha=0.18, lw=0)
        ax.plot(centers, binned.mean(axis=0), color=COLORS[arm], lw=1.5, label=METHOD_NAMES[arm])
    ax.set_xscale("log")
    ax.set_xlim(1, flat.shape[1])
    ax.set_ylim(bottom=0)
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def figures(counts: dict[str, dict[str, np.ndarray]], order: list[str], probs: np.ndarray,
            args: argparse.Namespace) -> None:
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5})
    n_cols = 4
    n_rows = int(np.ceil(len(order) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(10, 2.05 * n_rows + 0.2), constrained_layout=True,
                             squeeze=False)
    for ax in axes.flat[len(order):]:
        ax.set_visible(False)
    for ax, dataset in zip(axes.flat, order):
        draw(ax, {arm: counts[dataset][arm].sum(-1) for arm in ARMS}, args.n_trees)
        ax.set_title(DISPLAY.get(dataset, dataset), loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("iteration")
    for ax in axes[:, 0]:
        ax.set_ylabel("share of trees changed")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", ncol=2, frameon=False, fontsize=9)
    fig.savefig(args.figure_dir / f"overall.{args.format}", dpi=200)
    plt.close(fig)

    panels = [d for d in MOVE_PANELS if d in counts]
    if not panels:
        return
    fig, axes = plt.subplots(len(panels), len(ACCEPT_COUNT_MOVES), figsize=(10, 2.25 * len(panels)),
                             constrained_layout=True, squeeze=False)
    for i, dataset in enumerate(panels):
        for j, move in enumerate(ACCEPT_COUNT_MOVES):
            ax = axes[i, j]
            draw(ax, {arm: counts[dataset][arm][..., j] for arm in ARMS}, args.n_trees * probs[j])
            ax.set_title(f"{DISPLAY.get(dataset, dataset)}: {move}", loc="left")
            if i == len(panels) - 1:
                ax.set_xlabel("iteration")
            if j == 0:
                ax.set_ylabel("acceptance rate")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", ncol=2, frameon=False, fontsize=9)
    fig.savefig(args.figure_dir / f"by_move.{args.format}", dpi=200)
    plt.close(fig)


def main(supplied: list[str] | None = None) -> int:
    args = parse_args(supplied)
    args.table_dir.mkdir(parents=True, exist_ok=True)
    probs = np.array([default_proposal_probs[move] for move in ACCEPT_COUNT_MOVES])

    counts, rows = {}, []
    for dataset in args.datasets:
        counts[dataset] = {arm: load_counts(args.store_root, dataset, args.runs, arm) for arm in ARMS}
        rows.append(setting_row(dataset, counts[dataset], probs, args.n_trees))
        print(f"[accept] {dataset}", flush=True)
    frame = pd.DataFrame(rows)

    summary = args.table_dir / "comparison_dataset_summary.csv"
    if summary.is_file():
        rhat = pd.read_csv(summary).pivot(index="dataset", columns="method", values="cross_rhat_median_mean")
        for method in METHOD_NAMES.values():
            frame[f"rhat_{method}"] = frame.dataset.map(rhat[method])
        frame = frame.sort_values("rhat_Default", kind="stable")
        spearman = spearman_table(frame)
        spearman.to_csv(args.table_dir / "accept_counts_spearman.csv", index=False)
        print(spearman.round(3).to_string(index=False))
    else:
        print(f"[accept] {summary} missing; run section7_methods.py for the R-hat columns", flush=True)
    frame.to_csv(args.table_dir / "accept_counts_settings.csv", index=False)

    std = frame[~frame.dart]
    print(f"standard settings: Default share mean {std.default_share.mean():.3f}, "
          f"MTMH share mean {std.mtmh_share.mean():.3f}; ratio {frame.share_ratio.min():.2f}-"
          f"{frame.share_ratio.max():.2f} over all settings")
    print(frame[["setting", "default_share", "mtmh_share", "share_ratio"]].round(3).to_string(index=False))

    figures(counts, list(frame.dataset), probs, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
