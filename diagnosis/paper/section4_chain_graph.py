#!/usr/bin/env python3
"""Pairwise prediction R-hat and chain agreement graphs for every stored run.

Uses the paper's post-warmup latent-f draws. Discovers records in store/*/preds;
no sampling, outcome noise, or target-data downloads are needed. At most four
single-thread workers run, with the process tree restricted to four logical
CPUs. Cached results allow interrupted runs and plot-only reruns to resume.
"""
from __future__ import annotations

import os

# Set before importing numerical libraries, including in Windows spawn children.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["MPLBACKEND"] = "Agg"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time

import arviz as az
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from threadpoolctl import threadpool_limits

from core import (ResultCache, load_with_shape, markdown_table,
                  pairwise_pointwise_rhat, pointwise_rhat)

HERE = Path(__file__).resolve().parent
RECORDS = ("default", "mtmh", "default_pt", "mtmh_pt", "default_long", "default_long_tail")
LABELS = dict(zip(RECORDS, ("Default", "MTMH", "Default+PT", "MTMH+PT",
                           "Default long (thinned)", "Default long (tail)")))
COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")
VERSION = 1


def restrict_cpus(count: int) -> list[int]:
    """Restrict this process and its spawned children to <= count logical CPUs."""
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.GetProcessAffinityMask.argtypes = [ctypes.c_void_p,
                                                ctypes.POINTER(ctypes.c_size_t),
                                                ctypes.POINTER(ctypes.c_size_t)]
        kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        handle = kernel.GetCurrentProcess()
        current, system = ctypes.c_size_t(), ctypes.c_size_t()
        if not kernel.GetProcessAffinityMask(handle, ctypes.byref(current), ctypes.byref(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        selected = [i for i in range(8 * ctypes.sizeof(current)) if current.value & (1 << i)][:count]
        if not kernel.SetProcessAffinityMask(handle, sum(1 << i for i in selected)):
            raise ctypes.WinError(ctypes.get_last_error())
        return selected
    if hasattr(os, "sched_getaffinity"):
        selected = sorted(os.sched_getaffinity(0))[:count]
        os.sched_setaffinity(0, selected)
        return selected
    raise RuntimeError("Cannot enforce the requested CPU affinity on this platform")


def graph_stats(n_chains: int, pairs: np.ndarray, edges: np.ndarray) -> dict:
    adjacency = [set() for _ in range(n_chains)]
    for (a, b), edge in zip(pairs, edges):
        if edge:
            adjacency[a].add(int(b))
            adjacency[b].add(int(a))
    unseen, groups = set(range(n_chains)), []
    while unseen:
        pending, component = [min(unseen)], set()
        while pending:
            node = pending.pop()
            if node in component:
                continue
            component.add(node)
            pending.extend(adjacency[node] - component)
        unseen -= component
        groups.append(sorted(component))
    sizes = sorted((len(g) for g in groups), reverse=True)
    nonclique = sum(any(len(adjacency[node] & set(g)) != len(g) - 1 for node in g)
                   for g in groups)
    return {
        "n_edges": int(np.sum(edges)), "n_components": len(groups),
        "n_groups": sum(size >= 2 for size in sizes),
        "n_isolated": sizes.count(1), "largest_component": max(sizes),
        "component_sizes": "+".join(map(str, sizes)),
        "components": "|".join(",".join(str(node + 1) for node in g) for g in groups),
        "n_nonclique_components": nonclique,
        "is_connected": len(groups) == 1,
        "is_complete": bool(np.all(edges)),
    }


def discover(args) -> list[dict]:
    grouped = {}
    for path in sorted(args.store_root.glob("*/preds/*__preds.csv")):
        match = re.search(r"__run(\d+)__(.+)__preds\.csv$", path.name)
        if not match:
            continue
        run, record, dataset = int(match[1]), match[2], path.parent.parent.name
        if args.datasets and dataset not in args.datasets:
            continue
        if args.runs is not None and run not in args.runs:
            continue
        if record not in args.records and record != "default":
            continue
        paths = grouped.setdefault((dataset, run), {})
        if record in paths:
            raise ValueError(f"Duplicate record: {dataset}, {run}, {record}")
        paths[record] = str(path.resolve())
    jobs = []
    for (dataset, run), paths in grouped.items():
        if "default" not in paths:
            raise ValueError(f"Missing Default reference: {dataset}, run {run}")
        records = [r for r in args.records if r in paths]
        if records:
            jobs.append({"dataset": dataset, "run": run, "paths": paths, "records": records,
                         "burn": args.burn, "cache": not args.no_cache})
    if not jobs:
        raise ValueError("No prediction records found")
    if args.datasets:
        missing = set(args.datasets) - {j["dataset"] for j in jobs}
        if missing:
            raise ValueError(f"Datasets not found: {sorted(missing)}")
    return jobs


def compute_run(job: dict) -> list[dict]:
    threadpool_limits(limits=1)
    dataset, run, paths = job["dataset"], job["run"], job["paths"]
    settings = {"version": VERSION, "burn": job["burn"], "method": "rank",
                "selection": "argmax_all_chain_default_rhat"}
    cache = ResultCache("section4_chain_graph", settings, enabled=job["cache"])
    payloads, default, selected = [], None, None
    # Load Default first to choose one common input for all records of this run.
    for record in ["default", *[r for r in job["records"] if r != "default"]]:
        inputs = sorted(set((Path(paths[record]), Path(paths["default"]))))
        key = (dataset, f"run{run:03d}", record)
        payload = cache.get(key, inputs)
        if payload is None:
            draws = load_with_shape(Path(paths[record])).transpose(0, 2, 1)[:, job["burn"]:, :]
            if draws.shape[1] < 4:
                raise ValueError(f"Insufficient retained draws: {key}, {draws.shape}")
            all_rhat = pointwise_rhat(draws)
            if not np.isfinite(all_rhat).all():
                raise ValueError(f"Non-finite all-chain R-hat: {key}")
            if record == "default":
                selected = int(np.argmax(all_rhat))
            if selected is None or selected >= draws.shape[2]:
                raise ValueError(f"Reference input does not match record: {key}")
            pairs, values = pairwise_pointwise_rhat(draws)
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite pairwise R-hat: {key}")
            payload = {"dataset": dataset, "run": run, "record": record,
                       "n_chains": draws.shape[0], "n_draws": draws.shape[1],
                       "n_inputs": draws.shape[2], "selected_input": selected,
                       "pairs": pairs, "rhat": values, "all_rhat": all_rhat,
                       "selected_draws": np.ascontiguousarray(draws[:, :, selected])}
            cache.put(key, inputs, payload)
            del draws
            payload["cache_hit"] = False
        else:
            payload["cache_hit"] = True
        if record == "default":
            selected = payload["selected_input"]
            default = payload
        if (payload["n_chains"], payload["n_inputs"], payload["n_draws"]) != (
                default["n_chains"], default["n_inputs"], default["n_draws"]):
            raise ValueError(f"Record dimensions differ from Default: {key}")
        if payload["selected_input"] != selected:
            raise ValueError(f"Cached selection mismatch: {key}")
        if record in job["records"]:
            payloads.append(payload)
    return payloads


def make_tables(payloads: list[dict], thresholds: list[float], output: Path) -> dict:
    raw, pair_rows, graphs, records = [], [], [], []
    for p in payloads:
        ident = {k: p[k] for k in ("dataset", "run", "record")}
        values, pairs, jstar = p["rhat"], p["pairs"], p["selected_input"]
        records.append({**ident, **{k: p[k] for k in ("n_chains", "n_draws", "n_inputs", "selected_input")},
                        "all_rhat_median": float(np.median(p["all_rhat"])),
                        "all_rhat_q90": float(np.quantile(p["all_rhat"], .9)),
                        "selected_all_rhat": float(p["all_rhat"][jstar])})
        for k, (a, b) in enumerate(pairs):
            pair_id = {**ident, "chain_a": a + 1, "chain_b": b + 1}
            raw.extend({**pair_id, "input_index": j, "rhat": value,
                        "is_default_worst_input": j == jstar}
                       for j, value in enumerate(values[k]))
            for rho in thresholds:
                pair_rows.append({**pair_id, "threshold": rho,
                                  "panel_pass_fraction": float(np.mean(values[k] < rho)),
                                  "rhat_median": float(np.median(values[k])),
                                  "rhat_q90": float(np.quantile(values[k], .9)),
                                  "rhat_max": float(np.max(values[k])),
                                  "selected_input": jstar, "selected_rhat": values[k, jstar]})
        for rho in thresholds:
            passes = values < rho
            for j in range(p["n_inputs"]):
                graphs.append({**ident, "threshold": rho, "scope": "input", "input_index": j,
                               "is_default_worst_input": j == jstar,
                               **graph_stats(p["n_chains"], pairs, passes[:, j])})
            for scope, edges in (("intersection", passes.all(axis=1)), ("union", passes.any(axis=1))):
                graphs.append({**ident, "threshold": rho, "scope": scope, "input_index": -1,
                               "is_default_worst_input": False,
                               **graph_stats(p["n_chains"], pairs, edges)})
    tables = {"chain_pair_rhat": pd.DataFrame(raw), "chain_pair_summary": pd.DataFrame(pair_rows),
              "chain_graph_summary": pd.DataFrame(graphs), "chain_graph_records": pd.DataFrame(records)}
    stats = tables["chain_graph_summary"].copy()
    selected = stats[stats.is_default_worst_input].copy()
    selected["scope"] = "default_worst_input"
    stats = pd.concat([stats, selected], ignore_index=True)
    stats["all_isolated"] = stats.n_edges.eq(0)
    stats["multiple_groups"] = stats.n_groups.ge(2)
    stats["has_nonclique_component"] = stats.n_nonclique_components.gt(0)
    aggregated = stats.groupby(["dataset", "record", "threshold", "scope"], sort=False).agg(
        n_graphs=("n_edges", "size"), mean_edges=("n_edges", "mean"),
        fraction_complete=("is_complete", "mean"), fraction_connected=("is_connected", "mean"),
        fraction_all_isolated=("all_isolated", "mean"), fraction_multiple_groups=("multiple_groups", "mean"),
        fraction_nonclique=("has_nonclique_component", "mean"),
        mean_isolated=("n_isolated", "mean")).reset_index()
    q = tables["chain_pair_summary"].groupby(["dataset", "record", "threshold"]).panel_pass_fraction.mean()
    aggregated = aggregated.merge(q.rename("mean_pair_panel_pass_fraction").reset_index(),
                                  on=["dataset", "record", "threshold"], validate="many_to_one")
    tables["chain_graph_dataset_summary"] = aggregated
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    for rho in thresholds:
        part = aggregated[(aggregated.scope == "input") & (aggregated.threshold == rho)]
        suffix = f"{rho:.6g}".replace(".", "")
        part.pivot(index="dataset", columns="record", values="mean_pair_panel_pass_fraction").to_csv(
            output / f"chain_graph_panel_pass_dataset_rho{suffix}.csv")
    return tables


def plot_graph(ax, p: dict, rho: float, input_index: int | None = None) -> None:
    n, pairs, values = p["n_chains"], p["pairs"], p["rhat"]
    edges = (values < rho).all(axis=1) if input_index is None else values[:, input_index] < rho
    angles = np.pi / 2 - np.arange(n) * 2 * np.pi / n
    xy = np.column_stack((np.cos(angles), np.sin(angles)))
    for k, (a, b) in enumerate(pairs):
        ax.plot(xy[[a, b], 0], xy[[a, b], 1], color="0.2" if edges[k] else ".88",
                lw=1.8 if edges[k] else .7, ls="-" if edges[k] else ":", zorder=0)
    ax.scatter(xy[:, 0], xy[:, 1], c=[COLORS[c % len(COLORS)] for c in range(n)], s=190, zorder=1)
    for c in range(n):
        ax.text(*xy[c], str(c + 1), ha="center", va="center", color="white", fontsize=9)
    stats = graph_stats(n, pairs, edges)
    ax.set_title(f"{stats['n_edges']}/{len(pairs)} edges; groups {stats['component_sizes']}", fontsize=8)
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_run(task: tuple) -> str:
    threadpool_limits(limits=1)
    payloads, thresholds, directory = task
    dataset, run = payloads[0]["dataset"], payloads[0]["run"]
    j = payloads[0]["selected_input"]
    nrows = len(payloads)
    fig, axes = plt.subplots(nrows, 1 + 2 * len(thresholds),
                             figsize=(17, 2.25 * nrows + .8), squeeze=False,
                             gridspec_kw={"width_ratios": [2.3] + [1] * (2 * len(thresholds))})
    pooled = np.concatenate([p["selected_draws"].reshape(-1) for p in payloads])
    lo, hi = np.quantile(pooled, [.002, .998])
    span = max(hi - lo, 1e-10)
    grid = np.linspace(lo - .08 * span, hi + .08 * span, 200)
    for row, p in enumerate(payloads):
        ax = axes[row, 0]
        for c, draws in enumerate(p["selected_draws"]):
            if np.std(draws) > 0:
                ax.plot(grid, gaussian_kde(draws)(grid), color=COLORS[c % len(COLORS)], lw=1)
            else:
                ax.axvline(draws[0], color=COLORS[c % len(COLORS)], lw=1)
        ax.set_xlim(grid[0], grid[-1])
        ax.set_yticks([])
        ax.set_ylabel(LABELS.get(p["record"], p["record"]), fontsize=8)
        ax.set_title(f"all-chain R-hat = {p['all_rhat'][j]:.3f}", fontsize=8)
        for col, rho in enumerate(thresholds):
            plot_graph(axes[row, col + 1], p, rho, j)
            plot_graph(axes[row, col + 1 + len(thresholds)], p, rho)
    headings = ["Latent f density at Default's worst input"] + [
        f"Same input; rho={rho}" for rho in thresholds] + [
        f"All-input intersection; rho={rho}" for rho in thresholds]
    for col, heading in enumerate(headings):
        axes[0, col].text(.5, 1.32, heading, ha="center", transform=axes[0, col].transAxes, fontsize=8)
    fig.suptitle(f"{dataset.removeprefix('fixed100_')}, run {run:03d}, input {j} (zero-based)\n"
                 "Solid edges: pairwise rank-split R-hat < rho; dotted pairs fail the threshold", fontsize=10)
    fig.legend(handles=[Line2D([], [], color=COLORS[c], label=f"chain {c + 1}")
                        for c in range(min(4, payloads[0]["n_chains"]))],
               loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, .025, 1, .95))
    stem = Path(directory) / f"chain_graph_{dataset}_run{run:03d}"
    fig.savefig(stem.with_suffix(".png"), dpi=150)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)

    fig, axes = plt.subplots(nrows, len(thresholds), figsize=(3.0 * len(thresholds), 2.5 * nrows), squeeze=False)
    for row, p in enumerate(payloads):
        n = p["n_chains"]
        for col, rho in enumerate(thresholds):
            matrix = np.full((n, n), np.nan)
            for (a, b), q in zip(p["pairs"], (p["rhat"] < rho).mean(axis=1)):
                matrix[a, b] = matrix[b, a] = q
            ax = axes[row, col]
            image = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis")
            for a in range(n):
                for b in range(n):
                    if a != b:
                        ax.text(b, a, f"{matrix[a, b]:.0%}", ha="center", va="center", fontsize=8,
                                color="white" if matrix[a, b] < .55 else "black")
            ax.set_xticks(range(n), range(1, n + 1))
            ax.set_yticks(range(n), range(1, n + 1))
            ax.set_title(f"rho={rho}", fontsize=9)
            if col == 0:
                ax.set_ylabel(LABELS.get(p["record"], p["record"]), fontsize=8)
    fig.suptitle(f"{dataset.removeprefix('fixed100_')}, run {run:03d}\n"
                 "Fraction of panel inputs with pairwise R-hat < rho", fontsize=10)
    fig.tight_layout(rect=(0, .025, .93, .96))
    color_ax = fig.add_axes((.94, .15, .015, .65))
    fig.colorbar(image, cax=color_ax)
    stem = Path(directory) / f"chain_pair_panel_{dataset}_run{run:03d}"
    fig.savefig(stem.with_suffix(".png"), dpi=150)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)
    return f"{dataset} run {run:03d}"


def write_report(tables: dict, args, manifest: dict) -> None:
    summary = tables["chain_graph_dataset_summary"].copy()
    summary["setting_group"] = np.where(
        summary.dataset.str.startswith("fixed100_FriedmanSparseDir"), "dart", "standard_bart")
    method = summary.groupby(["setting_group", "record", "threshold", "scope"], sort=False).agg(
        n_datasets=("dataset", "size"), mean_pair_panel_pass_fraction=("mean_pair_panel_pass_fraction", "mean"),
        fraction_complete=("fraction_complete", "mean"), fraction_connected=("fraction_connected", "mean"),
        fraction_all_isolated=("fraction_all_isolated", "mean"),
        fraction_multiple_groups=("fraction_multiple_groups", "mean"),
        fraction_nonclique=("fraction_nonclique", "mean")).reset_index()
    standard = method[method.setting_group.eq("standard_bart")].drop(columns="setting_group")
    dart = method[method.setting_group.eq("dart")].drop(columns="setting_group")
    standard.to_csv(args.table_dir / "chain_graph_method_summary.csv", index=False)
    dart.to_csv(args.table_dir / "chain_graph_dart_summary.csv", index=False)
    lines = ["# Pairwise prediction-chain agreement", "",
             f"Completed {manifest['n_datasets']} datasets, {manifest['n_runs']} dataset/run combinations, "
             f"{manifest['n_records']} records; {manifest['n_pair_input_rhats']:,} pair/input R-hat values.", "",
             "Rank-normalized split R-hat is recomputed separately for every pair of original chains. "
             f"The first {args.burn:,} stored draws are removed from each record. "
             "Long thinned and contiguous-tail records follow the existing paper convention. "
             "The selected input is the maximum all-chain R-hat input of production Default in the same run. "
             "The selected-input display is descriptive and is supplemented by all-panel results.", "",
             "Panel fraction is the fraction of monitored inputs passing the strict inequality R-hat < rho. "
             "Intersection requires every input to pass; union requires at least one. "
             "n_components includes isolated chains; n_groups counts only components of size >=2; "
             "n_isolated counts singleton components. Component memberships use one-based chain IDs; "
             "input_index uses zero-based panel positions. Non-clique components contain at least one "
             "unconnected pair despite path connectivity. Complete means all six pairs pass.", "",
             "Each graph compares chains targeting the same fitted posterior. PT records contain cold chains. "
             "The graphs describe agreement in monitored prediction marginals. "
             "Components are not estimates of posterior mode counts or mode weights; "
             "even a complete graph is not a joint-distribution convergence test.", "",
             "## Across-dataset summaries", "",
             "Standard-BART settings and the DART extension are summarized separately. "
             "Dataset means have equal weight; within a dataset, runs and input positions have equal weight. "
             "Fractions below are on a 0--1 scale. A boundary of 1.01 is the agreement reference; "
             "1.10 marks severe disagreement, so a pair below 1.10 need not agree at 1.01.", ""]
    columns = ["record", "mean_pair_panel_pass_fraction", "fraction_complete", "fraction_connected",
               "fraction_all_isolated", "fraction_nonclique"]
    for name, frame in (("Standard BART", standard), ("DART extension", dart)):
        if frame.empty:
            continue
        lines.extend([f"### {name}", ""])
        for rho in args.thresholds:
            part = frame[(frame.threshold == rho) & (frame.scope == "input")][columns].round(4)
            lines.extend([f"#### rho={rho}, input graphs", "", markdown_table(part), ""])
    lines.extend(["## Files", "", "- chain_pair_rhat.csv: every pair/input statistic.",
                  "- chain_pair_summary.csv: pairwise panel summaries at every threshold.",
                  "- chain_graph_summary.csv: every input graph plus panel intersection and union graphs.",
                  "- chain_graph_records.csv: dimensions, reference input and all-chain R-hat summaries.",
                  "- chain_graph_dataset_summary.csv: summaries across runs within dataset.",
                  "- chain_graph_method_summary.csv: summaries across standard-BART settings.",
                  "- chain_graph_dart_summary.csv: separate summaries across DART settings.",
                  "- chain_graph_manifest.json: settings, versions and source-file metadata.",
                  f"- Figures: {args.figure_dir.resolve()}", ""])
    (args.table_dir / "chain_graph_report.md").write_text("\n".join(lines), encoding="utf-8")


def plot_overviews(tables: dict, args) -> None:
    """One page per metric, covering every dataset, record and threshold."""
    frame = tables["chain_graph_dataset_summary"]
    datasets = sorted(frame.dataset.unique())
    records = [r for r in RECORDS if r in set(frame.record)]
    for scope, column, description in (
        ("input", "mean_pair_panel_pass_fraction", "Mean fraction of inputs passing, averaged over pairs and runs"),
        ("intersection", "fraction_complete", "Fraction of runs with all pairs passing at every panel input"),
    ):
        fig, axes = plt.subplots(1, len(args.thresholds),
                                 figsize=(6 * len(args.thresholds), .36 * len(datasets) + 2.3), squeeze=False)
        for k, rho in enumerate(args.thresholds):
            part = frame[(frame.scope == scope) & (frame.threshold == rho)]
            matrix = part.pivot(index="dataset", columns="record", values=column).reindex(
                index=datasets, columns=records).to_numpy()
            ax = axes[0, k]
            image = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto")
            for i in range(len(datasets)):
                for j in range(len(records)):
                    if np.isfinite(matrix[i, j]):
                        ax.text(j, i, f"{matrix[i, j]:.0%}", ha="center", va="center", fontsize=7,
                                color="white" if matrix[i, j] < .55 else "black")
            ax.set_yticks(range(len(datasets)),
                          [d.removeprefix("fixed100_").removesuffix("_subsample10000")
                           for d in datasets], fontsize=8)
            ax.set_xticks(range(len(records)), [LABELS[r] for r in records], rotation=45, ha="right", fontsize=8)
            ax.set_title(f"rho={rho}")
        fig.suptitle(description, fontsize=11)
        fig.tight_layout(rect=(0, 0, .94, .96))
        color_ax = fig.add_axes((.955, .22, .008, .58))
        fig.colorbar(image, cax=color_ax)
        stem = args.figure_dir / f"chain_graph_overview_{scope}"
        fig.savefig(stem.with_suffix(".png"), dpi=150)
        fig.savefig(stem.with_suffix(".pdf"))
        plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store-root", type=Path, default=HERE.parent / "store")
    parser.add_argument("--table-dir", type=Path, default=HERE / "tables")
    parser.add_argument("--figure-dir", type=Path, default=HERE / "figures" / "chain_graph")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--runs", nargs="+", type=int)
    parser.add_argument("--records", nargs="+", choices=RECORDS, default=list(RECORDS))
    parser.add_argument("--thresholds", nargs="+", type=float, default=[1.01, 1.10])
    parser.add_argument("--burn", type=int, default=3000)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    if args.burn < 0 or any(not np.isfinite(t) or t <= 1 for t in args.thresholds):
        parser.error("burn must be >=0 and thresholds finite and >1")
    args.records = list(dict.fromkeys(args.records))
    args.thresholds = list(dict.fromkeys(args.thresholds))
    cpus = restrict_cpus(args.workers)
    threadpool_limits(limits=1)
    start = time.monotonic()
    args.table_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    jobs = discover(args)
    expected = sum(len(j["records"]) for j in jobs)
    print(f"[chain graph] {len({j['dataset'] for j in jobs})} datasets, {len(jobs)} runs, "
          f"{expected} records; {args.workers} workers; CPUs {cpus}", flush=True)
    payloads, run_payloads = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(compute_run, job): job for job in jobs}
        for count, future in enumerate(as_completed(futures), 1):
            job = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                raise RuntimeError(f"Failed {job['dataset']} run {job['run']:03d}") from exc
            payloads.extend(result)
            run_payloads.append(result)
            print(f"[compute {count}/{len(jobs)}] {job['dataset']} run {job['run']:03d}; "
                  f"{sum(p['cache_hit'] for p in result)}/{len(result)} cached; "
                  f"elapsed {time.monotonic() - start:.1f}s", flush=True)
        payloads.sort(key=lambda p: (p["dataset"], p["run"], RECORDS.index(p["record"])))
        if len(payloads) != expected:
            raise AssertionError((len(payloads), expected))
        tables = make_tables(payloads, args.thresholds, args.table_dir)
        print(f"[tables] saved {len(tables['chain_pair_rhat']):,} pair/input values and "
              f"{len(tables['chain_graph_summary']):,} graphs", flush=True)
        if not args.no_figures:
            plot_futures = [pool.submit(plot_run, (p, args.thresholds, str(args.figure_dir))) for p in run_payloads]
            for count, future in enumerate(as_completed(plot_futures), 1):
                print(f"[plot {count}/{len(plot_futures)}] {future.result()}; "
                      f"elapsed {time.monotonic() - start:.1f}s", flush=True)
    sources = sorted({path for job in jobs for path in job["paths"].values()})
    if not args.no_figures:
        plot_overviews(tables, args)
    manifest = {"completed_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": time.monotonic() - start, "version": VERSION,
                "arviz_version": az.__version__, "numpy_version": np.__version__,
                "workers": args.workers, "logical_cpus": cpus, "numerical_threads_per_worker": 1,
                "burn": args.burn, "rhat_method": "rank", "thresholds": args.thresholds,
                "edge_rule": "finite pairwise rank-split R-hat < threshold",
                "n_datasets": len({j["dataset"] for j in jobs}), "n_runs": len(jobs),
                "n_records": len(payloads), "n_pair_input_rhats": len(tables["chain_pair_rhat"]),
                "n_graphs": len(tables["chain_graph_summary"]),
                "figure_run_count": 0 if args.no_figures else len(run_payloads),
                "datasets": sorted({j["dataset"] for j in jobs}),
                "records": args.records, "cache_hits": sum(p["cache_hit"] for p in payloads),
                "sources": [{"path": path, "size": Path(path).stat().st_size,
                             "mtime_ns": Path(path).stat().st_mtime_ns} for path in sources]}
    write_report(tables, args, manifest)
    (args.table_dir / "chain_graph_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[done] {len(payloads)} records; {manifest['elapsed_seconds']:.1f}s; "
          f"report: {args.table_dir / 'chain_graph_report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
