#!/usr/bin/env python
"""The paper's methods and PG-opt at equal wall time.

Each chain of run 0 was refitted alone on one node, one method after another,
into --time-store: Default and MTMH on one core, the PT methods with one worker
per temperature, pg_opt on one core (--pg-time-store). That gives each
method's seconds per iteration on a dataset. The time of a PT method counts
sampling only; tuning the ladder is left out.

The budget is a multiple of Default's time for its 10^4 iterations. Every run
of a method keeps the first iterations that fit in the budget at that speed,
and the chain statistics of section 7 use their last 70%. The draws come from
the paper store and --opt-store; the refitted run 0 must equal them.

    python diagnosis/pg/equal_time.py --time-store /scratch/$USER/bart_store_pgpar \\
        --pg-time-store /scratch/$USER/bart_store_pgpar_serial --opt-store /scratch/$USER/bart_store_pgopt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_pg_opt as cmp  # noqa: E402

METHODS = ("default", "default_pt", "mtmh", "mtmh_pt", "pg_opt")
TIMED_RUN = 0


def window_stats(post: np.ndarray, sig: np.ndarray, run: int, inputs, args) -> dict:
    truth, baseline, y_scale = inputs
    rmse, crps = cmp.predictive_metrics(post, sig, truth, y_scale, cmp.PREDICTIVE_NOISE_SEED + run)
    worst = cmp.worst_direction_summary(post, args.ridge_fraction)
    return {**cmp.full_draw_rhat(post), **cmp.chain_geometry(post),
            "worst_lambda_max": worst["lambda_max"], "rmse": rmse,
            "relative_rmse": rmse / baseline["naive_rmse"],
            "relative_crps": crps / baseline["climatology_crps"]}


def timing(args, dataset: str, method: str) -> dict:
    """Seconds per iteration from the refitted run 0, which must equal the stored one."""
    timed = args.pg_time_store if method == "pg_opt" else args.time_store
    ref = args.opt_store if method == "pg_opt" else args.store_root
    post = cmp.predictions(timed, dataset, TIMED_RUN, method)
    same = (np.array_equal(post, cmp.predictions(ref, dataset, TIMED_RUN, method))
            and np.array_equal(cmp.residual_variances(timed, dataset, TIMED_RUN, method),
                               cmp.residual_variances(ref, dataset, TIMED_RUN, method)))
    seconds = float(cmp.stored(timed, dataset, TIMED_RUN, method, "fit_seconds").mean())
    return {"dataset": dataset, "method": cmp.NAMES[method], "draws_identical": same,
            "chain_seconds": seconds, "ms_per_iter": 1e3 * seconds / post.shape[1]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store-root", type=Path, default=cmp.DIAG / "store")
    parser.add_argument("--time-store", type=Path, required=True)
    parser.add_argument("--pg-time-store", type=Path, required=True)
    parser.add_argument("--opt-store", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "equal_time")
    parser.add_argument("--runs", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--budgets", nargs="+", type=float, default=[0.5, 1.0])
    parser.add_argument("--burn-fraction", type=float, default=0.3)
    parser.add_argument("--ridge-fraction", type=float, default=1e-8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    times, rows = [], []
    for dataset in cmp.DATASETS:
        speed = {m: timing(args, dataset, m) for m in METHODS}
        times.extend(speed.values())
        default_iters = cmp.predictions(args.store_root, dataset, TIMED_RUN, "default").shape[1]
        budget_ms = default_iters * speed["default"]["ms_per_iter"]
        for run in args.runs:
            inputs = cmp.run_inputs(args, dataset, run)
            for m in METHODS:
                store = args.opt_store if m == "pg_opt" else args.store_root
                post = cmp.predictions(store, dataset, run, m)
                sig = cmp.residual_variances(store, dataset, run, m)
                for b in args.budgets:
                    k = min(post.shape[1], int(b * budget_ms / speed[m]["ms_per_iter"]))
                    burn = int(args.burn_fraction * k)
                    rows.append({"dataset": dataset, "run": run, "budget": b, "method": cmp.NAMES[m],
                                 "iterations": k,
                                 **window_stats(post[:, burn:k], sig[:, burn:k], run, inputs, args)})
            print(f"[equal_time] {dataset} run {run:03d}", flush=True)
    runs = pd.DataFrame(rows)
    pd.DataFrame(times).to_csv(args.out / "equal_time_timing.csv", index=False)
    runs.to_csv(args.out / "equal_time_runs.csv", index=False)
    metrics = [c for c in runs.columns if c not in ("dataset", "run", "budget", "method")]
    summary = runs.groupby(["dataset", "budget", "method"], sort=False)[metrics].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().to_csv(args.out / "equal_time_summary.csv", index=False)
    print(f"[equal_time] outputs in {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
