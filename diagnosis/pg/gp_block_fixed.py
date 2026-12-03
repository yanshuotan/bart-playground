#!/usr/bin/env python
"""Fixed conditional experiments for GP-guided block PG (section 13.1 of the note).

A snapshot is the final state of a Default chain on training split 0 after
`--burn` sweeps, with its own seed, so snapshots come from dispersed chains.
In each snapshot a random block of b trees is redrawn while the other trees
and sigma2 stay fixed; the residual of the other trees is the block's target.
On this fixed problem each method runs

* `--uncond` independent unconditional SMC runs (normaliser variability and
  particle diversity before any reference effect), then
* a conditional chain of `--warmup` + `--retained` block updates started from
  the snapshot's block (mobility of the selected structures).

Methods (all N = 32, conditional multinomial resampling at ESS < N / 2):

    guided       GP-guided block PG: trees built one after another, trees still
                 to come stood in for by the GP guide
    interleaved  plain block PG of the note: no GP, the block's trees grown
                 together breadth-first
    treewise     plain block PG in the guided method's order, without the GP

Writes one JSON-lines file per (snapshot, method) and a summary table:

    python diagnosis/pg/gp_block_fixed.py run --dataset friedman --block-size 5 \\
        --snapshots 0-19 --out /scratch/$USER/bart_store_gpblock
    python diagnosis/pg/gp_block_fixed.py summarize --out /scratch/$USER/bart_store_gpblock
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))   # this checkout's bart_playground

from bart_playground import DefaultBART, GPBlockPGBART  # noqa: E402
from bart_playground.gp_block_pg import block_conditional_mean, tree_to_heap  # noqa: E402
from bart_playground.samplers import default_proposal_probs  # noqa: E402
from experiment_fixed100 import make_fixed100_splits  # noqa: E402
from fixed100_support import load_dataset  # noqa: E402

METHODS = {
    "guided": dict(guide=True, order="treewise"),
    "interleaved": dict(guide=False, order="interleaved"),
    "treewise": dict(guide=False, order="treewise"),
}
N_TREES = 100
SNAPSHOT_SEED = 7000      # Default chain of snapshot k: SNAPSHOT_SEED + k
BLOCK_SEED = 8000         # block labels of snapshot k: rng(BLOCK_SEED + k)
RUN_SEED = 9000           # SMC randomness: rng(RUN_SEED + 100 k + method index)


def parse_ids(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def training_split(dataset: str):
    X, y = load_dataset(dataset)
    split = make_fixed100_splits(X, y, n_runs=1)[0]
    return split["X_train"], split["y_train"]


def snapshot(X, y, k: int, burn: int):
    """Default chain k after `burn` sweeps: (model, final state, seconds)."""
    t0 = time.perf_counter()
    model = DefaultBART(ndpost=1, nskip=burn, n_trees=N_TREES, tol=1, random_state=SNAPSHOT_SEED + k,
                        proposal_probs=default_proposal_probs)
    model.fit(X, y, quietly=True)
    return model, model.trace[-1], time.perf_counter() - t0


def block_sampler(model: DefaultBART, b: int, method: str):
    """The block CSMC of `method` on the snapshot model's data and grid."""
    gp = GPBlockPGBART(ndpost=1, nskip=0, n_trees=N_TREES, block_size=b, n_particles=32,
                       random_state=0, **METHODS[method])
    sampler = gp.sampler
    sampler.add_data(model.data)
    sampler.add_thresholds(model.preprocessor.thresholds)
    t0 = time.perf_counter()
    sampler._setup(np.empty(0))
    return sampler, time.perf_counter() - t0


def structure(vars_, thr) -> frozenset:
    return frozenset((int(h), int(vars_[h]), float(thr[h])) for h in range(len(vars_)) if vars_[h] >= 0)


def heap_refs(state, n_rows, dtype):
    out = []
    for tree in state.trees:
        vars_, thr, _, _ = tree_to_heap(tree, n_rows, dtype)
        out.append((vars_.astype(np.int64), thr))
    return out


def run_snapshot(args, X, y, k: int):
    model, state, snap_sec = snapshot(X, y, k, args.burn)
    labels = [int(x) for x in np.random.default_rng(BLOCK_SEED + k).permutation(N_TREES)[:args.block_size]]
    r = np.asarray(model.data.y - state.evaluate(all_except=labels), dtype=np.float64)
    sigma2 = float(state.global_params["eps_sigma2"][0])
    n = r.shape[0]
    out_dir = Path(args.out) / args.dataset / f"b{args.block_size}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for mi, method in enumerate(args.methods):
        path = out_dir / f"snap{k:02d}__{method}.jsonl"
        if path.exists() and not args.overwrite:
            print(f"skip {path}", flush=True)
            continue
        sampler, setup_sec = block_sampler(model, args.block_size, method)
        csmc = sampler._csmc
        tau = float(sampler.tree_prior.f_sigma2)
        dtype = sampler._thr_vals.dtype
        ref = [(state.trees[t].vars.astype(np.int64), state.trees[t].thresholds) for t in labels]
        rng = np.random.default_rng(RUN_SEED + 100 * k + mi)
        rows = []
        head = {"kind": "meta", "dataset": args.dataset, "b": args.block_size, "snapshot": k,
                "method": method, "labels": labels, "n": n, "sigma2": sigma2, "tau": tau,
                "burn": args.burn, "snapshot_sec": snap_sec, "setup_sec": setup_sec,
                "n_rules": int(csmc.t_var.shape[0])}
        if sampler.guide is not None:
            info = sampler.guide.info
            head["guide"] = {key: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else v)
                             for key, v in info.items() if key != "eigenvalues"}
        rows.append(head)
        for rep in range(args.uncond):
            t0 = time.perf_counter()
            _, d = csmc.run(r, sigma2, tau, None, rng, b=args.block_size)
            rows.append({"kind": "uncond", "rep": rep, "sec": time.perf_counter() - t0,
                         "logZ": d["logZ"], "n_distinct": d["n_distinct"], "final_ess": d["final_ess"],
                         "max_weight": d["max_weight"], "resample": d["resample"], "stages": d["stages"],
                         "min_ess": d["min_ess"], "logH_sd": d["logH_sd"], "root_ess": d["root_ess"]})
        f_old = None
        for it in range(args.warmup + args.retained):
            t0 = time.perf_counter()
            new, d = csmc.run(r, sigma2, tau, ref, rng)
            sec = time.perf_counter() - t0
            new_ref = heap_refs(new, n, dtype)
            old_s = [structure(*x) for x in ref]
            new_s = [structure(*x) for x in new_ref]
            # Changes by position, and after matching structures across labels.
            pool = list(old_s)
            matched = 0
            for s_ in new_s:
                if s_ in pool:
                    pool.remove(s_)
                    matched += 1
            root_old = [x[0][0] if x[0][0] >= 0 else -1 for x in ref]
            root_new = [x[0][0] if x[0][0] >= 0 else -1 for x in new_ref]
            thr_old = [float(x[1][0]) if x[0][0] >= 0 else math.nan for x in ref]
            thr_new = [float(x[1][0]) if x[0][0] >= 0 else math.nan for x in new_ref]
            f_new = block_conditional_mean(new, r, sigma2, tau)
            disp = math.nan if f_old is None else float(np.sqrt(np.mean((f_new - f_old) ** 2)))
            rows.append({"kind": "cond", "it": it, "sec": sec,
                         "changed": [int(a != b_) for a, b_ in zip(old_s, new_s)],
                         "changed_perm": args.block_size - matched,
                         "root_changed": [int(not (ro == rn and (ro == -1 or to == tn)))
                                          for ro, rn, to, tn in zip(root_old, root_new, thr_old, thr_new)],
                         "leaves": [len(t.leaves) for t in new.trees],
                         "selected_ref": bool(d["selected_ref"]), "resample": d["resample"],
                         "stages": d["stages"], "min_ess": d["min_ess"], "final_ess": d["final_ess"],
                         "n_distinct": d["n_distinct"], "logH_sd": d["logH_sd"], "root_ess": d["root_ess"],
                         "disp": disp})
            ref = new_ref
            f_old = f_new
        tmp = path.with_suffix(".tmp")
        with tmp.open("w") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        tmp.replace(path)
        cond = [x for x in rows if x["kind"] == "cond"][args.warmup:]
        print(f"{args.dataset} b={args.block_size} snap {k} {method}: setup {setup_sec:.1f}s, "
              f"uncond {np.mean([x['sec'] for x in rows if x['kind'] == 'uncond']):.2f}s/run, "
              f"cond {np.mean([x['sec'] for x in cond]):.2f}s/update, "
              f"changed/block {np.mean([sum(x['changed']) for x in cond]):.2f}", flush=True)


def summarize(args):
    import pandas as pd
    recs = []
    for path in sorted(Path(args.out).glob("*/b*/snap*__*.jsonl")):
        rows = [json.loads(line) for line in path.open()]
        meta = rows[0]
        unc = [x for x in rows if x["kind"] == "uncond"]
        cond = [x for x in rows if x["kind"] == "cond"]
        warm = args.warmup
        cond = cond[warm:]
        if not cond:
            continue
        b = meta["b"]
        logZ = np.array([x["logZ"] for x in unc])
        ch = np.array([x["changed"] for x in cond])
        recs.append({
            "dataset": meta["dataset"], "b": b, "method": meta["method"], "snapshot": meta["snapshot"],
            "logZ_sd": float(np.std(logZ)) if len(logZ) else math.nan,
            "uncond_distinct": float(np.mean([x["n_distinct"] for x in unc])) if unc else math.nan,
            "uncond_final_ess": float(np.mean([x["final_ess"] for x in unc])) if unc else math.nan,
            "uncond_sec": float(np.mean([x["sec"] for x in unc])) if unc else math.nan,
            "changed_frac": float(ch.mean()),
            "changed_perm_frac": float(np.mean([x["changed_perm"] for x in cond]) / b),
            "p_none": float(np.mean(ch.sum(1) == 0)),
            "p_two_plus": float(np.mean(ch.sum(1) >= 2)),
            "first_tree_changed": float(ch[:, 0].mean()),
            "last_tree_changed": float(ch[:, -1].mean()),
            "root_changed_frac": float(np.mean([x["root_changed"] for x in cond])),
            "selected_ref": float(np.mean([x["selected_ref"] for x in cond])),
            "resample": float(np.mean([x["resample"] for x in cond])),
            "min_ess": float(np.mean([x["min_ess"] for x in cond])),
            "final_ess": float(np.mean([x["final_ess"] for x in cond])),
            "disp": float(np.nanmean([x["disp"] for x in cond])),
            "cond_sec": float(np.mean([x["sec"] for x in cond])),
            "setup_sec": meta["setup_sec"],
        })
    df = pd.DataFrame(recs)
    if df.empty:
        print("no finished runs")
        return
    table = df.groupby(["dataset", "b", "method"]).agg(
        snapshots=("snapshot", "size"), **{c: (c, "mean") for c in df.columns
                                           if c not in ("dataset", "b", "method", "snapshot")})
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(table.round(3).T)
    df.to_csv(Path(args.out) / "gp_block_fixed_snapshots.csv", index=False)
    table.to_csv(Path(args.out) / "gp_block_fixed_summary.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--dataset", required=True, choices=["friedman", "concrete"])
    run.add_argument("--block-size", type=int, required=True)
    run.add_argument("--snapshots", default="0-19")
    run.add_argument("--methods", default=",".join(METHODS))
    run.add_argument("--burn", type=int, default=2000)
    run.add_argument("--uncond", type=int, default=100)
    run.add_argument("--warmup", type=int, default=100)
    run.add_argument("--retained", type=int, default=200)
    run.add_argument("--out", required=True)
    run.add_argument("--overwrite", action="store_true")
    summ = sub.add_parser("summarize")
    summ.add_argument("--out", required=True)
    summ.add_argument("--warmup", type=int, default=100)
    args = ap.parse_args()
    if args.cmd == "summarize":
        summarize(args)
        return
    args.methods = [m for m in args.methods.split(",") if m]
    for m in args.methods:
        if m not in METHODS:
            ap.error(f"unknown method {m}")
    X, y = training_split(args.dataset)
    for k in parse_ids(args.snapshots):
        run_snapshot(args, X, y, k)


if __name__ == "__main__":
    main()
