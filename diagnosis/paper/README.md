# Paper analysis

One script per part of the paper, each named for the paper section it was
written for (Section 4 diagnoses Default, Section 7 compares the four
samplers). A script whose output also appears in the other section keeps the
name of the first one it was written for; the last column lists every place.
Every configured dataset uses runs `000` through `004`.

| Script | Produces | Where it lands |
|---|---|---|
| `section4_default.py` | Default-only diagnosis figure and tables | `fig:default-diagnostic` (4.1) |
| `section4_long_budget.py` | two-budget R-hat table, long-chain projection figures | `tab:rhat-budgets`, `fig:long-chains` (4.2), `fig:appendix-long-*` |
| `section4_scaling.py` | sample-size and noise sweep | `fig:scaling` (4.3), size and noise appendix |
| `section4_coverage_replicates.py` | frequentist coverage, RMSE and CRPS of the latent $f$ over 100 independent Friedman training sets, at production length and at equal wall time (`coverage_replicates_*.csv`, `coverage_replicates_inputs.png`) | 4.4 and 7.3 text, `tab:coverage-replicates`, `tab:coverage-equal-time`, `fig:coverage-replicates` |
| `section4_kappa.py` | size and noise scale $\kappa=n/(1-R^2)$ against Default R-hat over the paper, sweep and controlled settings (`kappa_*.csv`) | 4.3 text, `tab:kappa`, `tab:kappa-spearman`, `tab:kappa-controlled` |
| `section4_worst_input.py` | per-chain densities of latent $f$ and of $f+\sigma\varepsilon$ at the input with the largest pointwise R-hat, one row per record or method | 4.4 Friedman figure, 7.3 sampler figure, appendix overview |
| `section7_methods.py` | four-method factorial tables and projection figures | `tab:rhat-ablation`, `tab:joint-ablation`, `tab:prediction-ablation`, `fig:worst-direction-full` (7.2), `tab:appendix-all-methods` |
| `section7_equal_time.py` | equal-wall-time curves and the pooled-estimator baseline | `tab:production-cost`, `tab:equal-time`, `fig:equal-time` (7.5) |
| `section7_costs.py` | pooling, decomposition, coverage, ESS; scalar-quantity diagnostics | `tab:default-coverage` (4.4), `tab:coverage` (7.3), ESS, chain-choice and scalar appendix tables |
| `section7_feature_use.py` | split-use shares, inclusion probabilities and their chain agreement (`feature_use_*.csv`) | 4.4 and 7.4 text, `tab:feature-use`, `tab:feature-use-active` |
| `section7_swap_rates.py` | adjacent-pair swap acceptance of both PT arms (`swap_rates_*.csv`) | 6 text, `tab:swap-rates` |
| `section7_accept_counts.py` | accepted tree moves per iteration of Default and MTMH, by move type and iteration window, with rank correlations to R-hat (`accept_counts_*.csv`, `figures/accept_counts/`); needs `--record-accept-counts` runs | 7.2 text, `notes/accept_counts.tex` |
| `section7_inclusion_figure.py` | per-chain inclusion probabilities of every predictor for one DART run | `fig:inclusion-default` (4.4), `fig:inclusion` (7.4) |
| `long_tail_tables.py` | long and contiguous-tail Default records scored as methods (`*_tail_as_method_*.csv`) | `long`/`tail` columns of the Section 4 and 7 tables, tail rows of the appendix tables |
| `long_tail_note.py` | contiguous-tail comparison | supporting figures and CSVs for the outline's tail analysis |
| `core.py` | shared loading, pointwise R-hat, between/within directions | imported, not run |
| `section4_chain_graph.py` | pairwise prediction R-hat, input graphs, panel intersection/union, pass-fraction heatmaps (`chain_*` tables and `figures/chain_graph/`) | local diagnostic extension; not yet included in the manuscript |

Three scripts take a subcommand as their first argument. Omitting it runs the
first one, so existing invocations still work.

## Run from the repository root

```powershell
.\.venv\Scripts\python.exe diagnosis\paper\section4_default.py
.\.venv\Scripts\python.exe diagnosis\paper\section4_long_budget.py table
.\.venv\Scripts\python.exe diagnosis\paper\section4_long_budget.py figures
.\.venv\Scripts\python.exe diagnosis\paper\section4_scaling.py
.\.venv\Scripts\python.exe diagnosis\paper\section4_kappa.py
.\.venv\Scripts\python.exe diagnosis\paper\section4_coverage_replicates.py
.\.venv\Scripts\python.exe diagnosis\paper\section7_swap_rates.py
.\.venv\Scripts\python.exe diagnosis\paper\section7_methods.py
.\.venv\Scripts\python.exe diagnosis\paper\section7_accept_counts.py
.\.venv\Scripts\python.exe diagnosis\paper\section7_costs.py costs --long
.\.venv\Scripts\python.exe diagnosis\paper\section7_costs.py scalar
.\.venv\Scripts\python.exe diagnosis\paper\long_tail_tables.py
.\.venv\Scripts\python.exe diagnosis\paper\section7_equal_time.py curves
.\.venv\Scripts\python.exe diagnosis\paper\section7_equal_time.py baselines
.\.venv\Scripts\python.exe diagnosis\paper\section7_feature_use.py
.\.venv\Scripts\python.exe diagnosis\paper\section7_inclusion_figure.py
.\.venv\Scripts\python.exe diagnosis\paper\section4_worst_input.py --datasets fixed100_Friedman --records default default_long --suffix _long
.\.venv\Scripts\python.exe diagnosis\paper\section4_worst_input.py --datasets fixed100_Friedman --records default mtmh default_pt mtmh_pt --suffix _methods
.\.venv\Scripts\python.exe diagnosis\paper\section4_worst_input.py --overview --suffix _default
.\.venv\Scripts\python.exe diagnosis\paper\section4_worst_input.py --overview --records mtmh_pt --suffix _mtmh_pt
```


Every script accepts `--help`.

Pairwise chain agreement, using every available dataset, run and one of the six
paper records in the main store:

```powershell
.\.venv\Scripts\python.exe diagnosis\paper\section4_chain_graph.py --workers 4
.\.venv\Scripts\python.exe diagnosis\paper\test_chain_graph.py
```

The chain-graph script limits the process tree to at most four logical CPUs and
each numerical library to one thread per worker. It removes the first 3,000
stored draws, as in the existing long/tail analyses. Every pair is rank-normalized
separately using ArviZ's `method="rank"`. Default boundaries are 1.01 for agreement
and 1.10 for severe disagreement. Being below 1.10 does not establish agreement
at 1.01; every boundary uses a strict inequality. Raw pair/input values, per-input graphs and panel summaries are
saved, with source metadata in `chain_graph_manifest.json` and a readable summary
in `chain_graph_report.md`. Each run's figures compare all methods at the same
input selected by production Default; full-panel heatmaps accompany this display.
Per-record caches include the Default source used to choose that input.
Use `--no-figures` to save only tables, `--datasets`/`--runs` for a subset, or
`--no-cache` to recompute the numerical results.

`chain_graph_method_summary.csv` aggregates the standard-BART settings; the DART
extension is summarized separately in `chain_graph_dart_summary.csv`. The raw
and dataset-level tables retain every available setting. The full study has
21 standard-BART settings and three DART settings, with five runs each.

Graph `n_groups` counts non-singleton connected components; `n_components`
includes isolated chains. Non-clique components are flagged because a path
between chains does not imply that every pair passes. These are prediction-space
agreement summaries, not posterior mode counts or weights.

## Caching

`section7_methods.py`, `section7_costs.py costs`, `section7_costs.py scalar`,
`long_tail_tables.py` and `section7_feature_use.py` keep one result per (dataset, run, method) under `diagnosis/paper/cache/<script>/`
(ignored by git). An entry is reused while the analysis settings, the script's
`CACHE_VERSION` and the size and mtime of every store file it reads (that
method's preds and sigmas, the run's indices and test targets) are unchanged.
Adding a dataset or replacing one method's draws therefore recomputes only those
entries, and the tables are rebuilt from the cache in seconds. A figure is
redrawn only when one of its inputs was recomputed or the file is missing.

Bump `CACHE_VERSION` in a script whenever its per-method calculation changes;
`--no-cache` recomputes everything and rewrites the entries. The
`section4_long_budget.py table` cache (`tables/budget_comparison_cache.csv`)
checks the same input signature per run.

## Notes on individual parts

`section4_long_budget.py figures` reads the table that `... table` writes, so
run the table first after any change to the stored draws.

`section4_scaling.py --figure-only` redraws from the stored table without
rescoring the draws.

`section7_costs.py costs --long --reuse-ess` reuses ESS from a cache entry with
matching analysis settings and input-file signatures, and recalculates variance, MSE, agreement
and wall-time summaries. Without the flag it recomputes ESS as well. Both the
finite-mixture variance and MSE identities are asserted on every run.

`section7_costs.py scalar` diagnoses the latent prediction averaged over the 100
fixed inputs and the outcome-scale noise variance, across runs 0--4 and all four
arms plus long Default. It writes run-level and chain-level CSVs, a summary, and
full run-0 traces with the warm-up boundary. R-hat is computed jointly from the
four chains, so the chain-level CSV carries ESS only.

`long_tail_tables.py` scores three Default records with the section7_methods and section7_costs
definitions: production `default`, the stride-1,000 `default_long` record and
the contiguous `default_long_tail` record of the final 10,000 iterations. Each
keeps 7,000 draws per chain after the 3,000-draw warm-up. Standard-BART settings
go to `long_tail_as_method_*`, DART settings to `dart_tail_as_method_*`; the
latent-f containment columns are filled on the four generated designs only.

`section7_feature_use.py` reads `vars_histogram`, the per-draw split counts per
predictor summed over all trees, for the four methods and both long-Default
records. Split-use shares and inclusion indicators follow the package's
`feature_inclusion_frequency(normalize='per_draw')` and
`feature_inclusion_probability`. DART selection weights are the conditional
posterior means `(a/d + c_v)/(a + sum c)` with `a = 1`, computed from the same
counts.

`section7_equal_time.py baselines` uses run 0 and production wall time only.
Each single-chain estimator gets the full budget and its four stored chains are
repeated realizations for scoring; four **sequential** pooled Default chains
divide that budget equally.

## Effective sample size

The appendix reports single-chain and joint four-chain bulk ESS. The former
averages separate chain estimates and divides by `S`; the latter uses all
chains jointly and divides by `C*S`.
The main text uses a few relative bulk ESS values to describe dependence in
the terminal-window versus long-span comparison.

## Metric conventions

- Primary agreement summaries are the median and 90th percentile of pointwise
  rank-normalized split/folded R-hat. The centroid separation ratio `R_B/W`
  supports these results.
- Raw prediction variance uses `core.prediction_variance_terms` throughout:
  population denominators `S` and `C` give pointwise pooled variance `W + B`.
  Sweeps, terminal windows and finite-mixture consequences use this definition.
  Projection covariance matrices and the transformed R-hat variance terms have
  their separately stated definitions.
- Method RMSE is the square root of mean chain MSE within each run. Pooled
  RMSE scores the combined posterior-mean estimate. Setting-level tables average
  the five run scores. Electronic tables retain mean chain-wise RMSE separately.
- Relative RMSE uses the training-mean reference score; relative CRPS uses the
  training climatology. CRPS scores observation-predictive draws on outcome scale.

## Shared code

`core.py` holds the pieces every section needs, including the cross-fitted
between/within eigenproblem behind all the projection figures. That function was
previously duplicated verbatim in the section 4 and section 7 scripts, so the
maths behind `fig:default-diagnostic` and `fig:worst-direction-full` could drift
apart silently. There is now one
copy.
