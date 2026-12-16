# QACA simulator v3.1 — supplementary archive

Simulator v3.1 (archive release 3.1.3: adds the second, prospectively planned confirmation; simulation code unchanged since 3.1.1), tests, experiment drivers, analysis scripts and all outputs for the manuscript
"Cost-Aware Selective Telemetry for Deadline-Constrained Edge–Cloud Task Assignment" (submission version).

## Release 3.1.3: second confirmation against a tuned high-K no-query estimator

* `measure_k2.py` (with `measure_k_core.py`, copied verbatim from `measure_k.py`) adds measured decision-cost ratios
  for Risk-cache at K = 4096 and 8192 and QACA at K = 128 to `results/cost_model.json`; existing entries are unchanged.
* `test3.py tune2`: Risk-cache K ∈ {512, 1024, 2048, 4096, 8192} and QACA K ∈ {32, 64, 128} × η ∈ {0.7, 1.0, 1.5,
  2.0, 3.0} at P = 1 s and 2 s on fresh tuning seeds 7001–7020 → `results/tune2.csv`.
* `test3.py plan2`: per method and period, the lowest mean tuning DMR among settings with mean total dispatcher
  utilization ≤ 0.25 (ties within 0.1 pp → lower utilization); sample size from the pilot (`results/kcpu.csv`) for
  80% power at the Holm worst-case level → `results/confirm_plan_v2.json` and its `.sha256`, logged in
  `results/plan_log.txt` before any confirmation seed is run. Written once; it refuses to overwrite.
* `test3.py confirm2`: verifies the plan hash, then runs the tuned methods (and Risk-cache K = 32 as reference) on
  seeds 8001–8370 → `results/confirm2.csv`. `an_confirm2.py` analyses it exactly as declared →
  `results/summaries/confirm2*.csv`, `confirm2.json`.
* Runner fix: in release 3.1.2, `run_jobs` duplicated its first batch of 10 rows when a stage CSV was written for the
  first time (the buffer was not cleared). Only `tune2.csv` was affected; its 10 exact duplicates were removed before
  the plan was written (`results/NOTE_tune2_duplicates.txt`), and a test guards against it.

## What changed from v3.0 (manuscript v5)

* QACA values a hypothetical reply with the estimator it runs after a real reply (aged residual stratum at the reply's
  age on receipt, the task's own uniforms); v3.0 used a separate fresh-observation pool for the hypothetical posterior.
* Lookahead epochs: planning epoch t, send epoch t_s = t + c_cand·|Q|, dispatch epochs t_s + c_choose and
  t_s + r_j + c_choose; hypothetical replies are sampled at t_s + r_j/2. The screen and the queue term of the price are
  frozen at t.
* Decision cost scales with K and S (measured ratios, `measure_k.py`); v3.0 charged the K = 32, S = 8 cost everywhere.
* The miss probability uses the deadline-test indicator directly; BLAS thread variables are enforced (not setdefault).
* Experiment runner: upsert by job key (no duplicate rows under `--force`), per-stage manifests, scenario-configuration
  digests, `sim_version` and `cfg_digest` columns. Driver: script-relative, fail-fast, `ALL.done` only after success.
* Baseline code paths are unchanged (bit-identical outputs on stale seed 1001 for every baseline), so baseline rows of
  v3.0 were kept; `migrate_v31.py` removed the QACA-family rows and the K ≠ 32 or S ≠ 8 rows, which were rerun.
  The v3.0 CSVs are kept in `results/v30_superseded/` for reference only; the analysis does not use them.

## Contents

| Path | What it is |
|---|---|
| `qaca_sim.py` | Simulator: world, telemetry, bookkeeping, residual library, all policies, `run()`, `calibrate()`, `cost_for()` |
| `experiments.py` | Seeds, scenarios, frozen-setting loader, resumable job runner with upsert and manifests |
| `measure_costs.py`, `measure_k.py` | Decision-cost model (linear in M) and its K and S ratios → `results/cost_model.json` |
| `validate3.py`, `select3.py` | Validation grids and the selection rule → `results/frozen_{primary,stale}.json` |
| `test3.py` | Stages: `main sweep plan confirm design robust ablation ks scale kcpu robust_stale fail tune2 plan2 confirm2` |
| `an_confirm2.py` | Analysis of the second confirmation as declared in `results/confirm_plan_v2.json` |
| `measure_k2.py`, `measure_k_core.py` | Release 3.1.3 decision-cost ratios for the new K values |
| `audit3.py` | Screening audit on frozen decision states, frozen and operational modes |
| `an_common.py`, `an3.py` | Analysis with input preflight; tables and figures of Section 6 → `results/summaries/`, `results/figures/` |
| `gen_tables_v3.py` | Renders the manuscript tables; refuses summaries older than their inputs |
| `driver3.sh` | Whole chain in order; resumable (`marks/`, `logs/`) |
| `migrate_v31.py`, `prune.py` | One-time v3.0 → v3.1 migration; removal of rows no manifest lists |
| `smoke.py`, `smoke_expected.json` | Two-minute smoke run with expected deterministic metrics |
| `tests/test_qaca.py` | 20 automated tests (`python -m pytest -q tests`, about 6 s) |
| `xversion_check.py`, `qaca_sim_v30_reference.py` | Cross-version check of the reused baseline code paths; the v3.0 simulator, kept only for this check |
| `results/*.csv` | One row per run (policy × seed × setting); key columns listed in `experiments.KEYS` |
| `results/manifest/*.json` | For each stage invocation: its CSV, the job keys it is responsible for, its raw logs |
| `results/raw/*.npz` | Compressed logs of the main and confirmation runs of Risk-cache, QACA (and QACA-full in main) |
| `results/confirm_plan_v31.json` (+ `.sha256`), `results/plan_log.txt` | Confirmation plan, its hash, and the logged order of events |
| `requirements-lock.txt`, `SHA256SUMS` | Environment lock and checksums of every file |

## Environment

Linux x86-64, Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, pandas, matplotlib, threadpoolctl (exact versions in
`requirements-lock.txt`). Other platforms are untested. The simulator sets the BLAS thread variables to 1 before NumPy is
imported, overriding preexisting values.

    pip install -r requirements-lock.txt
    python -m pytest -q tests
    python smoke.py          # one seed, two policies; prints metrics and compares with smoke_expected.json

## Reproducing the results

The decision-cost model (`results/cost_model.json`) is hardware-specific. Keep the archived file to reproduce the
reported numbers exactly; re-measuring it (`measure_costs.py`, then `measure_k.py`) models your hardware instead.

Clean reproduction with the frozen cost model (about 13–17 h on two cores):

    mkdir clean && cp -r *.py *.sh tests clean/ && mkdir -p clean/results && cp results/cost_model.json clean/results/
    cd clean && sh driver3.sh && python an3.py && python gen_tables_v3.py

`driver3.sh` works from any directory, stops at the first failing stage, and writes `marks/ALL.done` only after every
stage succeeded. Rerunning a single stage: `python test3.py <stage>` (finished jobs are skipped);
`--force` reruns all its jobs and `--force-policy=A,B` the jobs of those policies, replacing their rows in place.
`an3.py` stops with an error if a CSV lacks any job its manifests list, has duplicate keys, has QACA-family rows not
produced by v3.1, has a row whose `cfg_digest` differs from the digest its manifest records for that job, or lacks a
listed raw log. A row without a `cfg_digest` is accepted only if it is listed in `results/legacy_rows_v30.json`: the
2,200 baseline rows reused from v3.0, frozen by `make_legacy.py` at release 3.1.2 (non-QACA policies, no `sim_version`).
Any other row without a digest, including any newly generated row and any QACA-family row, stops the analysis. The
legacy rows are covered by the replay and cross-version checks below. The preflight checks membership, digests and the existence of raw logs, not the content of raw files.

### Recovery and provenance

* Run the chain in a clean copy (command above), not over the archive: the archive already holds the confirmation
  plan, which `test3.py plan` writes once and refuses to overwrite once confirmation results exist.
* A stage that finished is skipped through its marker `marks/<stage>.done`. To redo a stage, delete its marker and run
  `python test3.py <stage> --force` (all jobs) or `--force-policy=A,B` (those policies); rows are replaced by key.
* A job whose raw log is missing is rerun automatically, even if its CSV row exists, and its row is replaced.
* `python <stage script> <args> --manifest-only` rewrites a stage's manifest (job keys, configuration digests, raw
  files) from the job definitions without running anything.
* Each `run_jobs` call in one invocation must use its own manifest label; a repeated label stops the run. Across
  invocations, a label stays bound to its stage CSV and job set: reusing it for another CSV always stops the run, and
  reusing it with a changed job set stops the run unless `--replace-manifest` is given (for a deliberate change of a
  stage definition). Rerunning a stage with an unchanged job set is allowed. (In v3.1 as
  first released, `validate3.py` reused one label, so the beta-grid manifest was overwritten and `prune.py` moved the
  30 beta-grid rows out of `validation.csv`; they were restored, see `results/v30_superseded/NOTE_restored_beta_rows.txt`.
  No reported result depended on them: beta had been selected before the move.)
* `python xversion_check.py qaca_sim_v30_reference.py` reruns nine baseline policies on two seeds in seven scenario types under
  simulator v3.0 and v3.1 and compares every outcome metric exactly (`results/xversion_check.json`).
* `python replay_legacy.py` rebuilds, from the stage definitions, the lowest-seed job of every stratum (stage CSV,
  scenario, policy, tag) of the 2,200 legacy rows, 103 strata in all, including Always-refresh, the large scenario and
  the scaling runs, reruns it with the current simulator and compares every scalar outcome with the archived row
  (`results/replay_legacy.json`; measured CPU timings excluded; nothing is written to the stage CSVs or raw logs).
  Within a stratum the other seeds and, in the sweeps, the other parameter values are not replayed.

### Warnings

With Python 3.12–3.13 and pandas 2.x, pytest may print two kinds of warning, neither a test failure: a
`DeprecationWarning` that `fork()` is used in a multi-threaded process (the runner relies on fork to share the
calibrated residual libraries with its two workers; BLAS threads are pinned to one), and a pandas `FutureWarning` about
concatenating batches with all-NA columns, which release 3.1.2 suppresses at the single site where it occurs because it
does not change the CSV output. With the library versions used for the reported runs, the tests print no warning.

## Raw log schema (`results/raw/<tag>_<scenario>_<policy>_<seed>.npz`)

`tasks` (one row per task, all tasks including warm-up and drain): 0 task index; 1 arrival time a (s); 2 deadline D (s);
3 dispatch time (s); 4 completion time (s); 5 chosen node; 6 deadline miss (completion > D + 1e-12 s); 7 query issued;
8 wait in the dispatcher queue (s); 9 query wait (s); 10 measured Python decision time (ns); 11 measured-cohort flag
(arrival in the measurement window); 12 candidates removed by the screen; 13 max Û; 14 max Ĝ; 15 max price ratio;
16 predicted miss probability of the chosen node; 17 planning time (ns); 18 choice time (ns); 19 lookahead candidates.
`bounds` (QACA): one row per evaluated candidate, (Ĝ, Û). `cf`: one row per task, [task index, chosen node,
query issued, predicted miss probability of every node (M values), true miss had the task been dispatched to each node at
the same instant (M values)].

Two kinds of metric are in the CSVs. Task-cohort metrics are computed from the tasks that arrived in the measurement
window (column 11 = 1): `N`, `DMR`, response-time mean and quantiles, `query_rate`, `queue_wait_ms`, `query_wait_ms`,
`mean_loss`, `screen_rate`, the decision-time statistics and `cohort_query_bytes_per_task`. Window metrics are event or
interval measures over the measurement window and include work of tasks outside the cohort: `bytes_per_task`,
`query_bytes_per_task` and `periodic_bytes_per_task` (all messages sent in the window, divided by the cohort size N),
and `sched_util`, `compute_util` and `reserved_occ` (busy time integrated exactly over the window).

## Notes

* Seeds: calibration 101–103, validation 401–405, test 1001–1030, confirmation 6001–6030 (v3.0: 3001–3030),
  audit 5001–5006, cost measurement 901–903.
* Results are deterministic given the cost model; measured Python timings are logged but simulated time uses the model.
* Synthetic workloads only; no personal data.
