#!/bin/sh
# Runs the whole experiment chain of simulator v3.1 in order. Resumable: a stage that finished writes marks/<stage>.done
# and is skipped on the next invocation; within a stage, finished jobs are skipped (experiments.run_jobs).
# Prerequisites: the frozen decision-cost model results/cost_model.json (measure_costs.py, then measure_k.py).
# Fails fast: the first failing stage stops the chain, and marks/ALL.done is written only after every stage succeeded.
set -eu
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
mkdir -p marks logs results
[ -f results/cost_model.json ] || { echo "ERROR: results/cost_model.json is missing (run measure_costs.py and measure_k.py)" >&2; exit 1; }
$PY -c "import json; c = json.load(open('results/cost_model.json')); assert '_K_ratio' in c and '_S_ratio' in c" \
    || { echo "ERROR: cost model lacks K/S ratios (run measure_k.py)" >&2; exit 1; }
$PY -c "import json; c = json.load(open('results/cost_model.json')); assert '8192' in c['_K_ratio']['Risk-cache'] and '128' in c['_K_ratio']['QACA']" \
    || { echo "ERROR: cost model lacks the release-3.1.3 K ratios (run measure_k2.py)" >&2; exit 1; }
$PY -c "import numpy, scipy, pandas, matplotlib" || { echo "ERROR: missing Python dependencies (requirements-lock.txt)" >&2; exit 1; }
rm -f marks/ALL.done

step() {
    name=$1; shift
    [ -f "marks/$name.done" ] && return 0
    echo "[$(date '+%F %T')] $name: start"
    if "$@" > "logs/$name.log" 2>&1; then
        touch "marks/$name.done"; echo "[$(date '+%F %T')] $name: done"
    else
        echo "[$(date '+%F %T')] $name: FAILED, see logs/$name.log" >&2; exit 1
    fi
}

step tests        $PY -m pytest -q tests
step val_primary  $PY validate3.py primary
step sel_primary  $PY select3.py primary
step val_stale    $PY validate3.py stale
step sel_stale    $PY select3.py stale
step main         $PY test3.py main
step sweep        $PY test3.py sweep
step plan         $PY test3.py plan
step confirm      $PY test3.py confirm
step audit        $PY audit3.py
step ablation     $PY test3.py ablation
step design       $PY test3.py design
step ks           $PY test3.py ks
step robust       $PY test3.py robust
step scale        $PY test3.py scale
step kcpu         $PY test3.py kcpu
step robust_stale $PY test3.py robust_stale
step fail         $PY test3.py fail
step tune2        $PY test3.py tune2
step plan2        $PY test3.py plan2
step confirm2     $PY test3.py confirm2
step an_confirm2  $PY an_confirm2.py
step prune        $PY prune.py
touch marks/ALL.done
echo "[$(date '+%F %T')] all stages done"
