#!/bin/bash
# Rerun the project, one job at a time, each under a memory watchdog (default 6000 MB, LIMIT_MB to change).
#
#   scripts/run_all.sh prep      # data: BC3 download, audit, raw files, rendering, splits (needs Hafiz's drive;
#                                # the steps were run one by one in this order, never as one batch)
#   scripts/run_all.sh models    # every model run in results/runs.csv (hours on an RTX 4050)
#   scripts/run_all.sh reports   # every results/*.md from runs.csv and saved predictions (minutes)
#   scripts/run_all.sh all       # models, then reports
#
# DRY_RUN=1 prints the commands instead of running them. Logs go to results/private/logs/ (git-ignored).
# New model runs are appended to results/runs.csv; the reports read the latest runs per experiment, model and seed.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"
PY=.venv/bin/python
LOGS=results/private/logs; mkdir -p "$LOGS"
SEEDS="0 1 2"

run() {  # run <log name> <module> [args...]
  local log=$1; shift
  if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "python -m $*"; return; fi
  echo "== $log: python -m $*"
  scripts/watchdog_run.sh "$PY" -m "$@" > "$LOGS/$log.log" 2>&1 || { echo "FAILED: see $LOGS/$log.log"; exit 1; }
  tail -n 1 "$LOGS/$log.log"
}

prep() {
  # Needs: the Kaggle CLI (BC3 is public), Hafiz's external drive mounted read-only with the raw DMR .txt files
  # (raw_root in configs/local.yaml, git-ignored), and internet for DMR-IR (no licence: it stays in data/, never published).
  if [[ "${DRY_RUN:-0}" != 1 ]]; then kaggle datasets download hyzentech/bc3dataset -p data/ --unzip; fi
  run manifest   src.manifest
  run audit      src.audit
  run raw_index  src.raw_index
  run split_v2   src.split
  run raw_copy   src.render copy
  # DMR-IR grids for the BC3 patients without .txt files (44 patients in Dec 2026; see docs/data_audit.md):
  # set DMRIR_PATIENTS="1 5 6 ..." to fetch them, otherwise the cached data/dmrir/ is used.
  if [[ -n "${DMRIR_PATIENTS:-}" ]]; then run dmrir_fetch src.dmrir fetch --patients $DMRIR_PATIENTS; fi
  run dmrir      src.dmrir match
  run overlap    src.render overlap
  run scale      src.render scale
  run render     src.render render
  run checks     src.render checks
  run raw_report src.raw_report
  run v3_render  src.v3 render
  run v3_split   src.v3 split
  run v4_split   src.v3 split4
  run dmrir_pats src.period_check dmrir
}

models() {
  # Phase 2: the 2024 method on the original BC3 folders (3 classes, proxy labels)
  run xgb_features src.xgb features
  for b in resnet50 vgg16; do for s in $SEEDS; do run "xgb_${b}_$s" src.xgb train --backbones $b --seeds $s; done; done
  # Phase 3: Healthy vs Sick on v2, v3 (main, second result) and v4 (main result)
  for c in binary binary_v3 binary_v4; do
    run "${c}_stats" src.binary stats --config $c
    for s in $SEEDS; do run "${c}_b0_$s" src.binary b0 --config $c --seed $s; done
    for s in $SEEDS; do run "${c}_b1b2_$s" src.train --config $c --seed $s; done
    run "${c}_probe" src.period_check probe --config $c
    run "${c}_cv"    src.period_check cv --config $c
  done
  # Phase 4: 3 classes on proxy labels (v3 split)
  for s in $SEEDS; do run "proxy3_$s" src.train --config proxy3 --seed $s; done
}

reports() {
  run rep_reproduce src.xgb report
  for c in binary binary_v3 binary_v4; do
    run "rep_$c"        src.binary report --config $c
    run "rep_period_$c" src.period_check report --config $c
  done
  run proxy_lr src.proxy lr
  if [[ -d data/dmr_info ]]; then run info_parse src.dmr_info parse; run info_summary src.dmr_info summary; fi
  run rep_proxy3 src.proxy report
}

case "${1:-}" in
  prep) prep ;;
  models) models ;;
  reports) reports ;;
  all) models; reports ;;
  *) sed -n '2,11p' "$0"; exit 2 ;;
esac
