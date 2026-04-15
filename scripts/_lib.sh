#!/usr/bin/env bash
# Shared helpers for phase scripts.
# Provides:
#   run_logged <label> <cmd...>  — tees stdout+stderr to logs/runs/<label>_<ts>.log
#   tick                         — increments and prints [i/N] counter (set TOTAL first)
#
# Usage:
#   source scripts/_lib.sh
#   TOTAL=30
#   run_logged "modern_qwen25_7b_rationale_s42" python -m outperform.training.train_decoder ...

set -o pipefail

LOG_ROOT="${LOG_ROOT:-logs/runs}"
mkdir -p "$LOG_ROOT"

# Counter state
TOTAL="${TOTAL:-0}"
I="${I:-0}"
T0="${T0:-$(date +%s)}"

_timestamp() {
  date +"%Y%m%d-%H%M%S"
}

_hms() {
  local s=$1
  printf '%dh%02dm%02ds' $((s / 3600)) $(((s % 3600) / 60)) $((s % 60))
}

tick() {
  I=$((I + 1))
  local now elapsed remaining_est
  now=$(date +%s)
  elapsed=$((now - T0))
  if [[ $I -gt 1 && $TOTAL -gt 0 ]]; then
    remaining_est=$(( elapsed * (TOTAL - I + 1) / (I - 1) ))
    printf '\n=== [%d/%d] elapsed=%s eta=%s ===\n' "$I" "$TOTAL" "$(_hms $elapsed)" "$(_hms $remaining_est)"
  else
    printf '\n=== [%d/%d] elapsed=%s ===\n' "$I" "$TOTAL" "$(_hms $elapsed)"
  fi
}

run_logged() {
  local label=$1
  shift
  local log="$LOG_ROOT/${label}_$(_timestamp).log"
  printf '[%s] → %s\n' "$(date '+%H:%M:%S')" "$log"
  # tee preserves exit status via pipefail (set above)
  "$@" 2>&1 | tee "$log"
  return $?
}

# If a run has already produced test_metrics.json, skip it.
already_done() {
  local out_dir=$1
  [[ -f "$out_dir/test_metrics.json" ]]
}
