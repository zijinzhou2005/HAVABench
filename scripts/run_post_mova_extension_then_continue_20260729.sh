#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MOVA_RUN="${MOVA_RUN:-outputs/frozen_subset_routes_20260729/20260729_mova_frozen80}"
WAN_RUN="${WAN_RUN:-outputs/frozen_subset_routes_20260729/20260729_wan27_frozen80}"
SEEDANCE_RUN="${SEEDANCE_RUN:-outputs/frozen_subset_routes_20260729/20260729_seedance20_frozen80}"
SEEDANCE_MEDIA_ROOT="${SEEDANCE_MEDIA_ROOT:-outputs/closed_api_generation_20260728/model_specific80/seedance20_standard}"

CONTINUE_MOVA_FULL=0 \
MOVA_RUN="$MOVA_RUN" \
RUN_ROOT="$WAN_RUN" \
bash scripts/run_wan_frozen80_after_mova_20260729.sh

seedance_count="$(
  find "$SEEDANCE_MEDIA_ROOT" -type f -name '*.mp4' -size +1024c | wc -l
)"
if [[ "$seedance_count" == "80" ]]; then
  "$ROOT/.venv-qwen35-20260728/bin/python" \
    agents/code/build_closed80_eval_inputs_20260728.py \
    --models seedance20_standard

  CONTINUE_MOVA_FULL=0 \
  MOVA_RUN="$WAN_RUN" \
  MODEL=seedance20_standard \
  MODEL_LABEL="Seedance 2.0" \
  INPUT_ROOT=outputs/closed_api_evaluation_20260728/model_specific80_inputs/seedance20_standard \
  RUN_STAMP=20260729_seedance20_frozen80 \
  RUN_ROOT="$SEEDANCE_RUN" \
  PAPER_REQUIRE="mova wan27 seedance20_standard" \
  bash scripts/run_wan_frozen80_after_mova_20260729.sh
  touch "$SEEDANCE_RUN/INCLUDED_BEFORE_MOVA_CONTINUATION"
else
  mkdir -p "$SEEDANCE_RUN"
  printf '%s\n' "$seedance_count" >"$SEEDANCE_RUN/DEFERRED_MEDIA_COUNT"
  touch "$SEEDANCE_RUN/DEFERRED_BEFORE_MOVA_CONTINUATION"
fi

bash scripts/start_mova_full1328_continuation_remote.sh
touch "$WAN_RUN/MOVA_FULL1328_CONTINUATION_STARTED"
