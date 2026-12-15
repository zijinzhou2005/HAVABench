#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# shellcheck source=runtime_dirs.sh
source "$ROOT/scripts/runtime_dirs.sh"

STAMP="${SUITE_STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
DRY_RUN="${DRY_RUN:-1}"
VIDEO_MODELS="${VIDEO_MODELS:-ltx23 magi nava ovi}"
SUITE_IDS="${SUITE_IDS-1}"
RUN_NAME_PREFIX="${RUN_NAME_PREFIX:-local_expert_aux_${STAMP}}"

RUN_AT1="${RUN_AT1:-1}"
RUN_A1="${RUN_A1:-1}"
RUN_AV1="${RUN_AV1:-1}"
RUN_AT2="${RUN_AT2:-1}"
RUN_A2_ACOUSTIC="${RUN_A2_ACOUSTIC:-1}"
RUN_A2_CLAP="${RUN_A2_CLAP:-1}"
RUN_AV2_ACTIVE="${RUN_AV2_ACTIVE:-1}"
RUN_AV2_ACTIVE_EXTERNAL="${RUN_AV2_ACTIVE_EXTERNAL:-1}"
RUN_AV2_ASR="${RUN_AV2_ASR:-1}"
RUN_AV2_DIARIZATION="${RUN_AV2_DIARIZATION:-1}"
RUN_AV2_VOICE_BINDING="${RUN_AV2_VOICE_BINDING:-1}"
RUN_AV3="${RUN_AV3:-1}"
RUN_AV3_EVENT_CLAP="${RUN_AV3_EVENT_CLAP:-1}"
RUN_AVT_OCR_UI="${RUN_AVT_OCR_UI:-1}"
RUN_AVT5_UI_SEMANTIC="${RUN_AVT5_UI_SEMANTIC:-1}"
REBUILD_SUMMARIES="${REBUILD_SUMMARIES:-1}"

AT1_IDS="${AT1_IDS-${SUITE_IDS}}"
AT1_APPLY_CLEAN_MEDIA="${AT1_APPLY_CLEAN_MEDIA:-0}"
AT1_RUN_ASR="${AT1_RUN_ASR:-1}"
AT1_ASR_DRY_RUN="${AT1_ASR_DRY_RUN:-${DRY_RUN}}"
EXPERT_IDS="${EXPERT_IDS-${SUITE_IDS}}"
A1_RUN_NISQA="${A1_RUN_NISQA:-0}"

run_cmd() {
  local label="$1"
  shift
  echo
  echo "[suite] ${label}"
  printf '[suite] command:'
  printf ' %q' "$@"
  echo
  if [[ "$DRY_RUN" == "1" || "$DRY_RUN" == "true" ]]; then
    return 0
  fi
  "$@"
}

run_python_summary() {
  local label="$1"
  shift
  run_cmd "$label" "$@"
}

echo "[suite] stamp=${STAMP} dry_run=${DRY_RUN} video_models=${VIDEO_MODELS} suite_ids=${SUITE_IDS:-ALL}"
echo "[suite] set DRY_RUN=0 to execute; set SUITE_IDS= for full selected metrics."

if [[ "$RUN_AT1" == "1" || "$RUN_AT1" == "true" ]]; then
  run_cmd "AT1 clean media + ASR evidence" \
    env \
      VIDEO_MODELS="$VIDEO_MODELS" \
      AT1_RUN_STAMP="${RUN_NAME_PREFIX}_at1" \
      AT1_IDS="$AT1_IDS" \
      APPLY_CLEAN_MEDIA="$AT1_APPLY_CLEAN_MEDIA" \
      RUN_ASR="$AT1_RUN_ASR" \
      ASR_DRY_RUN="$AT1_ASR_DRY_RUN" \
      bash scripts/run_at1_clean_evidence_pass.sh
fi

if [[ "$RUN_A1" == "1" || "$RUN_A1" == "true" ]]; then
  run_cmd "A1 speech quality expert" \
    env VIDEO_MODELS="$VIDEO_MODELS" IDS="$EXPERT_IDS" RUN_NAME="${RUN_NAME_PREFIX}_a1_quality" RUN_NISQA="$A1_RUN_NISQA" \
    bash scripts/run_a1_speech_quality_expert.sh
fi

if [[ "$RUN_AV1" == "1" || "$RUN_AV1" == "true" ]]; then
  run_cmd "AV1 lip-sync proxy plus optional external scorer" \
    env VIDEO_MODELS="$VIDEO_MODELS" IDS="$EXPERT_IDS" RUN_NAME="${RUN_NAME_PREFIX}_av1_lipsync" \
    bash scripts/run_av1_lipsync_expert.sh
fi

if [[ "$RUN_AT2" == "1" || "$RUN_AT2" == "true" ]]; then
  run_cmd "AT2 Whisper ASR intelligibility expert" \
    env VIDEO_MODELS="$VIDEO_MODELS" IDS="$EXPERT_IDS" RUN_NAME="${RUN_NAME_PREFIX}_at2_asr" \
    bash scripts/run_at2_asr_expert.sh
fi

if [[ "$RUN_A2_ACOUSTIC" == "1" || "$RUN_A2_ACOUSTIC" == "true" ]]; then
  run_cmd "A2 acoustic timbre proxy" \
    env VIDEO_MODELS="$VIDEO_MODELS" IDS="$EXPERT_IDS" RUN_NAME="${RUN_NAME_PREFIX}_a2_acoustic" \
    bash scripts/run_a2_timbre_acoustic_proxy_expert.sh
fi

if [[ "$RUN_A2_CLAP" == "1" || "$RUN_A2_CLAP" == "true" ]]; then
  run_cmd "A2 optional semantic CLAP route" \
    env VIDEO_MODELS="$VIDEO_MODELS" IDS="$EXPERT_IDS" RUN_NAME="${RUN_NAME_PREFIX}_a2_clap" \
    bash scripts/run_a2_timbre_semantic_clap_expert.sh
fi

if [[ "$RUN_AV2_ACTIVE" == "1" || "$RUN_AV2_ACTIVE" == "true" ]]; then
  run_cmd "AV2 active-speaker and weak turn-structure proxy" \
    env VIDEO_MODELS="$VIDEO_MODELS" IDS="$EXPERT_IDS" RUN_NAME="${RUN_NAME_PREFIX}_av2_active" \
    bash scripts/run_av2_active_speaker_proxy_expert.sh
fi

if [[ "$RUN_AV2_ACTIVE_EXTERNAL" == "1" || "$RUN_AV2_ACTIVE_EXTERNAL" == "true" ]]; then
  run_cmd "AV2 optional external active-speaker localization route" \
    env VIDEO_MODELS="$VIDEO_MODELS" IDS="$EXPERT_IDS" RUN_NAME="${RUN_NAME_PREFIX}_av2_active_external" \
    bash scripts/run_av2_active_speaker_external_expert.sh
fi

if [[ "$RUN_AV2_ASR" == "1" || "$RUN_AV2_ASR" == "true" ]]; then
  run_cmd "AV2 dialogue ASR proxy" \
    env VIDEO_MODELS="$VIDEO_MODELS" IDS="$EXPERT_IDS" RUN_NAME="${RUN_NAME_PREFIX}_av2_asr" \
    bash scripts/run_av2_dialogue_asr_expert.sh
fi

if [[ "$RUN_AV2_DIARIZATION" == "1" || "$RUN_AV2_DIARIZATION" == "true" ]]; then
  run_cmd "AV2 optional diarization route" \
    env VIDEO_MODELS="$VIDEO_MODELS" IDS="$EXPERT_IDS" RUN_NAME="${RUN_NAME_PREFIX}_av2_diarization" \
    bash scripts/run_av2_diarization_expert.sh
fi

if [[ "$RUN_AV2_VOICE_BINDING" == "1" || "$RUN_AV2_VOICE_BINDING" == "true" ]]; then
  run_cmd "AV2 optional external voice-person binding route" \
    env VIDEO_MODELS="$VIDEO_MODELS" IDS="$EXPERT_IDS" RUN_NAME="${RUN_NAME_PREFIX}_av2_voice_binding" \
    bash scripts/run_av2_voice_binding_expert.sh
fi

if [[ "$RUN_AV3" == "1" || "$RUN_AV3" == "true" ]]; then
  run_cmd "AV3 action-sync onset proxy" \
    env VIDEO_MODELS="$VIDEO_MODELS" IDS="$EXPERT_IDS" RUN_NAME="${RUN_NAME_PREFIX}_av3_action" \
    bash scripts/run_av3_action_sync_proxy_expert.sh
fi

if [[ "$RUN_AV3_EVENT_CLAP" == "1" || "$RUN_AV3_EVENT_CLAP" == "true" ]]; then
  run_cmd "AV3 optional semantic event CLAP route" \
    env VIDEO_MODELS="$VIDEO_MODELS" IDS="$EXPERT_IDS" RUN_NAME="${RUN_NAME_PREFIX}_av3_event_clap" \
    bash scripts/run_av3_semantic_event_clap_expert.sh
fi

if [[ "$RUN_AVT_OCR_UI" == "1" || "$RUN_AVT_OCR_UI" == "true" ]]; then
  run_cmd "AVT1/AVT5 OCR/UI expert routes" \
    env VIDEO_MODELS="$VIDEO_MODELS" IDS="$EXPERT_IDS" RUN_NAME="${RUN_NAME_PREFIX}_avt_ocr_ui" \
    bash scripts/run_visible_text_ocr_expert.sh
fi

if [[ "$RUN_AVT5_UI_SEMANTIC" == "1" || "$RUN_AVT5_UI_SEMANTIC" == "true" ]]; then
  run_cmd "AVT5 optional external semantic UI route" \
    env VIDEO_MODELS="$VIDEO_MODELS" IDS="$EXPERT_IDS" RUN_NAME="${RUN_NAME_PREFIX}_avt5_ui_semantic" \
    bash scripts/run_avt5_ui_semantic_expert.sh
fi

if [[ "$REBUILD_SUMMARIES" == "1" || "$REBUILD_SUMMARIES" == "true" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-${CONDA_PREFIX:+$CONDA_PREFIX/bin/python}}"
  PYTHON_BIN="${PYTHON_BIN:-python3}"
  if [[ ! -x "$PYTHON_BIN" ]]; then
    PYTHON_BIN="python3"
  fi
  run_python_summary "Rebuild A2 acoustic summary" "$PYTHON_BIN" agents/code/build_a2_timbre_acoustic_proxy_summary_20260614.py
  run_python_summary "Rebuild AV2 active/turn summary" "$PYTHON_BIN" agents/code/build_av2_turn_structure_proxy_summary_20260614.py
  run_python_summary "Rebuild AV2 dialogue ASR summary" "$PYTHON_BIN" agents/code/build_av2_dialogue_asr_summary_20260614.py
  run_python_summary "Rebuild AV3 action-sync summary" "$PYTHON_BIN" agents/code/build_av3_action_sync_proxy_summary_20260614.py
  run_python_summary "Rebuild AVT OCR/UI summary" "$PYTHON_BIN" agents/code/build_avt_ocr_ui_route_summary_20260614.py
  run_python_summary "Build this suite run summary" "$PYTHON_BIN" agents/code/build_local_expert_auxiliary_suite_summary_20260614.py --run-name-prefix "$RUN_NAME_PREFIX"
  run_python_summary "Rebuild expert asset audit" "$PYTHON_BIN" agents/code/build_expert_asset_audit_20260614.py
  run_python_summary "Rebuild expert readiness board" "$PYTHON_BIN" agents/code/build_expert_readiness_board_20260611.py
  run_python_summary "Rebuild stable Qwen+expert route" "$PYTHON_BIN" agents/code/build_stable_qwen_expert_eval_route_20260614.py
fi

echo
echo "[suite] done"
