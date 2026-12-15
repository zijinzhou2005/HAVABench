# Scripts

Public evaluation entry points:

- `download_models.sh`: download Qwen3-Omni judge weights and expert assets
  (InsightFace, DNSMOS, CLAP; optional Whisper), or check what is present with
  `--check`.
- `serve_qwen3_omni_vllm.sh`: start a Qwen3-Omni OpenAI-compatible vLLM server.
  Defaults: model `qwen3-omni-30b-a3b-instruct`, port `8901`. Use
  `PARALLEL_WORKERS=8` for data-parallel workers; the script prints the base
  URLs and model name to export.
- `check_qwen_omni_vllm.sh`: smoke-test a running judge endpoint (text and
  optional media).
- `run_metric_eval.sh`: unified single-metric runner:
  ```bash
  bash scripts/run_metric_eval.sh <metric-or-short-name> <video-model-name>
  ```
  It dispatches to the correct Qwen3-Omni judge for each of the 20 metrics
  (specialized two-stage judge, AVT two-stage judge, or `src/evaluate.py`).
- `run_qwen_specialized_metric_judge.sh`: two-stage Qwen judge for
  `A2, AV1, AV2, AV3, V1, V2, V3, VT1, VT2, VT3, VT4`.
- `run_qwen_visible_text_judge.sh` (AVT1), `run_qwen_format_fidelity_judge.sh`
  (AVT2), `run_qwen_rare_scene_judge.sh` (AVT3), `run_qwen_dense_prompt_judge.sh`
  (AVT4), `run_qwen_ui_layout_judge.sh` (AVT5): two-stage Qwen judges for the
  AVT metrics.
- `run_qwenomni_reportable_suite.sh`: batch runner for the reportable Qwen
  suite (broad A1/AT3/V1/VT1/VT3/VT4 plus AVT2/AVT3/AVT4 two-stage routes, with
  optional candidates). Defaults to endpoint `http://127.0.0.1:8901` and model
  `qwen3-omni-30b-a3b-instruct`.
- `run_qwenomni_stable_eval.sh`: lower-level broad Qwen evaluation wrapper
  around `src/evaluate.py`.
- `summarize_qwenomni_reportable_suite.sh`: summarize a reportable-suite run
  into CSV/Markdown tables.
- `runtime_dirs.sh`: sets cache/temp directories under the repository.

Expert-only and legacy helpers:

- `run_a1_speech_quality_expert.sh`, `run_at2_asr_expert.sh`,
  `run_av1_lipsync_expert.sh`, `run_visible_text_ocr_expert.sh`, etc. call
  `src/evaluate.py --run-expert --no-run-mllm`. They require the corresponding
  optional backend (Whisper CLI, Tesseract/EasyOCR, etc.).
- `generate_videos_*.sh` and `generate_images_*.sh` are wrappers for external
  generator environments. They expect generator checkpoints under
  `videogen/` (or override `LTX_DIR`, `OVI_DIR`, `MOVA_DIR`, `NAVA_DIR`,
  `DAVINCI_MAGIHUMAN_DIR`, etc.); those checkpoints are not part of this repo.
- Other dated scripts (`*_2026072*.sh`, `run_frozen_*.sh`, `run_*_canary_*.sh`,
  etc.) are research-reproduction entry points retained for provenance. They
  may expect additional specialist models or cluster-side assets not included in
  this public release.

Environment variables respected by the public scripts:

- `PYTHON_BIN`: Python interpreter (default: active conda env or `python3`)
- `QWEN_BASE_URLS` / `MLLM_BASE_URLS`: comma-separated judge endpoints
- `QWEN_MODEL` / `MLLM_MODEL`: served judge model name
- `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `HF_ENDPOINT`: Hugging Face download/cache
- `HAVA_EXPERT_CACHE_DIR`: expert asset directory (default:
  `models/expert_model`)
- `HAVABENCH_CACHE_ROOT`, `HAVABENCH_TMP_ROOT`: runtime cache/temp roots
