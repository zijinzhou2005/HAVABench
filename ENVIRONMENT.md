# Environment Setup

Recommended Python: **3.10**. Use a conda environment plus `pip`.

## 0. System requirements

- Linux with NVIDIA GPU(s) for local vLLM judging
- `ffmpeg` in `PATH` (audio extraction and muted-video preparation)
- Python 3.10
- Disk space for the judge weights and expert assets

## 1. vLLM / MLLM judge environment (recommended)

```bash
conda create -n havabench python=3.10 -y
conda activate havabench
python -m pip install -U pip
python -m pip install vllm
python -m pip install -r requirements.txt
python -m pip check
```

Install `vllm` before `requirements.txt` so the `numpy` / `numba` stack stays
compatible with vLLM. `requirements.txt` also includes:

- `InsightFace` / ONNX Runtime for V1 face consistency
- `torchmetrics` for DNSMOS
- `opencv-python-headless`, `librosa`, `soundfile`, etc.

Optional tools:

```bash
# Whisper ASR expert for AT1/AT2 (provides the `whisper` CLI)
python -m pip install openai-whisper

# OCR backend for AVT1/AVT5 OCR expert (system package, example)
sudo apt-get install -y tesseract-ocr tesseract-ocr-chi-sim
```

## 2. Legacy expert-only environment (no vLLM)

```bash
conda create -n havabench_legacy python=3.10 -y
conda activate havabench_legacy
python -m pip install -U pip
python -m pip install -r requirements-legacy-expert.txt
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install torchmetrics==1.7.3
```

Do not install `requirements-legacy-expert.txt` after `vllm`; it downgrades
`numpy` and `numba`.

## 3. Download weights and expert assets

```bash
bash scripts/download_models.sh
bash scripts/download_models.sh --check
```

Defaults:

- Qwen judge: `Qwen/Qwen3-Omni-30B-A3B-Instruct` under
  `models/MLLM/huggingface/hub/`
- Experts: `models/expert_model/` containing InsightFace `buffalo_l`, DNSMOS
  ONNX files, and CLAP (`laion/clap-htsat-unfused`)
- Optional: `--variant thinking` for `Qwen3-Omni-30B-A3B-Thinking`,
  `--whisper-model tiny` for the Whisper ASR expert

Paths can be overridden with `HF_HOME`, `HUGGINGFACE_HUB_CACHE`,
`HAVA_EXPERT_CACHE_DIR`, or `HF_ENDPOINT` (mirror).

## 4. Start the judge server

```bash
bash scripts/serve_qwen3_omni_vllm.sh
```

Uses port `8901` by default and serves model name
`qwen3-omni-30b-a3b-instruct`. For data-parallel workers:

```bash
PARALLEL_WORKERS=8 bash scripts/serve_qwen3_omni_vllm.sh
```

The script prints the `MLLM_BASE_URLS` and `MLLM_MODEL` to export. Verify a
running endpoint with:

```bash
bash scripts/check_qwen_omni_vllm.sh --base-url http://127.0.0.1:8901 \
  --model qwen3-omni-30b-a3b-instruct
```

## 5. Data and video layout

```text
data/prompts/<dim>/<MetricId>.json           # tracked in repo
data/image/<sample.image_path>               # reference images (not tracked)
data/videos/<model_name>/<sample.video_path> # generated videos (not tracked)
```

See [README.md](README.md) for the full evaluation workflow.

## 6. Example commands

```bash
# Evaluate one metric with the Qwen3-Omni judge
bash scripts/run_metric_eval.sh V1 my_model

# Generic evaluator with optional local experts
python src/evaluate.py \
  --target V1_Visual_Temporal_Consistency \
  --video-model-name my_model \
  --run-expert \
  --no-run-mllm
```

Each run writes under `outputs/<video_model_name>/...` or
`outputs/metric_eval/...` depending on the entry point. Use `--run-name` to
label runs for `src/evaluate.py`.

## 7. Output layout for `src/evaluate.py`

```text
outputs/<video_model_name>/<judge_label>/<targets>/<run_name>/
```

If `--run-name` is omitted, `run_name` defaults to a timestamp.
