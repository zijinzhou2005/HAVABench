# HAVABench

## Evaluation Environment

Use `pip` directly for all Python packages.

Recommended Python:

- `Python 3.10`

For local MLLM judging with vLLM, install vLLM first, then the HAVABench base
packages. This avoids downgrading the `numpy` / `numba` stack required by vLLM.

```bash
python -m pip install vllm
python -m pip install -r requirements.txt
```

For a non-vLLM expert-only environment, use the legacy file and install the torch
stack manually:

```bash
python -m pip install -r requirements-legacy-expert.txt
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install torchmetrics==1.7.3
```

For cloud-server expert testing with ASR/OCR enabled, see
[docs/expert_server_quickstart.md](docs/expert_server_quickstart.md) and install:

```bash
python -m pip install -r requirements-expert-server.txt
```

`requirements.txt` includes the vLLM-compatible runtime for:

- `InsightFace` / `ArcFace`-style face identity scoring
- `onnxruntime-gpu` for CUDA 12.x inference
- `torchmetrics` for DNSMOS

## Expert Assets

Expert assets are downloaded automatically by default into:

```text
models/expert_model
```

This is mainly used for:

- `InsightFace` model packs such as `buffalo_l`

`DNSMOS` is loaded through `torchmetrics` and will prepare its own required files at runtime.
For `V_Identity_Consistency`, `InsightFace` is expected to be prepared locally under:

```text
models/expert_model/insightface/models/buffalo_l/
```

The recommended workflow is to unpack the official model pack there before evaluation instead of relying on runtime auto-download.

## Running Evaluation

Example:

```bash
python src/evaluate.py \
  --target V_Identity_Consistency \
  --video-dir /path/to/videos \
  --run-expert \
  --no-run-mllm
```

Each run writes to:

```text
outputs/<video_model_name>/<judge_label>/<targets>/<run_name>/
```

If `--run-name` is not given, `run_name` defaults to a timestamp.

Run A1 speech-quality expert scoring with DNSMOS:

```bash
python src/evaluate.py \
  --target A1_Speech_Naturalness \
  --video-model-name <generated_video_model_folder> \
  --run-expert \
  --no-run-mllm
```

A1 expert scoring uses DNSMOS as an auxiliary audio-quality diagnostic. The
word-level and sentence-level speech checks are handled by the MLLM questions.

Run MLLM judging with OpenAI-compatible vLLM endpoints. Each sample sends all
`Q1`-`Q5` questions together in one request:

```bash
MLLM_BASE_URLS=http://127.0.0.1:8901,http://127.0.0.1:8902 \
MLLM_MODEL=minicpm-o-4_5 \
python src/evaluate.py \
  --target AV1_Lip_Sync \
  --video-model-name <generated_video_model_folder> \
  --run-mllm \
  --mllm-workers 2
```

For 1-8 GPU data-parallel MiniCPM-o serving, see `scripts/serve_minicpm_o_vllm.sh`.

For the fastest MiniCPM-o path, use the combined launcher/evaluator. Edit the
default config block at the top of `scripts/run_minicpm_mllm_eval.sh` for the
Python environment, GPU count, generated-video model folders, and metric or
dimension selectors, then run:

```bash
bash scripts/run_minicpm_mllm_eval.sh
```

MLLM results save every question answer in `all_results.json` and
`per_sample/*.json`. `summary.json` includes parsed `0`/`1`/`2` score counts,
total score, max score, and percentage of full score.

## Prompt And Generation Workflow

For prompt JSON requirements, TI2V reference image generation, media path rules, and handoff notes for continuing prompt creation, see:

- [docs/prompt_and_image_workflow.md](docs/prompt_and_image_workflow.md)
- [scripts/README.md](scripts/README.md)

## More Details

See [ENVIRONMENT.md](/home/chatgpt9/repos/Benchmark/HAVABench/ENVIRONMENT.md) for the fuller environment note.
