# Quick Start

One Python environment, one model download, one vLLM judge server, then
evaluate.

```bash
conda create -n havabench python=3.10 -y && conda activate havabench
python -m pip install vllm && python -m pip install -r requirements.txt
bash scripts/download_models.sh                 # Qwen3-Omni + expert assets
bash scripts/serve_qwen3_omni_vllm.sh &         # judge server on :8901
modelscope download --dataset zijinzhou2005/HAVABench \
  --include "image/*" --local_dir data          # 664 reference images
bash scripts/run_metric_eval.sh V1 my_model     # evaluate a metric
```

## 1. Environment

Requirements:

- Linux, Python **3.10**
- `ffmpeg` available in `PATH`
- An NVIDIA GPU for local vLLM judging. `Qwen3-Omni-30B-A3B` is large; use a
  GPU with enough memory (or tensor parallelism) and reserve disk space for the
  weights.

```bash
conda create -n havabench python=3.10 -y
conda activate havabench
python -m pip install -U pip
python -m pip install vllm
python -m pip install -r requirements.txt
```

Install `vllm` first, then `requirements.txt`; this keeps the `numpy` /
`numba` stack compatible with vLLM. See [ENVIRONMENT.md](../ENVIRONMENT.md) for
the non-vLLM expert-only setup and details.

## 2. Download model weights

```bash
# Qwen3-Omni-30B-A3B-Instruct + InsightFace + DNSMOS + CLAP
bash scripts/download_models.sh

# Optional: also pre-download an OpenAI Whisper model for the AT1/AT2 ASR expert
# (requires: python -m pip install openai-whisper)
bash scripts/download_models.sh --experts-only --whisper-model tiny

# Verify downloaded assets
bash scripts/download_models.sh --check
```

What the script downloads:

| Asset | Default location | Used by |
| --- | --- | --- |
| [`Qwen/Qwen3-Omni-30B-A3B-Instruct`](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) | `models/MLLM/huggingface/hub/` | MLLM judge for all metrics |
| [InsightFace `buffalo_l`](https://github.com/deepinsight/insightface/tree/master/model_zoo) | `models/expert_model/insightface/models/buffalo_l/` | V1 face-consistency expert |
| [DNSMOS ONNX models](https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS) | `models/expert_model/dnsmos/` | A1 speech-quality expert |
| [CLAP `laion/clap-htsat-unfused`](https://huggingface.co/laion/clap-htsat-unfused) | `models/expert_model/a2_clap/` | A2 / AV3 audio-semantic experts |

Optional experts (linked to their upstream projects):
[OpenAI Whisper](https://github.com/openai/whisper) (`--whisper-model`),
[NISQA](https://github.com/gabrielmittag/NISQA) (`--run-nisqa`).

Useful options:

- `--variant thinking` or `--variant both` for
  [`Qwen3-Omni-30B-A3B-Thinking`](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Thinking).
- `--qwen-only` / `--experts-only` to split downloads.
- `HF_ENDPOINT=https://hf-mirror.com bash scripts/download_models.sh` to use a
  Hugging Face mirror.

## 3. Start the judge server

```bash
# Single GPU endpoint on http://127.0.0.1:8901
bash scripts/serve_qwen3_omni_vllm.sh

# Optional smoke test (in another shell)
bash scripts/check_qwen_omni_vllm.sh --base-url http://127.0.0.1:8901 \
  --model qwen3-omni-30b-a3b-instruct
```

For multi-GPU data-parallel serving:

```bash
PARALLEL_WORKERS=8 bash scripts/serve_qwen3_omni_vllm.sh
# The script prints the MLLM_BASE_URLS and MLLM_MODEL values to export.
```

For a single-GPU run, the default endpoint `http://127.0.0.1:8901` and default
model name `qwen3-omni-30b-a3b-instruct` are used automatically by the
evaluation commands below.

## 4. Prepare benchmark media

The prompt JSON files under `data/prompts/` are included in the repository.
Generated videos, reference images, and model checkpoints are large and are not
tracked in git.

Video layout expected by the evaluators:

```text
data/videos/<video_model_name>/<sample.video_path>
```

For example, for a model folder named `my_model`:

```text
data/videos/my_model/A/A1_Speech_Naturalness/A1_001.mp4
data/videos/my_model/V/V1_Visual_Temporal_Consistency/V1_001.mp4
data/videos/my_model/AVT/AVT4_Dense_Prompt_Compliance/AVT4_001.mp4
```

The relative path comes from the `video_path` field of each sample in
`data/prompts/<dim>/<MetricId>.json`.

TI2V samples also reference a reference image at `image_path`, looked up under
`data/image/`:

```text
data/image/VT/VT2_Scene_Motion_Ability_TI2V/VT2_001.png
```

The 664 reference images are hosted on ModelScope; download them into
`data/image/`:

```bash
python -m pip install modelscope
modelscope download --dataset zijinzhou2005/HAVABench \
  --include "image/*" --local_dir data
```

Or pass `--image-root` to the evaluator. If you only evaluate your own
generated videos, the judge routes that do not require a reference image work
without them.

## 5. Evaluate any metric

A unified entry point selects the appropriate Qwen3-Omni judge for a metric:

```bash
# Evaluate one metric for one video model folder
bash scripts/run_metric_eval.sh V1 my_model

# Useful options
bash scripts/run_metric_eval.sh AVT4 my_model --limit 2
bash scripts/run_metric_eval.sh A1 my_model --video-root /path/to/videos --ids 1,2
bash scripts/run_metric_eval.sh VT3 my_model --base-urls http://127.0.0.1:8901
```

Run `bash scripts/run_metric_eval.sh --help` for all options. Results are
written under `outputs/metric_eval/` by default:

- Specialized / two-stage judges: `<output>/<metric>/<timestamp>/samples.csv`,
  `aggregate_*.csv`, `summary.json`, and `per_sample/*.json`.
- Generic Qwen judge for A1/AT1/AT2/AT3: `outputs/metric_eval/<video_model>/...`
  with `all_results.json`, `summary.json`, and `per_sample/*.json`.

### Metric-to-evaluator map

| Metric | Short | `run_metric_eval.sh` evaluator | Output score |
| --- | --- | --- | --- |
| A1 Speech Naturalness | `A1` | `src/evaluate.py` Q1–Q4 judge (+ optional DNSMOS expert) | per-question diagnostic summary; expert scores separate |
| A2 Timbre Correctness | `A2` | specialized two-stage Qwen judge | deterministic 0–100 score |
| AT1 Text Recall | `AT1` | `src/evaluate.py` Q1–Q4 judge (+ optional Whisper ASR expert) | per-question / ASR expert scores |
| AT2 Language Intelligibility | `AT2` | `src/evaluate.py` Q1–Q5 judge (+ optional Whisper ASR expert) | per-question / ASR expert scores |
| AT3 Contextual Speech | `AT3` | `src/evaluate.py` Q1–Q5 judge | per-question diagnostic summary |
| AV1 Lip Sync | `AV1` | specialized two-stage Qwen judge | deterministic 0–100 score |
| AV2 Speaker Attribution | `AV2` | specialized two-stage Qwen judge | deterministic 0–100 score |
| AV3 Action Sync | `AV3` | specialized two-stage Qwen judge | deterministic 0–100 score |
| AVT1 In-Video Text | `AVT1` | two-stage visible-text Qwen judge | deterministic 0–100 score |
| AVT2 Format Fidelity | `AVT2` | two-stage format-fidelity Qwen judge | deterministic 0–100 score |
| AVT3 Rare-Scene Coherence | `AVT3` | two-stage rare-scene Qwen judge | deterministic 0–100 score |
| AVT4 Dense Prompt Compliance | `AVT4` | two-stage dense-prompt Qwen judge | deterministic 0–100 score |
| AVT5 UI/Screen Layout | `AVT5` | two-stage UI-layout Qwen judge | deterministic 0–100 score |
| V1 Temporal Consistency | `V1` | specialized two-stage Qwen judge (+ InsightFace expert) | deterministic 0–100 score |
| V2 Structural Integrity | `V2` | specialized two-stage Qwen judge | deterministic 0–100 score |
| V3 Motion Continuity | `V3` | specialized two-stage Qwen judge | deterministic 0–100 score |
| VT1 Subject/Scene Grounding | `VT1` | specialized two-stage Qwen judge | deterministic 0–100 score |
| VT2 TI2V Scene Motion | `VT2` | specialized two-stage Qwen judge (+ reference image) | deterministic 0–100 score |
| VT3 Prompt Following | `VT3` | specialized two-stage Qwen judge | deterministic 0–100 score |
| VT4 Camera Control | `VT4` | specialized two-stage Qwen judge | deterministic 0–100 score |

For A1/AT1/AT2/AT3, add `--with-experts` to also run local experts
(DNSMOS for A1; Whisper ASR when the `whisper` CLI is installed). Expert
outputs are stored separately from MLLM outputs and are never blindly averaged
into a single scalar.

### Running batches and the original reportable suite

```bash
# Broad Qwen3-Omni reportable targets + AVT two-stage routes
bash scripts/run_qwenomni_reportable_suite.sh \
  --video-models ltx23,magi,nava,ovi \
  --output-root outputs/qwenomni_suite
```

The repository also includes the lower-level entry points used by the unified
runner:

```bash
python src/evaluate.py --target A1_Speech_Naturalness --video-model-name my_model \
  --run-mllm --mllm-model qwen3-omni-30b-a3b-instruct \
  --mllm-base-urls http://127.0.0.1:8901

bash scripts/run_qwen_specialized_metric_judge.sh --metrics V1 --video-models my_model
bash scripts/run_qwen_dense_prompt_judge.sh --video-models my_model
```

## 6. Expert-only evaluation

The main Python evaluator can run registered local experts without an MLLM:

```bash
python src/evaluate.py \
  --target A1_Speech_Naturalness \
  --video-model-name my_model \
  --run-expert \
  --no-run-mllm

python src/evaluate.py \
  --target V1_Visual_Temporal_Consistency \
  --video-model-name my_model \
  --run-expert \
  --no-run-mllm
```

Expert assets are looked up under `models/expert_model/` by default and can be
redirected with `--expert-asset-dir` or `HAVA_EXPERT_CACHE_DIR`.
`--auto-download-experts` (default on) only covers assets with implemented
downloaders (currently NISQA); the download script pre-fetches the other public
assets.
