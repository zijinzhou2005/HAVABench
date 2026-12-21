# HAVABench

**HAVABench: A Fine-Grained Benchmark for Human-Centric Joint Audio-Video Generation**

![AAAI 2027](https://img.shields.io/badge/AAAI-2027-blue.svg)
[![ModelScope Dataset](https://img.shields.io/badge/ModelScope-Dataset-orange.svg)](https://modelscope.cn/datasets/zijin2005/HAVABench)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Accepted at **AAAI 2027**. This repository provides the HAVABench prompt suite,
metric registry, frozen evaluator routes, evaluation code, local expert
runtimes, model-serving scripts, and released result tables.

## Overview

HAVABench is a failure-driven, metric-first diagnostic benchmark for
human-centric joint audio-video generation:

- **6 modality-hierarchical dimensions**: Audio (A), Video (V), Audio-Video
  alignment (AV), Audio-Text alignment (AT), Video-Text alignment (VT), and
  Audio-Video-Text joint consistency (AVT).
- **20 fine-grained metrics** covering 1,328 prompts (664 T2V + 664 TI2V).
- **A/B/C labels** (mapped to 100/50/0 for reporting) with explicit premise
  gates and deterministic decision traces.
- **Modality-isolated evaluation**: audio metrics receive audio only, video
  metrics receive muted video, and cross-modal metrics receive only the
  required modalities.

## Quick Start (from scratch)

At a glance — one Python environment, one model download, one vLLM judge
server, then evaluate:

```bash
conda create -n havabench python=3.10 -y && conda activate havabench
python -m pip install vllm && python -m pip install -r requirements.txt
bash scripts/download_models.sh                 # Qwen3-Omni + expert assets
bash scripts/serve_qwen3_omni_vllm.sh &         # judge server on :8901
modelscope download --dataset zijinzhou2005/HAVABench \
  --include "image/*" --local_dir data          # 664 reference images
bash scripts/run_metric_eval.sh V1 my_model     # evaluate a metric
```

### 1. Environment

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
`numba` stack compatible with vLLM. See [ENVIRONMENT.md](ENVIRONMENT.md) for
the non-vLLM expert-only setup and details.

### 2. Download model weights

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

### 3. Start the judge server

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

### 4. Prepare benchmark media

The prompt JSON files under `data/prompts/` are included in this repository.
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
modelscope download --dataset zijin2005/HAVABench \
  --include "image/*" --local_dir data
```

Or pass `--image-root` to the evaluator. If you only evaluate your own
generated videos, the judge routes that do not require a reference image work
without them.

### 5. Evaluate any metric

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

#### Metric-to-evaluator map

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

#### Running batches and the original reportable suite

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

### 6. Expert-only evaluation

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

## Relationship to the Released Paper Results

`results/` contains the released result tables behind the paper:

- `formal_metric_route_results_20x4_20260728.csv` (+ manifest): 20 metrics × 4
  open-source models under the frozen routes.
- `extension_subset_results_20260729.json`: MOVA and proprietary
  model-compatible extension subsets.
- `audit_per_metric.csv`, `bootstrap_macro.csv`, `bootstrap_pairs.csv`,
  `label_distributions.csv`, `premise_relation.csv`, `matched_subset.csv`:
  audit and analysis tables.

### Evaluated generators

The released result tables cover these open-source generators (bring your own
checkpoints; this repository does not redistribute them):

| Generator | Paper |
| --- | --- |
| LTX-Video 2.3 | https://arxiv.org/abs/2601.03233 |
| MagiHuman | https://arxiv.org/abs/2603.21986 |
| NAVA | https://arxiv.org/abs/2605.30073 |
| Ovi | https://arxiv.org/abs/2510.01284 |
| MOVA | https://arxiv.org/abs/2602.08794 |

The frozen route registry is `data/evaluator_routes_v1.json`. The paper's
frozen routes combine Qwen3-Omni perception with specialist evidence from
additional extractors/models (including Qwen3.5-35B-A3B, Qwen3-ASR-1.7B, and
local specialist detectors such as SyncNet/Light-ASD for some metrics). The
public quick-start above uses the included Qwen3-Omni judges and local experts;
it is not a bit-exact reimplementation of every paper-side specialist
extractor. Per-metric definitions, policies, and hard gates are fully
specified in `data/metric_registry.json` and `data/evaluator_routes_v1.json`.

## Repository Layout

```text
HAVABench/
├── data/
│   ├── prompts/<dim>/<MetricId>.json   # 20 prompt packages (1,328 samples)
│   ├── metric_registry.json            # metric definitions and policies
│   ├── evaluator_routes_v1.json        # frozen 20-metric route registry
│   └── prompt_tag.json
├── src/
│   ├── evaluate.py                     # main evaluation entry point
│   ├── eval_lib/                       # judges, policies, experts, media utilities
│   ├── eval_tools/                     # specialized Qwen/Gemini judge CLIs
│   ├── prompt_tools/                   # prompt maintenance tools
│   ├── video_generation/               # generator wrappers (bring your own checkpoints)
│   └── image_generation/               # reference-image helpers
├── scripts/
│   ├── download_models.sh              # model/expert asset downloader
│   ├── serve_qwen3_omni_vllm.sh        # vLLM judge server
│   ├── run_metric_eval.sh              # unified single-metric runner
│   ├── run_qwen*_judge.sh              # specialized Qwen judge entry points
│   └── runtime_dirs.sh
├── tests/                              # unit tests (pytest)
├── docs/                               # detailed workflow notes
├── results/                            # released result tables
├── ENVIRONMENT.md
├── requirements.txt / requirements-legacy-expert.txt
└── LICENSE
```

Some older scripts under `scripts/` are research/experiment entry points kept
for reproducibility (video generation wrappers expect external checkpoints under
`videogen/` and model-specific environments). The public evaluation workflow is
the Quick Start above; use `PYTHON_BIN`, `HF_HOME`, `HAVA_EXPERT_CACHE_DIR`,
`LTX_DIR`, `OVI_DIR`, `MOVA_DIR`, `NAVA_DIR`, or `DAVINCI_MAGIHUMAN_DIR`
environment variables to override local paths.

## Tests

```bash
python -m pytest tests
```

Some legacy research tests automatically skip when optional artifacts are
absent. Tests that import heavy optional dependencies require the matching
environment (the vLLM / `requirements.txt` stack).

## Data Availability

Prompt JSON files, metric definitions, evaluator routes, and result tables are
tracked in this repository. Model checkpoints and evaluation outputs are not
tracked (`outputs/`, `models/` are ignored).

The 664 TI2V reference images are hosted on ModelScope:

- Dataset: `https://modelscope.cn/datasets/zijin2005/HAVABench`
- Layout: `image/<dimension>/<MetricId>/<SampleId>.png`, mirroring
  `data/image/` and the `image_path` field of the prompts.

Generated videos (`data/videos/`) are not redistributed: generate them from the
prompts with your own models and place them under `data/videos/<model>/...`.

## License

This repository is released under the MIT License; see [LICENSE](LICENSE).

## Citation

```bibtex
@inproceedings{zhou2027havabench,
  title     = {{HAVABench}: A Fine-Grained Benchmark for Human-Centric Joint Audio-Video Generation},
  author    = {Zhou, Zijin and Jin, Zihan and Jiang, Yi and Tu, Yitian and Su, Jiadi and Chern, Ethan and Liu, Pengfei},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
