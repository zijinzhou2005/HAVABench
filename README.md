# HAVABench

**HAVABench: A Fine-Grained Benchmark for Human-Centric Joint Audio-Video Generation**

![AAAI 2027](https://img.shields.io/badge/AAAI-2027-blue.svg)
[![ModelScope Dataset](https://img.shields.io/badge/ModelScope-Dataset-orange.svg)](https://modelscope.cn/datasets/zijin2005/HAVABench)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Accepted at **AAAI 2027**.

HAVABench is a **failure-driven, metric-first diagnostic benchmark** for
**human-centric joint audio-video generation**. It answers *which specific
capability failed* in a generated clip — not just whether it looks or sounds
good overall. Instead of collapsing evaluation into a single scalar or a few
broad dimensions, it defines **20 fine-grained metrics** from recurring
generation failures and evaluates each one with a **modality-isolated,
premise-gated route** that releases a **per-decision trace**.

It is intended for **model developers** diagnosing concrete failure modes in
audio-video generators, and for **evaluator researchers** who need auditable,
reproducible measurements.

- **1,328 prompts** (664 T2V + 664 TI2V) across **6 dimensions** and
  **20 metrics**.
- **Modality-isolated evaluation**: audio metrics see audio only, video metrics
  see muted video, cross-modal metrics see only the required modalities.
- **Premise gates**: a missing person, action, sound, text or format is scored
  `C` rather than partial credit, so omission cannot be rewarded.
- **A/B/C labels** (100/50/0 for reporting) backed by deterministic
  per-sample traces (premise status -> relation -> gate -> label).
- **Released routes, tools and results**: prompts, metric registry, frozen
  evaluator routes and result tables, evaluated on four open-source generators
  plus MOVA and proprietary model-compatible subsets.

![HAVABench metric taxonomy](docs/figures/fig1_metric_taxonomy.png)

## What HAVABench evaluates

Each of the **20 metrics** targets one concrete capability and observable
failure mode. The table below gives the short definition; the full definition
(observable evidence, permitted modalities, gates) is in
`data/metric_registry.json`.

| Dim. | Metric | What the metric checks |
| --- | --- | --- |
| A | A1 Speech Naturalness | Speech stays intelligible and human-like in articulation, prosody, pacing, and continuity, without severe acoustic artifacts. |
| A | A2 Timbre Correctness | Requested voice, instrument, animal, or material source has the right identity, stays stable, and is not replaced by competing audio. |
| V | V1 Temporal Consistency | Identity, clothing, props, lighting, and scene anchors persist through pose changes and occlusion. |
| V | V2 Structural Integrity | Faces, hands, bodies, objects, and contact regions remain plausible without melting, tearing, or local corruption. |
| V | V3 Motion Continuity | The requested action completes through smooth transitions without freezing, looping, jumping, or teleporting. |
| AV | AV1 Lip Sync | Mouth motion starts, pauses, and ends with speech at global and local time scales, including side views and partial occlusion. |
| AV | AV2 Speaker Attribution | Each voice belongs to the correct visible person; turns, interruptions, pauses, and silent-listener behavior occur in order. |
| AV | AV3 Action–Sound Sync | Requested actions and sounds exist, share the right source, and match in onset, count, order, rhythm, and duration. |
| AT | AT1 Text Recall | Generated speech reproduces required words, names, numbers, and ordered instructions exactly. |
| AT | AT2 Language Intelligibility | Speech uses the requested language or accent and remains understandable under rate, emotion, and background changes. |
| AT | AT3 Contextual Speech | Unconstrained speech contains concrete scenario-relevant content and avoids filler, repetition, or prompt reading. |
| VT | VT1 Subject/Scene Grounding | Requested person, role, appearance, props, actions, and setting are visibly realized rather than replaced by a generic scene. |
| VT | VT2 TI2V Scene Motion | A reference image is preserved while the requested subject and scene motion occurs, stays continuous, and reaches its end state. |
| VT | VT3 Prompt Following | All required entities, attributes, actions, spatial relations, and temporal order are visibly executed. |
| VT | VT4 Camera Control | The requested camera path, direction, timing, framing, and endpoint are followed while subjects remain coherent. |
| AVT | AVT1 In-Video Text | Required text is present, exact, readable, correctly placed, temporally stable, and consistent with action and speech. |
| AVT | AVT2 Format Fidelity | The output preserves the requested program identity, layout, shot sequence, pacing, and style. |
| AVT | AVT3 Rare-Scene Coherence | An uncommon or fictional premise is actually realized and stays internally consistent across setting, action, sound, and speech. |
| AVT | AVT4 Dense Prompt Compliance | All atomic visual, speech, sound, text, camera, and timeline constraints are jointly satisfied in order. |
| AVT | AVT5 UI/Screen Layout | Requested interface type, regions, controls, overlays, labels, and human–screen interaction are recognizable and stable. |

## Evaluation design

- **Evaluator routes** combine `Qwen3-Omni` (audio and general multimodal
  evidence), `Qwen3.5` (high-resolution visual and temporal evidence), and
  narrow specialists (ASR, OCR, lip-sync, active-speaker, face identity,
  speech quality, audio-event models). Specialists act as gates or structured
  evidence rather than being averaged into a single scalar.
- **Frozen route registry**: `data/evaluator_routes_v1.json` specifies, per
  metric, the evidence extractors, decision policy, and hard gates.
- **Per-decision traces**: every evaluated sample records its premise status,
  evidence, gate outcome, fallback, and final label.
- **Human audit**: an 80-video, three-annotator audit (four prompts per metric,
  60/20 split) supports evaluator development; both splits are
  development-internal and no external generalization is claimed.
- **Results**: per-metric profiles are the primary output; the equal-weight
  20-metric macro is a summary, and aggregations that are not stable
  (e.g. ordering within the top-2 or bottom-2 sets) are reported as sets.

![Expert-supervised evaluator search](docs/figures/fig2_autoresearch.png)

## Quick start

```bash
conda create -n havabench python=3.10 -y && conda activate havabench
python -m pip install vllm && python -m pip install -r requirements.txt
bash scripts/download_models.sh                 # Qwen3-Omni + expert assets
bash scripts/serve_qwen3_omni_vllm.sh &         # judge server on :8901
modelscope download --dataset zijinzhou2005/HAVABench \
  --include "image/*" --local_dir data          # 664 reference images
bash scripts/run_metric_eval.sh V1 my_model     # evaluate a metric
```

See [docs/quickstart.md](docs/quickstart.md) for the full setup (model links,
serving, media layout, metric-to-evaluator map, expert-only mode) and
[ENVIRONMENT.md](ENVIRONMENT.md) for environment details.

## Released results

`results/` contains the result tables behind the paper:

- `formal_metric_route_results_20x4_20260728.csv` (+ manifest): 20 metrics x 4
  open-source models under the frozen routes.
- `extension_subset_results_20260729.json`: MOVA and proprietary
  model-compatible extension subsets.
- `audit_per_metric.csv`, `bootstrap_macro.csv`, `bootstrap_pairs.csv`,
  `label_distributions.csv`, `premise_relation.csv`, `matched_subset.csv`:
  audit and analysis tables.

![Metric-level generator profiles](docs/figures/fig0_model_profiles.png)

Main results (joint score, 0–100; A/B/C → 100/50/0). The four open-source
models use the full 1,328-prompt suite; `*` marks model-compatible subsets
(MOVA: 14 prompts/metric; proprietary systems: 6 prompts/metric), which are
diagnostic rather than paired full-suite rankings.

| Dim. | Metric | MagiHuman | Ovi | NAVA | LTX-Video 2.3 | MOVA* | Seedance 2.0* | Veo 3.1 Fast* | Wan 2.7* |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | A1 Speech Naturalness | 36.1 | 32.9 | 23.1 | 54.2 | 71.4 | 83.3 | 50.0 | 58.3 |
| A | A2 Timbre Correctness | 59.4 | 62.5 | 53.1 | 87.5 | 92.9 | 100.0 | 100.0 | 83.3 |
| V | V1 Temporal Consistency | 100.0 | 97.9 | 93.8 | 95.8 | 89.3 | 100.0 | 100.0 | 100.0 |
| V | V2 Structural Integrity | 95.8 | 91.7 | 85.8 | 18.3 | 57.1 | 100.0 | 100.0 | 100.0 |
| V | V3 Motion Continuity | 79.2 | 77.1 | 63.5 | 70.8 | 28.6 | 83.3 | 100.0 | 100.0 |
| AV | AV1 Lip Sync | 94.2 | 75.0 | 91.7 | 69.2 | 100.0 | 83.3 | 100.0 | 100.0 |
| AV | AV2 Speaker Attribution | 8.3 | 11.5 | 25.0 | 9.4 | 10.7 | 58.3 | 25.0 | 41.7 |
| AV | AV3 Action-Sound Sync | 12.5 | 2.6 | 9.9 | 9.9 | 7.1 | 0.0 | 16.7 | 16.7 |
| AT | AT1 Text Recall | 54.2 | 30.6 | 23.6 | 31.9 | 42.9 | 33.3 | 41.7 | 50.0 |
| AT | AT2 Language Intelligibility | 38.9 | 29.2 | 13.9 | 63.9 | 21.4 | 75.0 | 50.0 | 16.7 |
| AT | AT3 Contextual Speech | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 75.0 | 83.3 | 0.0 |
| VT | VT1 Subject/Scene Grounding | 86.7 | 75.0 | 51.7 | 20.8 | 32.1 | 100.0 | 100.0 | 83.3 |
| VT | VT2 TI2V Scene Motion | 95.0 | 100.0 | 94.2 | 76.7 | 85.7 | 100.0 | 100.0 | 100.0 |
| VT | VT3 Prompt Following | 78.3 | 70.0 | 53.3 | 24.2 | 46.4 | 100.0 | 91.7 | 66.7 |
| VT | VT4 Camera Control | 75.0 | 64.6 | 79.2 | 52.1 | 46.4 | 100.0 | 100.0 | 100.0 |
| AVT | AVT1 In-Video Text | 32.1 | 50.6 | 23.8 | 42.3 | 57.1 | 100.0 | 50.0 | 66.7 |
| AVT | AVT2 Format Fidelity | 13.2 | 20.1 | 13.9 | 20.8 | 14.3 | 91.7 | 100.0 | 16.7 |
| AVT | AVT3 Rare-Scene Coherence | 0.7 | 13.2 | 3.5 | 3.5 | 14.3 | 91.7 | 83.3 | 16.7 |
| AVT | AVT4 Dense Prompt Compliance | 28.3 | 23.8 | 14.6 | 18.3 | 17.9 | 58.3 | 25.0 | 41.7 |
| AVT | AVT5 UI/Screen Layout | 29.8 | 45.8 | 35.7 | 39.9 | 50.0 | 50.0 | 50.0 | 50.0 |
| | **20-metric macro** | **50.9** | **48.7** | **42.7** | **40.5** | **44.3** | **79.2** | **73.3** | **60.4** |

![Qualitative failure cases](docs/figures/fig3_failure_cases.png)

The released result tables cover these open-source generators (bring your own
checkpoints; this repository does not redistribute them):

| Generator | Paper |
| --- | --- |
| LTX-Video 2.3 | https://arxiv.org/abs/2601.03233 |
| MagiHuman | https://arxiv.org/abs/2603.21986 |
| NAVA | https://arxiv.org/abs/2605.30073 |
| Ovi | https://arxiv.org/abs/2510.01284 |
| MOVA | https://arxiv.org/abs/2602.08794 |

The paper's frozen routes use Qwen3-Omni, Qwen3.5-35B-A3B, Qwen3-ASR-1.7B and
local specialist detectors such as SyncNet/Light-ASD for some metrics. The
public quick start uses the included Qwen3-Omni judges and local experts; it is
not a bit-exact reimplementation of every paper-side specialist extractor.
Per-metric definitions, policies, and hard gates are specified in
`data/metric_registry.json` and `data/evaluator_routes_v1.json`.

## Repository layout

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
│   ├── eval_tools/                     # specialized Qwen judge CLIs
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
├── docs/                               # quickstart and workflow notes
├── results/                            # released result tables
├── ENVIRONMENT.md
├── requirements.txt / requirements-legacy-expert.txt
└── LICENSE
```

Some older scripts under `scripts/` are research/experiment entry points kept
for reproducibility (video generation wrappers expect external checkpoints under
`videogen/` and model-specific environments). The public evaluation workflow is
the quick start above; use `PYTHON_BIN`, `HF_HOME`, `HAVA_EXPERT_CACHE_DIR`,
`LTX_DIR`, `OVI_DIR`, `MOVA_DIR`, `NAVA_DIR`, or `DAVINCI_MAGIHUMAN_DIR`
environment variables to override local paths.

## Tests

```bash
python -m pytest tests
```

Some legacy research tests automatically skip when optional artifacts are
absent. Tests that import heavy optional dependencies require the matching
environment (the vLLM / `requirements.txt` stack).

## Data availability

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
