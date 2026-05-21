# AGENTS.md

This file is the default handoff for agents working in HAVABench. Read it before editing files.

## Project Snapshot

HAVABench is a human-centric audio/video/multimodal generation benchmark. The main work streams are:

- metric prompt packages under `data/prompts/<dimension>/<metric_id>.json`
- generated reference images under `data/image/`
- generated videos under `data/videos/<video_model_name>/`
- expert and MLLM evaluation through `src/evaluate.py`
- stable shell entrypoints under `scripts/`
- agent-side notes, ledgers, and one-off helpers under `agents/`

The benchmark is organized by six dimensions:

- `A`: audio quality, judged from audio only
- `V`: video quality, judged from muted video only
- `AV`: audio-video alignment
- `AT`: audio-text alignment
- `VT`: video-text alignment
- `AVT`: audio-video-text joint alignment

Current numbered metric IDs are the active naming style, for example `A1_Speech_Naturalness`, `V1_Visual_Temporal_Consistency`, and `AV1_Lip_Sync`. Some older agent documents still mention legacy names such as `A_Speech_Naturalness_Artifact` or `V_Identity_Consistency`; treat `data/metric_registry.json` and current prompt filenames as the source of truth.

## Required Reading Order

For prompt or benchmark work, read these first:

1. `agents/WORK_LOG.md`
2. `agents/工作内容.md`
3. `agents/规则.md`
4. `data/metric_registry.json`
5. `docs/prompt_and_image_workflow.md`
6. `scripts/README.md`

For server continuation or model-generation/evaluation work, also read:

- `agents/SERVER_HANDOFF.md`
- `README.md`
- `ENVIRONMENT.md`
- `docs/repository_layout.md`

For coverage planning, use:

- `agents/metric_dimension.md`
- `agents/ledgers/`

Note: some `agents/` documents preserve older flat-list prompt rules for traceability. The current prompt files use object-style packages with a top-level `samples` list.

## Current Prompt Contract

Use object-style prompt packages:

```json
{
  "schema_name": "HAVABench_MetricPromptPackage",
  "version": "...",
  "metric_id": "A1_Speech_Naturalness",
  "metric_zh": "...",
  "metric_en": "...",
  "dimension": "A",
  "prompt_families": [],
  "rules": [],
  "samples": []
}
```

Each sample should keep the fields needed by generation and evaluation:

- `id`
- `sample_id`
- `shared_media_id`
- `prompt_family`
- `prompt_variant`
- `language`
- `generation_mode`
- `prompt`
- `prompt_ltx`, `prompt_magi`, `prompt_mova`, `prompt_ovi` when model-specific prompts are available
- `image_prompt`
- `tags`
- `reusable_by_metrics`
- `reuse_note`
- `Q1...Qn`
- `video_path`
- `image_path`

Do not add `mllm_questions` unless the project explicitly migrates to that format. Current evaluation supports `Q1...Qn`, and current files use those keys.

Path convention:

- `video_path`: `<dimension>/<MetricId>/<SampleId>.mp4`
- `image_path`: `<dimension>/<MetricId>/<SampleId>.png` for TI2V samples
- T2V samples should have `image_path: null`

Generated media and outputs must not be committed.

## Directory Responsibilities

- `src/`: reusable benchmark code. Put evaluation, prompt tooling, media handling, API/model integration, and shared logic here.
- `scripts/`: stable user-facing shell entrypoints. Shell scripts should set paths/options and call Python modules or scripts.
- `scripts/maintenance/`: prompt JSON maintenance commands that may rewrite metadata.
- `data/prompts/`: tracked benchmark prompt packages.
- `data/metric_registry.json`: active metric definition registry.
- `docs/`: durable user-facing or collaborator-facing documentation.
- `agents/`: agent notes, work logs, ledgers, templates, and handoff material.
- `agents/code/`: one-off or agent-side helper scripts, not public runtime entrypoints.
- `agents/local/`: ignored local API playground files or credential-adjacent experiments.
- `models/`, `data/image/`, `data/videos/`, `outputs/`: local assets or outputs; do not commit generated large files.

## Collaboration Rules

- Before changing prompt data, inspect the target JSON directly. Do not rely only on summary docs.
- Before changing evaluation or generation code, inspect the corresponding script and `src/` implementation.
- Respect the existing worktree. Do not revert unrelated user or agent changes.
- Keep changes scoped to the requested metric, module, or workflow.
- If a task changes rules, update both code and documentation.
- After each meaningful task, append a short entry to `agents/WORK_LOG.md` with user request, actions, and result.
- Prefer repeatable scripts for mechanical JSON rewrites.
- Do not hardcode API keys, local tokens, or machine-only paths into tracked files.
- Do not commit raw generated images, videos, API responses, model checkpoints, caches, or logs.

## Prompt Work Procedure

1. Read the required docs and inspect the target prompt file.
2. Confirm the metric ID, dimension, sample count, generation modes, language split, and current families.
3. If creating or expanding a metric, update or create a ledger under `agents/ledgers/`.
4. Write prompt samples in the current object-style schema.
5. Keep judge questions metric-specific. Most samples use `Q1...Q5` in current numbered packages; preserve the local metric style unless intentionally migrating.
6. Refresh media paths or tags using `scripts/maintenance/` or `src/prompt_tools/` when appropriate.
7. Run a JSON/schema smoke check before handing off.
8. Update `agents/WORK_LOG.md`.

Useful maintenance commands include:

```bash
bash scripts/maintenance/refresh_prompt_media_paths.sh
bash scripts/maintenance/refresh_prompt_tag_summary.sh
python agents/code/validate_prompt_json.py data/prompts/AV/AV1_Lip_Sync.json
```

Validate with the command that matches the file generation currently in use. Some older `agents/code/` helpers assume legacy naming or flat-list files, so read the script before applying it to numbered object-style packages.

## Generation Work Procedure

Stable generation entrypoints are in `scripts/`:

- `generate_images_gemini.sh`
- `generate_videos_ltx.sh`
- `generate_videos_davinci.sh`
- `generate_videos_mova.sh`
- `generate_videos_ovi.sh`
- `generate_videos_sglang_mova.sh`

Each video generator reads a prompt JSON and writes videos to `data/videos/<model_name>/<sample.video_path>`. Model-specific prompt fields are used by default:

- LTX: `prompt_ltx`
- daVinci-MagiHuman: `prompt_magi`
- MOVA: `prompt_mova`
- Ovi: `prompt_ovi`

Use dry-run or limited IDs first when available. Keep model checkouts, generated media, manifests, and logs out of Git.

## Evaluation Work Procedure

Main entrypoint:

```bash
python src/evaluate.py --target AV1_Lip_Sync --video-model-name ltx23 --run-mllm --no-run-expert
```

Selection supports:

- `--target all`
- `--target A`, `--target V`, etc.
- `--target <MetricId>`

Evaluation discovers prompt packages under `data/prompts/`, loads `samples`, resolves videos from `data/videos/<video_model_name>/<video_path>`, and writes timestamped outputs under:

```text
outputs/<video_model_name>/<judge_label>/<targets>/<run_name>/
```

Expert assets default to:

```text
models/expert_model
```

MLLM judging uses OpenAI-compatible endpoints by default. For MiniCPM-o multi-worker evaluation, start from:

```bash
bash scripts/run_minicpm_mllm_eval.sh
```

## Known Documentation Drift

The repository has evolved through several schema and naming rounds. Important drift to keep in mind:

- Older docs mention flat prompt JSON lists with only `id`, `video_name`, `prompt`, and `Q1...Qn`.
- Current files are object-style packages with top-level metadata and `samples`.
- Older metric names such as `AV_Speaker_Order` have been replaced by numbered IDs such as `AV2_Speaker_Attribution_Turn_Taking`.
- `agents/metric_dimension.md` is useful as a human-readable prompt map, but may lag behind exact current sample counts or filenames.
- `agents/SERVER_HANDOFF.md`, `docs/prompt_and_image_workflow.md`, `data/metric_registry.json`, and actual files under `data/prompts/` are more current for schema and workflow.

When documents disagree, inspect the code and actual JSON files, then update the stale document if the task touches that area.
