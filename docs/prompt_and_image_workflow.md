# Prompt And Image Generation Workflow

This note is for people who will continue writing HAVABench prompt JSON files and generating TI2V reference images.

For the full metric-family plan, reuse policy, and expert-model policy, see [`benchmark_prompt_plan.md`](benchmark_prompt_plan.md).

## Current Workflow

HAVABench uses a prompt-centric workflow:

1. Write one prompt JSON package for each metric under `data/prompts/<dimension>/<metric_id>.json`.
2. Each sample contains runtime prompts, media paths, and metric-specific judge questions.
3. Generate reference images only for `ti2v` samples.
4. Generate model videos later from the same JSON files.
5. Evaluation reads the prompt JSON and looks for generated videos under a model-specific video root.

Current video prompts are written for `8s` `1080P` generation. The prompt should describe an action or speaking situation that can reasonably fit into about eight seconds, not a long script, multi-minute story, or overly complex scene progression.

Generated media is local data and should not be committed:

```text
data/image/   # generated TI2V reference images, ignored by git
data/videos/  # generated videos, ignored by git
outputs/      # API responses, logs, evaluation outputs, ignored by git
```

## Prompt JSON Structure

Use the new object-style package format, not the old bare list format.

Required top-level structure:

```json
{
  "metric_id": "A1_Speech_Naturalness",
  "version": "v*_runtime_minimal",
  "samples": []
}
```

Keep metric definitions, prompt-family plans, and scoring rationale in the paper, supplementary material, or docs. The prompt JSON should stay close to a runtime file. Each sample should keep only fields used by generation, image generation, evaluation, or later score slicing:

```json
{
  "id": 1,
  "sample_id": "A1_001",
  "prompt_family": "clean_daily_talking",
  "language": "zh",
  "generation_mode": "ti2v",
  "prompt": "...",
  "prompt_magi": "...",
  "prompt_mova": "...",
  "prompt_ovi": "...",
  "prompt_ltx": "...",
  "image_prompt": "...",
  "image_path": "A/A1_Speech_Naturalness/A1_001.png",
  "video_path": "A/A1_Speech_Naturalness/A1_001.mp4",
  "Q1": "...",
  "Q2": "...",
  "Q3": "..."
}
```

Do not include both `mllm_questions` and `Q1`-`Qn`. For now use only numbered `Q1`, `Q2`, ... keys.

## Prompt Writing Requirements

For each metric, keep these rules unless the metric plan explicitly changes them:

- Follow the sample counts in `docs/benchmark_prompt_plan.md`.
- Keep Chinese and English prompts balanced within each metric.
- Keep T2V and TI2V balanced within each metric unless the metric is intentionally TI2V-only.
- Write prompts for about `8s` of generated video at `1080P`.
- Chinese and English prompts should not be direct translations of each other.
- Prompts should reflect realistic real-world usage scenarios, not abstract metric templates.
- The visible action should be simple enough to complete or remain coherent in eight seconds.
- For talking prompts, use one short utterance, one compact explanation, or one realistic brief speaking moment, not a long dialogue or full paragraph script.
- Every sample must have `video_path`.
- `ti2v` samples must have both `image_prompt` and `image_path`.
- `t2v` samples should set `image_path` to `null`; `image_prompt` can be `null` or empty.
- Keep paths relative, for example `A/A1_Speech_Naturalness/A1_001.mp4`.
- Keep high-level prompt grouping in `prompt_family`; add per-sample tags only when a metric truly needs them for analysis.
- Evaluation questions should match the metric and prompt family. For example, A2 human voice, instrument, pet, and material-event prompts may need different numbered-question wording.

Recommended path pattern:

```text
video_path: A/<MetricId>/<SampleId>.mp4
image_path: A/<MetricId>/<SampleId>.png
```

Example:

```text
A/A1_Speech_Naturalness/A1_001.mp4
A/A1_Speech_Naturalness/A1_001.png
```

## Image Prompt Requirements

`image_prompt` is used only to create a reference image for TI2V generation.

Good image prompts should:

- Describe a clean, realistic visual reference for the video.
- Match the main prompt's person, scene, object, or action.
- Keep the main human subject visible when the metric is human-centric.
- Make the face and mouth visible when the sample may be reused for identity or lip-sync evaluation.
- Avoid readable text, subtitles, logos, watermarks, UI overlays, and posters unless the metric explicitly tests screen text.
- Avoid unnecessary crowding, heavy occlusion, extreme camera motion, or irrelevant objects.
- Avoid adding extra speakers when the sample expects a single speaker.
- Be written as a still-image reference, not as a video instruction.

Example:

```text
写实参考图：小学教室，中近景正面镜头，一个十岁左右的小女孩坐在课桌前举手回答问题，桌上有铅笔盒和练习本；画面只有她作为主要说话人，脸部和嘴部清晰无遮挡，无可读文字、无字幕、无水印。
```

## API Key Setup

Do not write API keys into tracked code.

Put local credentials in `.env.local` at repo root:

```bash
GEMINI_API_KEY=sk-...
GEMINI_BASE_URL=https://apicz.boyuerichdata.com/v1
GEMINI_IMAGE_MODEL=gemini-3.1-flash-image-preview
```

`.env.local` is ignored by git. The image generation shell script loads it automatically.

## Generate Images

Generate all missing TI2V images for one prompt JSON:

```bash
sh scripts/generate_images_gemini.sh \
  --prompt-json data/prompts/A/A2_Timbre_Correctness.json
```

Run in parallel to make API requests faster:

```bash
PARALLEL_WORKERS=4 sh scripts/generate_images_gemini.sh \
  --prompt-json data/prompts/A/A2_Timbre_Correctness.json
```

Generate only selected sample ids:

```bash
PARALLEL_WORKERS=4 sh scripts/generate_images_gemini.sh \
  --prompt-json data/prompts/A/A2_Timbre_Correctness.json \
  --ids 13-24,37-48
```

Preview what would be generated without calling the API:

```bash
DRY_RUN=1 sh scripts/generate_images_gemini.sh \
  --prompt-json data/prompts/A/A2_Timbre_Correctness.json
```

Regenerate existing images:

```bash
PARALLEL_WORKERS=4 sh scripts/generate_images_gemini.sh \
  --prompt-json data/prompts/A/A2_Timbre_Correctness.json \
  --overwrite
```

The script automatically:

- Reads `image_prompt` and `image_path`.
- Selects TI2V samples by default.
- Skips existing image files unless `--overwrite` is used.
- Retries transient API failures such as `429`, `500`, `502`, `503`, and `504`.
- Writes response summaries under `outputs/generated/image_api_responses/<metric_id>/`.

If generation fails, check:

```text
outputs/generated/image_api_responses/<metric_id>/summary.json
outputs/generated/image_api_responses/<metric_id>/failures.jsonl
```

## Check Image Completion

Quick check for a metric:

```bash
python3 - <<'PY'
import json
from pathlib import Path

prompt_json = Path("data/prompts/A/A2_Timbre_Correctness.json")
image_root = Path("data/image")
data = json.loads(prompt_json.read_text(encoding="utf-8"))
samples = data["samples"]

needed = [s for s in samples if s.get("image_path")]
missing = [s["image_path"] for s in needed if not (image_root / s["image_path"]).exists()]

print("required:", len(needed))
print("existing:", len(needed) - len(missing))
print("missing:", len(missing))
for path in missing:
    print(path)
PY
```

## Video Generation Overview

Images are only reference assets. The video generation wrappers read the same prompt JSON.

The current prompt set assumes 8-second 1080P outputs. LTX generates `1920x1088` and crops to `1920x1080`; daVinci should be configured to generate 8-second 1080P videos on the server side.

LTX-2:

```bash
PARALLEL_WORKERS=8 sh scripts/generate_videos_ltx.sh \
  --prompt-json data/prompts/A/A2_Timbre_Correctness.json
```

daVinci-MagiHuman:

```bash
PARALLEL_WORKERS=8 sh scripts/generate_videos_davinci.sh \
  --prompt-json data/prompts/A/A1_Speech_Naturalness.json
```

Both wrappers use simple data parallelism by default: one worker per GPU, each worker gets a different shard, so the same sample should not be generated repeatedly.

## Git Rules

Commit prompt JSON and source code:

```text
data/prompts/**/*.json
src/**
scripts/*.sh
docs/**
```

Do not commit generated local artifacts:

```text
data/image/
data/videos/
outputs/
.env.local
```

Before pushing, check:

```bash
git status --short
git diff --cached --name-only
```

If images accidentally become tracked, remove them from the Git index but keep local files:

```bash
git rm --cached -r data/image
```

## Common Mistakes

- Using the old JSON list format for new metrics.
- Writing `video_name` instead of `video_path`.
- Using absolute media paths inside prompt JSON.
- Forgetting `image_path` for TI2V samples.
- Adding readable text into image prompts when the metric is not testing text.
- Making Chinese and English prompts direct translations.
- Reusing the same question set for prompt families that test different audio sources.
- Committing generated images, videos, API responses, or local keys.
