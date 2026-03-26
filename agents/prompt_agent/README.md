# Prompt Agent

## Purpose

`prompt_agent` is responsible for building and maintaining prompt files for HAVABench.

It does four things:

1. plans prompt coverage for one metric at a time
2. writes prompts and metric-specific MLLM questions
3. tracks internal prompt categories before delivery
4. uses scripts to automate repetitive JSON work

## Sources Of Truth

Read these first:

1. [agents/prompt_agent/benchmark_prompt_spec.md](./benchmark_prompt_spec.md)
2. [agents/prompt_agent/current_metric_registry_zh.md](./current_metric_registry_zh.md)
3. [agents/prompt_agent/metric_prompt_categories.md](./metric_prompt_categories.md)
4. [agents/prompt_agent/prompt_category_ledger_template.md](./prompt_category_ledger_template.md)
5. [agents/prompt_agent/scripts/README.md](./scripts/README.md)

Repo-level redirect only:

- [docs/3.1-evaluation-metrics.md](../../docs/3.1-evaluation-metrics.md) is now a lightweight pointer to the `prompt_agent` docs.

Legacy reference only:

- `data/prompts/talking/` is old reference material. Do not treat it as schema or generation policy.

## Non-Negotiable Rules

- Work one metric at a time.
- Default target is 40 prompts per metric.
- Ask the user before expanding a metric to 60 or 80.
- Cover both Chinese and English inside each metric.
- Final prompt JSON stays flat:
  - `id`
  - `video_name`
  - `prompt`
  - `Q1...Qn`
- Do not add planning tags such as `language`, `scene`, `difficulty`, or category labels to final JSON.
- MLLM questions are in English.
- Default to 3 questions per prompt.
- Use 4-5 questions only when the prompt has meaningfully denser constraints, more temporal phases, multiple people, or multi-shot structure.
- Question style should be near yes/no judgment, not open-ended essay prompts.
- All questions use the same answer scale:
  - `A. Fully meets the criterion`
  - `B. Mostly meets the criterion`
  - `C. Does not meet the criterion`

## Content Type vs Presentation Format

Do not mix these two axes.

Content types:

- `Talking`
- `Singing`
- `Dancing`
- `Playing`
- `Nonverbal`
- `action`
- `acting`

Presentation formats:

- `single_view`
- `multi_shot_sequence`
- `split_screen_same_scene_multiview`
- `split_screen_multi_scene_parallel`
- `split_screen_instruction_or_comparison`
- `picture_in_picture`

Split-screen and multi-view are not standalone content types. They are reusable stress families that should be distributed into relevant metrics.

## Workflow

1. Open `benchmark_prompt_spec.md`.
2. Open `current_metric_registry_zh.md`.
3. Open the metric entry in `metric_prompt_categories.md`.
4. Create a metric-specific category ledger using `prompt_category_ledger_template.md`.
5. Decide the category mix for the current metric.
6. Generate prompts.
7. Write metric-specific MLLM questions for each prompt.
8. Run the helper scripts:
   - `assign_ids_and_video_names.py`
   - `validate_prompt_json.py`
9. Report deviations to the user if the metric needs more than 40 prompts or more than the usual number of 4-5 question items.

## Metric Category Ledger

Every metric should have an internal coverage plan before final delivery.

The ledger does not go into the JSON file. It is a planning artifact used to check:

- category coverage
- Chinese / English balance
- hard-case coverage
- split-screen or multi-view coverage when relevant
- whether the metric is overusing safe, generic samples

## Scripts

Before using any script, read [agents/prompt_agent/scripts/README.md](./scripts/README.md).

### `scripts/assign_ids_and_video_names.py`

Use this after prompts are written if the file is missing `id` and `video_name`, or if entries were reordered.

Example:

```bash
python agents/prompt_agent/scripts/assign_ids_and_video_names.py data/prompts/V/V_Camera_Transition.json
```

### `scripts/validate_prompt_json.py`

Use this to check schema, counts, question counts, duplicate prompts, language balance summary, and `video_name` consistency.

Example:

```bash
python agents/prompt_agent/scripts/validate_prompt_json.py data/prompts/V/V_Camera_Transition.json --expect-count 40
```

## Current Practical Policy For Split-Screen / Multi-View

The strongest direct homes are:

- `V_Camera_Transition`
- `AV_Speaker_Order`
- `VT_Video_Format`
- `VT_Semantic_Consistency`
- `AVT_Subtitle_Consistency`
- `AVT_Multi_Speaker_Script`
- `AVT_High_Constraint`
- `AVT_Complex_Scene`

Optional but useful when the prompt truly depends on panel-level grounding:

- `AV_Lip_Sync`
- `AV_Action_Sync`

## Delivery Reminder

Final delivery should mention:

- what metric was completed
- total prompt count
- question-count distribution
- any meaningful split-screen or multi-view additions
- any places where the metric still feels under-covered
