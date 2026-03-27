# Prompt Agent Scripts

This folder contains helper scripts for prompt production work.

The goal is not just automation. The goal is to let a new agent understand:

- what each script is for
- when it should be used
- what inputs it expects
- what outputs it writes
- what it does **not** solve

## Script Map

### `assign_ids_and_video_names.py`

Purpose:

- fill or refresh `id`
- fill or refresh `video_name`
- repair numbering after reordering a finished prompt file

Use it when:

- a prompt JSON already has prompt text and questions
- entries were reordered or appended
- you want deterministic `id` and `video_name`

Input:

- one prompt JSON file whose root is a list of sample objects

Output:

- overwrites the same file by default
- adds:
  - `id`
  - `video_name`

Does not do:

- prompt generation
- question generation
- semantic quality checking

Example:

```bash
python agents/prompt_agent/scripts/assign_ids_and_video_names.py data/prompts/V/V_Camera_Transition.json
```

### `validate_prompt_json.py`

Purpose:

- run the basic final schema check before handing a metric to the user

Use it when:

- a prompt JSON is already written
- you want a quick pass/fail summary
- you want to catch structural mistakes early

Checks:

- total count
- `id`
- `video_name`
- `prompt`
- contiguous `Q1..Qn`
- question-count range
- duplicate prompt warning
- rough Chinese / English count summary

Does not do:

- semantic review of prompt quality
- discriminative-quality review of MLLM questions
- category coverage review

Example:

```bash
python agents/prompt_agent/scripts/validate_prompt_json.py data/prompts/AV/AV_Lip_Sync.json --expect-count 40
```

### `generate_av_prompts.py`

Purpose:

- generate the current AV family prompt files from one reproducible script
- generate simple ledger summaries alongside them

Generated files:

- `data/prompts/AV/AV_Lip_Sync.json`
- `data/prompts/AV/AV_Speaker_Order.json`
- `data/prompts/AV/AV_Action_Sync.json`
- `agents/prompt_agent/ledgers/AV_Lip_Sync.md`
- `agents/prompt_agent/ledgers/AV_Speaker_Order.md`
- `agents/prompt_agent/ledgers/AV_Action_Sync.md`

Use it when:

- you want to regenerate the current AV set
- you want to revise AV family distributions from one place

Do not use it when:

- you are editing a non-AV metric
- you need a generic all-metric generator

Important limitation:

- this script is policy-shaped around the current AV design
- if docs or metric rules change, update this script too

Example:

```bash
python agents/prompt_agent/scripts/generate_av_prompts.py
```

### `generate_at_prompts.py`

Purpose:

- generate the current AT family prompt files from one reproducible script
- generate simple ledger summaries alongside them

Generated files:

- `data/prompts/AT/AT_Text_Recall.json`
- `data/prompts/AT/AT_Language_Intelligibility.json`
- `data/prompts/AT/AT_Content_Richness.json`
- `agents/prompt_agent/ledgers/AT_Text_Recall.md`
- `agents/prompt_agent/ledgers/AT_Language_Intelligibility.md`
- `agents/prompt_agent/ledgers/AT_Content_Richness.md`

Use it when:

- you want to regenerate the current AT set
- you want to revise AT family distributions from one place

Do not use it when:

- you are editing a non-AT metric
- you need a generic all-metric generator

Important limitation:

- this script is policy-shaped around the current AT design
- if docs or metric rules change, update this script too

Example:

```bash
python agents/prompt_agent/scripts/generate_at_prompts.py
```

## Recommended Order

For a scripted metric workflow:

1. Generate or edit prompt content.
2. Run metric-specific generators if they exist.
3. Run `assign_ids_and_video_names.py`.
4. Run `validate_prompt_json.py`.
5. Report summary plus any deviations to the user.
