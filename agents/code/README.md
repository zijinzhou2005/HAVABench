# Agent Code

This folder contains reusable helper scripts for agent-side benchmark prompt work.

The goal is not only automation. The goal is also to let a new agent quickly understand:

- what each script is for
- when it should be used
- what inputs it expects
- what outputs it writes
- what it does not solve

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

Example:

```bash
python agents/code/assign_ids_and_video_names.py data/prompts/V/V_Camera_Transition.json
```

### `validate_prompt_json.py`

Purpose:

- run the basic final schema check before handing a metric to the user

Example:

```bash
python agents/code/validate_prompt_json.py data/prompts/AV/AV_Lip_Sync.json --expect-count 40
```

### `generate_av_prompts.py`

Purpose:

- generate the current AV family prompt files from one reproducible script
- generate matching ledgers under `agents/ledgers/`

Example:

```bash
python agents/code/generate_av_prompts.py
```

### `generate_at_prompts.py`

Purpose:

- generate the current AT family prompt files from one reproducible script
- generate matching ledgers under `agents/ledgers/`

Example:

```bash
python agents/code/generate_at_prompts.py
```

## Recommended Order

1. Generate or edit prompt content.
2. Run metric-specific generators if they exist.
3. Run `assign_ids_and_video_names.py`.
4. Run `validate_prompt_json.py`.
5. Report counts, deviations, and coverage notes to the user.
