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

### `generate_remaining_prompts.py`

Purpose:

- generate the current remaining `V` / `VT` / `AVT` prompt files reproducibly
- finalize `V_Identity_Consistency`
- generate matching ledgers under `agents/ledgers/`

Example:

```bash
python agents/code/generate_remaining_prompts.py
```

### `expand_prompt_coverage.py`

Purpose:

- expand already-finished metrics with extra hard cases instead of regenerating the whole file
- target current coverage gaps such as `2x2` four-panel calls, dual live-site layouts, sports sync, and harder multi-window prompts
- keep reruns safe by replacing the same new prompts instead of duplicating them

Example:

```bash
python agents/code/expand_prompt_coverage.py
```

### `migrate_metric_ids_and_a1_package.py`

Purpose:

- one-off migration helper for old metric IDs and old prompt package names
- kept here for traceability, not as a public user command

### `show_repo_structure.py`

Purpose:

- local inspection helper for printing a shallow repository tree
- useful for agent handoff, not part of the benchmark runtime

## Recommended Order

1. Generate or edit prompt content.
2. Run metric-specific generators if they exist.
3. Run `assign_ids_and_video_names.py`.
4. Run `validate_prompt_json.py`.
5. Report counts, deviations, and coverage notes to the user.
