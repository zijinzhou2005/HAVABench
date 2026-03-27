# Prompt Agent Handoff

This file is the fastest cross-machine handoff for a new agent.

## What This Folder Is

`agents/prompt_agent/` is the working control center for HAVABench prompt production.

The main files are:

- [README.md](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\README.md): folder entry
- [rules.md](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\rules.md): hard rules and workflow
- [metric_dimention.md](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\metric_dimention.md): user-facing metric coverage record
- [scripts/README.md](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\scripts\README.md): script map
- `ledgers/`: exact per-metric coverage summaries when they exist

## What Has Been Completed

Completed prompt JSON files in the current benchmark flow:

- `V_Structure_Stability`
- `V_Camera_Transition`
- `V_Motion_Continuity`
- `AV_Lip_Sync`
- `AV_Speaker_Order`
- `AV_Action_Sync`
- `AT_Text_Recall`
- `AT_Language_Intelligibility`
- `AT_Content_Richness`

Exact ledgers currently exist for:

- `V_Structure_Stability`
- `V_Camera_Transition`
- `V_Motion_Continuity`
- `AV_Lip_Sync`
- `AV_Speaker_Order`
- `AV_Action_Sync`
- `AT_Text_Recall`
- `AT_Language_Intelligibility`
- `AT_Content_Richness`

## What Is Out Of Scope For Now

Do not treat these as the current working target:

- `A.*`
- `V1 = V_Identity_Consistency`
- `data/prompts/talking/`

Reason:

- `A.*` and `V1` are on the user's other machine and will be merged later
- `talking/` is only a loose legacy reference, not the current source of truth

## Current Production Rules

- One metric at a time unless the user explicitly asks otherwise.
- Default to `40` prompts per metric.
- Ask the user before expanding to `60` or `80`.
- Every metric must include both Chinese and English coverage.
- Default to `3` MLLM questions per prompt.
- Use `4-5` only when the prompt genuinely has denser constraints or more timing stages.
- MLLM questions are written in English.
- Final prompt JSON stays minimal:
  - `id`
  - `video_name`
  - `prompt`
  - `Q1...Qn`

## Content And Format Axes

Content types:

- `Talking`
- `Singing`
- `Dancing`
- `Playing`
- `Nonverbal`
- `action`
- `acting`

Presentation formats currently in use:

- `single_view`
- `shared_frame`
- `panel_layout`
- `multi_shot_sequence`
- `split_screen_same_scene_multiview`
- `split_screen_multi_scene_parallel`
- `split_screen_instruction_or_comparison`
- `picture_in_picture`

Important:

- split-screen and multi-view are presentation formats, not content types
- they should be distributed across relevant metrics instead of becoming a standalone content bucket

## Existing Scripts

- [assign_ids_and_video_names.py](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\scripts\assign_ids_and_video_names.py): fills `id` and `video_name`
- [validate_prompt_json.py](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\scripts\validate_prompt_json.py): schema and count validator
- [generate_av_prompts.py](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\scripts\generate_av_prompts.py): regenerates AV prompt family and ledgers
- [generate_at_prompts.py](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\scripts\generate_at_prompts.py): regenerates AT prompt family and ledgers

## Recommended Next Step For A New Agent

1. Read [rules.md](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\rules.md).
2. Read [metric_dimention.md](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\metric_dimention.md).
3. Check whether the next target metric already has a ledger in `ledgers/`.
4. If it does not, create one before writing prompts.
5. Write or regenerate the metric JSON.
6. Run the helper scripts.
7. Report exact counts, language split, question-count distribution, and any hard-case additions.

## Where To Continue

The next unfinished families after AT are:

- `VT_Identity_Presentation`
- `VT_Video_Format`
- `VT_Semantic_Consistency`
- `AVT_Subtitle_Consistency`
- `AVT_Multi_Speaker_Script`
- `AVT_Prompt_Length_Gap`
- `AVT_High_Constraint`
- `AVT_Complex_Scene`

Use [metric_dimention.md](C:\Users\zzj\Desktop\repos\HAVABench\agents\prompt_agent\metric_dimention.md) as the planning source before touching any of them.
