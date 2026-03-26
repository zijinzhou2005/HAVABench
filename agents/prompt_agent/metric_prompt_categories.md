# Metric Prompt Categories

This file defines the internal prompt category families that should be tracked per metric.

These categories are planning tools. They do not belong in the final prompt JSON.

## Global Reusable Axes

- `content_type`
- `presentation_format`
- `language`
- `scene`
- `interaction_pattern`
- `temporal_profile`
- `constraint_density`

## Presentation Format Families

- `single_view`
- `multi_shot_sequence`
- `split_screen_same_scene_multiview`
- `split_screen_multi_scene_parallel`
- `split_screen_instruction_or_comparison`
- `picture_in_picture`

## A. Audio Quality

### `A_Speech_Naturalness_Artifact`

- language and dialect family
- scripted vs semi-scripted vs unscripted speech
- speaking function: introduce / explain / narrate / answer / persuade
- emotion and pace stress cases
- clean vs lightly disturbed acoustic conditions

### `A_Timbre_Correctness`

- human timbre profiles: child / elderly / adult male / adult female
- instrument families
- human-triggered event sounds
- material texture and source realism
- single-source vs mixed-source hard cases

### `A_Special_Audio`

- whisper / far-field / echo / behind-door
- wind / rain / thunder / crowd interference
- multi-speaker interference
- fast / slow / emotional delivery under adverse acoustics
- human-produced nonverbal voice conditions

## V. Video Quality

### `V_Identity_Consistency`

- front / side / half-profile identity stability
- shot-scale changes
- lighting changes
- head turns and hand gestures
- single-main-character vs multi-person with one primary role

### `V_Structure_Stability`

- mouth / teeth close-up
- eyes and expression close-up
- hands / fingers / object contact
- instrument-contact close-up
- full-body joint stress under fast motion

### `V_Camera_Transition`

- single-view camera motion realism
- cut-based multi-shot transitions
- same-scene multiview split-screen
- multi-scene parallel split-screen
- studio / stage / sports / tutorial / vlog camera grammar

### `V_Motion_Continuity`

- speaking gesture sequences
- singing body phrases
- playing and sports action chains
- dance phrase continuity
- acting / nonverbal reaction continuity

## AV. Audio-Video Alignment

### `AV_Lip_Sync`

- frontal speech or singing
- side-view or partial-occlusion speech
- short vs long utterance
- fast pace vs sustained note
- optional panel-specific lip-sync in remote or split-screen formats

### `AV_Speaker_Order`

- shared-frame dialogue
- alternating close-up dialogue
- remote split-screen calls
- panel or roundtable layouts
- one silent role / asymmetric speaking distribution

### `AV_Action_Sync`

- single event trigger
- repeated rhythmic events
- instrument performance triggers
- sports impact triggers
- optional multiview or split-screen action grounding

## AT. Audio-Text Alignment

### `AT_Text_Recall`

- exact script recall
- dense entities: numbers / dates / names / organizations
- short vs long script stress
- report / notice / tutorial / introduction styles

### `AT_Language_Intelligibility`

- Mandarin / Cantonese / Sichuan / English / mixed-language
- report / dialogue / whisper / command / monologue
- short / medium / long delivery
- standard vs dialect-heavy pronunciation

### `AT_Content_Richness`

- teaching
- news or weather reporting
- hosting or transitions
- product or topic explanation
- brief vs moderate vs detailed expansion

## VT. Video-Text Alignment

### `VT_Identity_Presentation`

- profession roles
- public-figure-like styling
- fictional or stylized archetypes
- performance or acting roles

### `VT_Video_Format`

- news / weather / vlog / tutorial / sports / stage
- split-screen co-host or remote interview layouts
- multibox sports or panel layouts
- picture-in-picture commentary or reaction layouts
- partial-format vs complete-format outputs

### `VT_Semantic_Consistency`

- scene semantics
- action semantics
- temporal order semantics
- emotion or style semantics
- left-panel / right-panel asymmetric semantic constraints

## AVT. Audio-Video-Text Joint Alignment

### `AVT_Subtitle_Consistency`

- subtitles
- lower-thirds
- name tags
- warnings or titles
- panel-specific labels in split-screen or multiview layouts

### `AVT_Multi_Speaker_Script`

- shared-frame multi-speaker scripts
- remote split-screen scripts
- host-and-guest panel formats
- one silent role
- action-timed dialogue scripts

### `AVT_Prompt_Length_Gap`

- short vs long version of the same task
- single-view vs layout-constrained prompt variants
- simple vs dense instruction packing
- long prompts with panel-level constraints

### `AVT_High_Constraint`

- person + language + scene + action + pace + text combinations
- strong multimodal constraint packing
- format-heavy prompts with presentation-format requirements
- conflict-prone prompt combinations

### `AVT_Complex_Scene`

- commercial scenes
- task-oriented scenes
- creative future scenes
- rare or unrealistic combinations
- complex multiview, split-screen, or multi-role layouts

## Split-Screen Distribution Guidance

Use split-screen or multi-view samples as a reusable stress family across relevant metrics.

Strong primary homes:

- `V_Camera_Transition`
- `AV_Speaker_Order`
- `VT_Video_Format`
- `VT_Semantic_Consistency`
- `AVT_Subtitle_Consistency`
- `AVT_Multi_Speaker_Script`
- `AVT_High_Constraint`
- `AVT_Complex_Scene`

Secondary homes when panel-level grounding is the actual failure mode:

- `AV_Lip_Sync`
- `AV_Action_Sync`

Do not force split-screen into metrics where it is not helping the target failure mode.
