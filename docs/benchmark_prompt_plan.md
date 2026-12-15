# HAVABench Prompt Plan

This document records the current full-benchmark prompt design used by `data/prompts/**.json`.

The runtime prompt packages are stored directly under `data/prompts/**.json`, which is the source of truth used by server-side generation and evaluation agents. A1 and A2 are hand-tuned template metrics: A1 for speech-quality/intelligibility questions, and A2 for natural audio-only timbre/source prompts.

## Runtime Shape

- `20` metrics.
- Variable sample counts by metric.
- `1352` samples total.
- All prompt packages use the minimal runtime schema: `metric_id`, `version`, `samples`.
- Each sample keeps generation/evaluation fields only: neutral prompt, model-specific prompts, image/video paths, and `Q1...Qn`.
- Question counts are metric-specific: compact metrics use 3--4 questions, the heavier motion/dense metrics use 5 questions, and broad AVT metrics are kept short but stress multiple abilities jointly.
- Exact spoken text is intentionally limited. It is used when lexical evidence is part of the metric, such as A1, AT1, AT2, AV1, and AV2. Video-only metrics, AV3, and AT3 avoid fixed wording unless speech itself is the target behavior.

## Balance

- Counts are higher for broad or high-priority metrics. AVT metrics receive the most samples because they test full multimodal composition, visible text, format fidelity, rare-scene coherence, dense prompt following, and UI/screen reconstruction.
- Every metric remains balanced across Chinese/English. Most metrics are balanced across T2V/TI2V.
- `VT1_Subject_Scene_Grounding` is intentionally T2V-only because it evaluates subject and background grounding without a reference image.
- `VT2_Scene_Motion_Ability_TI2V` is intentionally TI2V-only because it evaluates whether a reference image can be animated into a coherent video.
- T2V and TI2V samples may share semantic content, roles, scenes, or prompt families, but their prompt wording is mode-aware. In mixed T2V/TI2V JSON files, all T2V samples are placed first and all TI2V samples follow in paired order: for a 48-sample metric, sample 1 and sample 25 are semantically matched. TI2V prompts explicitly tell the generator to use the provided reference image as the visual starting point and preserve the subject, outfit, key props, background layout, and composition before animating the requested change.

## Sample and Question Counts

| Metric | Samples | Questions/sample |
| --- | ---: | ---: |
| A1 Speech Quality and Intelligibility | 108 | 4 |
| A2 Timbre Correctness | 64 | 3 |
| V1 Visual Temporal Consistency | 48 | 4 |
| V2 Structural Integrity and Artifacts | 60 | 4 |
| V3 Motion Continuity | 48 | 4 |
| AV1 Lip Sync | 60 | 3 |
| AV2 Speaker Attribution and Turn-Taking | 48 | 3 |
| AV3 Action Sync | 76 | 3 |
| AT1 Text Recall | 60 | 4 |
| AT2 Language Intelligibility | 72 | 4 |
| AT3 Contextual Speech Appropriateness | 48 | 3 |
| VT1 Subject and Scene Grounding (T2V) | 60 | 4 |
| VT2 Scene Motion Ability (TI2V) | 60 | 5 |
| VT3 Prompt Following | 60 | 4 |
| VT4 Camera Control | 48 | 4 |
| AVT1 In-Video Text Consistency | 84 | 4 |
| AVT2 Format Fidelity | 72 | 4 |
| AVT3 Fictional or Rare Scene Coherence | 72 | 4 |
| AVT4 Dense Prompt Compliance | 120 | 5 |
| AVT5 UI and Screen Layout Reconstruction | 84 | 4 |

## Metric Boundaries

- A1 tests both clean ordinary speech and lightly challenging speech or delivery conditions. It avoids severe acoustic cases that are hard for humans to judge reliably; clean/light-stress sub-scores can be reported in the supplement.
- A2 tests source timbre, not overall speech quality. It now includes a small set of human-performed instrument-technique and material-contrast samples, but remains audio-only and MLLM-dominant; DNSMOS is not routed for A2 because high MOS does not imply correct timbre.
- Exact long-form recall remains AT1, language/dialect identity remains AT2, and multi-speaker turn-taking remains AV2. A1 only uses specified spoken lines to make word-level intelligibility and pronunciation errors judgeable.
- AT1 owns exact spoken text recall.
- AT3 owns scenario-appropriate free speech without exact wording, such as whether a weather segment actually sounds like a weather forecast or a street-interview answer actually answers the interview prompt.
- AT2 owns language, dialect, accent, code-switching, and language intelligibility. It explicitly covers Mandarin, English, Cantonese, French, German, other European languages, Chinese varieties, accents, and tempo/emotion changes.
- AV1 owns lip sync even when the visual prompt resembles A1 talking prompts.
- AVT1 owns visible in-video text: subtitles, blackboard text, signs, posters, labels, notes, titles, and lower thirds.
- AVT metrics are comprehensive stress tests, so overlap with earlier single-capability metrics is expected. Their purpose is to test whether audio, video, text, timing, visible-text, format, and interaction abilities degrade under harder joint prompts.
- AVT4 owns high-density prompts; it should not absorb every difficult sample from other metrics unless the prompt has many simultaneous constraints. A small timeline-script subset uses explicit 0--2s, 2--4s, 4--6s, and 6--8s stages to test fine-grained temporal scripting, and a small offscreen-reaction subset tests whether dense prompts remain coherent when an unseen sound interrupts a human speaker.

## Prompt Families

| Metric | Prompt families |
| --- | --- |
| A1 Speech Quality and Intelligibility | clean daily talking; professional explainer; self-recorded media; mild ambient talking; speaker-style variety; structured sentence flow; whisper and low volume; far-field room speech; echo/reverberant space; outdoor wind/weather; overlap/crowd interference; emotional or extreme-rate speech |
| A2 Timbre Correctness | human age voice timbre; professional voice timbre; singing voice timbre; instrument timbre; instrument technique timbre; material event timbre; material contrast timbre; animal or object source timbre |
| V1 Visual Temporal Consistency | person/scene/object consistency; expression appearance consistency; viewpoint reappearance; occlusion reappearance; clothing/prop anchors; long-range visual consistency |
| V2 Structural Integrity and Artifacts | face/mouth artifacts; wide-mouth face artifacts; hand/finger/object integrity; body joints; body-object contact; fine-detail visual artifacts |
| V3 Motion Continuity | single gesture flow; dance phrase; instrument motion; object interaction; sports action chain; walking/spatial path |
| AV1 Lip Sync | front talking; side view; singing; pause/silence; fast syllables; partial occlusion |
| AV2 Speaker Attribution and Turn-Taking | two-person turn-taking; interruption/pause; split-screen dialogue; group discussion; silent listener control; offscreen vs visible speaker |
| AV3 Action Sync | percussive hand actions; instrument actions; mechanical object actions; dance rhythm; sports contact; continuous action sounds; multi-event human-triggered sound chains; offscreen sound reaction |
| AT1 Text Recall | word-level recall; sentence recall; number/date/name recall; instruction order; fast speech recall; brief paragraph recall |
| AT2 Language Intelligibility | multilingual core; Chinese varieties; European languages; code-switching; accent/pronunciation; tempo/emotion stability |
| AT3 Contextual Speech Appropriateness | street-interview answer; weather forecast brief; classroom/tutorial explanation; field report update; service/product pitch; casual vlog commentary |
| VT1 Subject and Scene Grounding (T2V) | profession identity; public-persona-like style; fictional role; host/performer; athlete/sport role; format-conditioned identity |
| VT2 Scene Motion Ability (TI2V) | subtle head/face motion; speaking hand gestures; hand-object interaction; pose-to-body action; short route/space motion; background state transition |
| VT3 Prompt Following | scene semantics; action semantics; temporal order; style/emotion; key elements; layout semantics |
| VT4 Camera Control | pan/push-in; front-to-overhead or side/low-angle transition; shot-reverse-shot; multi-camera edit; split-screen camera; follow-camera stability and post-cut consistency |
| AVT1 In-Video Text Consistency | subtitle/caption; board writing; road/public sign; poster/label/product text; handwritten note; title/lower third |
| AVT2 Format Fidelity | weather forecast; news broadcast; vlog update; interview segment; dance/fitness tutorial; commercial/sports commentary |
| AVT3 Fictional or Rare Scene Coherence | future-city host; space-station vlog; robot interviewer; medieval modern ad; fictional sports commentary; age/time transformation |
| AVT4 Dense Prompt Compliance | dense identity/scene/action; dense camera/audio/script; dense subtitle/layout/style; dense tutorial; dense multispeaker event; dense environment sound/motion; dense timeline script; dense offscreen sound reaction |
| AVT5 UI and Screen Layout Reconstruction | game HUD; live-stream overlay; phone/app interface; video player/presentation; coding IDE/terminal; dashboard/chart screen |

## Difficulty / Coverage Ladder

Each metric is organized to avoid a flat prompt pool. Some metrics use a true difficulty ladder; others use a coverage ladder where the prompt families move from common cases to rarer or more compositional cases.

| Metric group | Ladder logic |
| --- | --- |
| A1 | clean or mild speech first, then soft speech, moderate distance, light reverberation, light ambience/chatter, and moderate emotion or speaking-rate changes |
| A2 | common human voice timbre first, then singing, instruments, instrument-technique changes, material events, material contrasts, and non-speech source timbre |
| V1 | ordinary person/scene consistency first, then expression, viewpoint, occlusion, prop anchors, and long-range consistency |
| V2 | face/mouth and hand structure first, then full-body joints, contact boundaries, and fine-detail artifacts |
| V3 | simple gesture first, then dance, instrument/object interaction, sports action, and spatial path |
| AV1 | frontal talking first, then side view, singing, pauses, fast syllables, and partial occlusion |
| AV2 | two-person turn-taking first, then interruption, split screen, group order, silent-listener control, and offscreen attribution |
| AV3 | discrete impacts first, then instrument/mechanical actions, rhythm, sports contact, continuous action sounds, ordered sound chains, and offscreen cues that trigger human reactions |
| AT1 | word and sentence recall first, then numbers/names, instruction order, fast speech, and paragraph recall |
| AT2 | common languages first, then Chinese varieties, European languages, code-switching, accent/pronunciation, and tempo/emotion stress |
| AT3 | common scenario speech first, then weather/report/tutorial/pitch/vlog cases where the model must generate relevant speech without an exact script |
| VT1 | common identity/scene grounding first, then public-persona style, fictional roles, performers, sports roles, and format-conditioned identity |
| VT2 | subtle face/head motion first, then speaking gestures, hand-object interaction, body actions, short routes, and larger background transitions |
| VT3 | scene/action following first, then temporal order, style/emotion, key elements, and layout relations |
| VT4 | simple camera motion first, then viewpoint changes, shot-reverse-shot, multi-camera edits, split-screen, and follow-camera stability |
| AVT1 | explicit subtitles first, then board writing, signs, labels, handwriting, and screen/lower-third text |
| AVT2 | familiar broadcast formats first, then vlog/interview, tutorials, and commercial or sports commentary |
| AVT3 | unusual but structured settings first, then rare identity/world combinations and time/age transformation |
| AVT4 | dense identity/scene/action first, then camera/audio/script, text/layout/style, tutorial, multispeaker, environment-motion constraints, explicit 8-second timeline cases, and offscreen-interruption stress cases |
| AVT5 | UI layouts cover interactive overlays, app/player screens, IDE/terminal, charts, and game HUDs; final ordering can be tuned after pilot videos |

## Reuse Policy

The current runtime JSON uses separate `video_path` values for every metric. This avoids accidental missing-video dependencies when the server generates one metric at a time.

We still use soft reuse at the planning level: related metrics share comparable roles, scenes, and utterance types, but each metric has its own stress prompt and its own MLLM questions. Within a mixed T2V/TI2V metric, content is paired in the same order across the front T2V block and the back TI2V block, but TI2V text is not copied unchanged from T2V; it is phrased as an image-conditioned generation request. After a pilot run, hard video reuse can be introduced selectively for:

- A1 clean talking / AV1 clean talking samples, if mouth visibility is sufficient.
- AV2 / AT2 multi-person or code-switching samples.
- V3 / AV3 action sequences, when the action has a clear sound.
- AT1 / AVT1 exact text samples, when the same text is both spoken and visible.
- VT1 / VT3 subject-scene samples, when semantic prompt details are rich enough.

Hard reuse should only be added after checking that the reused video still activates the target metric and does not create metric-sample mismatch.

## Expert Model Policy

Active code-routed experts are deliberately narrow:

- A1: DNSMOS through the speech-quality runner by default; optional `--run-nisqa` adds NISQA-TTS naturalness and NISQA artifact-freeness to form an audio-only composite. ASR confidence or WER/CER can be added later as an auxiliary word-level intelligibility diagnostic.
- V1: InsightFace/ArcFace face-consistency diagnostic. The full V1 score remains MLLM-dominant because background and object consistency are not covered by face embeddings.

Recommended future additions, only if dependencies are stable:

- AV1: SyncNet or AV-HuBERT-style lip-sync score.
- AV3: audio onset + visual motion onset alignment.
- AT1/AT2: ASR transcript WER/CER and language ID.
- AVT1/AVT5: OCR plus prompt/spoken-text matching.

Do not route generic quality scores to metrics where they do not measure the target failure. For example, DNSMOS is not used for A2 timbre correctness.
