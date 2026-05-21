# HAVABench Expert Model Plan

This document records the expert diagnostics that are reliable enough to support HAVABench evaluation. MLLM-as-judge remains the primary score for every metric. Expert models are used as auxiliary signals only when their preconditions are satisfied and their outputs are interpretable.

## Principles

1. Use expert models only for narrow, observable signals: speech quality, ASR recall, OCR text, face identity, lip-sync offset, speaker activity, action onset, motion amount, and reference preservation.
2. Every expert pipeline must report `status`, `coverage`, raw scores, normalized scores, and a `skip_reason` when the sample does not satisfy the model's assumptions.
3. Do not force a score when evidence is missing. For example, skip lip-sync scoring if the mouth is not visible enough; skip face identity scoring if the face track is too short.
4. Expert scores should not replace MLLM judgments unless they are calibrated on human ratings. They are used for diagnostics, ablations, and sanity checks.

## Priority 0: Use in the main benchmark if available

| Scope | Metrics | Expert pipeline | What it measures | Key gates |
| --- | --- | --- | --- | --- |
| Speech quality | A1 | DNSMOS + NISQA/NISQA-TTS | Speech signal quality, background noise, naturalness, discontinuity | Speech must be present; trim leading/trailing silence; resample to 16 kHz |
| Exact speech content | AT1, parts of A1/AT2 | Whisper/FunASR ASR + WER/CER + keyword/entity recall | Whether specified words, numbers, names, and instructions are spoken correctly | Use language-specific normalization; report CER for Chinese and WER for English-like languages |
| Visible text | AVT1, AVT4, AVT5 | PaddleOCR/PP-OCR + temporal text tracking | Text readability, exact string match, flicker, placement stability | Run only on prompts with specified visible text; sample multiple frames |
| Face identity | V1, VT2 | InsightFace face detection/embedding track | Whether the same visible face remains consistent over time or preserved from reference | Require enough valid face frames and stable primary face track |
| Lip sync | AV1, AVT dense talking cases | SyncNet-style lip-sync scoring after face/mouth tracking | Audio-video offset and sync confidence for visible speaking/singing faces | Require visible mouth and speech activity; skip low-coverage side/occlusion cases rather than forcing a bad proxy |

## Priority 1: Implement after the main run if time allows

| Scope | Metrics | Expert pipeline | What it measures | Key gates |
| --- | --- | --- | --- | --- |
| Speaker attribution | AV2 | face tracks + active speaker detection + pyannote diarization | Which visible person is speaking and whether turn order matches the prompt | Works best for non-overlapping speech and clearly visible faces |
| Action-sound timing | AV3, AVT4 | audio onset detection + visual motion/pose/ROI onset | Alignment between claps, taps, instruments, mechanical actions, sports contact, and corresponding sounds | Use prompt-specific ROIs; separate percussive, continuous, and offscreen-reaction cases |
| TI2V motion | VT2 | reference-image similarity + optical flow/pose motion + background stability | Whether the image actually moves while preserving subject and scene | Compare first/reference frame to sampled frames; flag near-static or drifting outputs |
| Motion continuity | V3 | pose/optical-flow trajectories + freeze/jump detection | Stuttering, freezing, teleport-like jumps, broken trajectories | Only score when the requested body/action is visible |
| Camera control | VT4 | shot-boundary detection + global homography/flow estimation | Pan, push-in, viewpoint transition, cut timing, and post-cut spatial consistency | Works better for explicit camera prompts than generic motion |

## Priority 2: Weak auxiliary only

| Scope | Metrics | Expert pipeline | Reason for caution |
| --- | --- | --- | --- |
| Timbre/source classification | A2 | CLAP/BEATs/PaSST-style audio-text/source similarity | Useful for obvious sources, but weak for fine timbre, age, persona, material nuance, and mixed audio |
| Subject/scene grounding | VT1, VT3 | GroundingDINO/YOLO/SAM2 object grounding + CLIP similarity | Reliable for concrete objects and people, weak for roles, professions, scene style, and event order |
| Structural artifacts | V2 | MediaPipe face/hand/pose coverage, landmark jitter, image-quality artifacts | Good for flags, but generated-video artifacts often fool landmark detectors; keep MLLM primary |
| Format fidelity and rare scenes | AVT2, AVT3 | ASR/OCR/shot statistics only | The core judgment is semantic and compositional, so MLLM is the reliable main evaluator |
| UI layout reconstruction | AVT5 | OCR + layout box statistics + optional UI/object detector | Useful for text and layout stability, but generic UI correctness still needs MLLM judgment |

## Recommended reporting

For each metric, report the MLLM score as the main benchmark score. Expert diagnostics should appear as extra columns, sub-tables, or ablation figures:

- `A1`: DNSMOS/NISQA alongside MLLM speech-quality score.
- `AT1`: ASR WER/CER and keyword recall alongside MLLM recall score.
- `AVT1`: OCR exact-match/readability alongside MLLM visible-text score.
- `V1`: InsightFace face-consistency score alongside MLLM temporal-consistency score.
- `AV1`: SyncNet offset/confidence alongside MLLM lip-sync score.
- `AV3` and `VT2`: report onset or motion diagnostics once validated on a pilot subset.

## Implementation notes

- Start with Priority 0 on a small pilot before running all generated videos.
- Save all intermediate tracks: sampled frames, face boxes, mouth crops, OCR boxes, ASR transcripts, diarization segments, audio onsets, and visual onsets.
- Store expert outputs separately from MLLM outputs so failed expert pipelines do not block benchmark scoring.
- Always include a `skip_reason` rather than returning zero for invalid preconditions.

## Current code status

The first server-test version is implemented for DNSMOS/NISQA, Whisper ASR, PaddleOCR, and InsightFace. See `docs/expert_server_quickstart.md` for installation and smoke-test commands. AV1 lip sync, AV2 speaker attribution, AV3 action-sound onset, VT2 TI2V motion, and VT4 camera control remain planned expert diagnostics and should be validated on a small pilot set before being used in the main benchmark tables.
