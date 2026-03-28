# A Dimension Evaluation

This note fixes the evaluation rule for the audio-only `A` dimension and the first rigorous expert pipeline for `A_Speech_Naturalness_Artifact`.

## 1. Hard Rule

- Any `A`-dimension evaluation must be audio-only.
- The evaluated video file is only a transport container for extracting waveform audio.
- Expert models for `A` must not inspect frames.
- MLLM judging for `A` must receive audio only, not video.

## 2. First Target Metric

Metric:

- `A_Speech_Naturalness_Artifact`

Current prompt coverage:

- Chinese `20` + English `20`
- casual self-introduction
- classroom explanation
- office explanation / meeting speech
- street interview / reporter live update
- emotional comforting / persuasion / memory narration
- opinion / review / structured longer response
- light ambience / far-field / walking-while-speaking / longer utterances

The metric focuses on:

- human-likeness
- continuity and stability
- absence of audible artifacts
- overall natural listening quality

It does **not** score semantic correctness of the spoken content.

## 3. Expert Models

Use three expert components:

1. `NISQA-TTS`
   - role: naturalness / human-likeness of synthetic speech
   - expected official weight file: `nisqa_tts.tar`

2. `NISQA`
   - role: multidimensional artifact proxy
   - use the predicted dimensions:
     - `Noisiness`
     - `Coloration`
     - `Discontinuity`
   - ignore `Loudness` in the final artifact subscore because the prompt set is not explicitly about target loudness control
   - expected official weight file: `nisqa.tar`

3. `DNSMOS`
   - role: supplementary overall speech quality proxy
   - use `p808_mos` as the reported DNSMOS percentage anchor
   - keep `mos_sig / mos_bak / mos_ovr` as diagnostics

## 4. Percent Conversion

All MOS-like outputs are converted to a 0-100 scale with:

```text
percent_100 = 100 * (clip(score, 1, 5) - 1) / 4
```

This applies to:

- `NISQA-TTS naturalness`
- `NISQA noisiness`
- `NISQA coloration`
- `NISQA discontinuity`
- `DNSMOS p808_mos`

## 5. Subscores

### Naturalness

```text
naturalness_100 = percent(NISQA-TTS naturalness)
```

### Artifact-Freeness

Use only the three artifact-relevant NISQA dimensions:

```text
artifact_100 =
  0.40 * discontinuity_100 +
  0.30 * noisiness_100 +
  0.30 * coloration_100
```

Rationale:

- `Discontinuity` is weighted highest because the prompt questions explicitly emphasize stitching, abrupt breaks, jumps, and local dropouts.
- `Noisiness` and `Coloration` cover buzzing, popping, metallic sound, hollow resonance, and other local degradations.

### DNSMOS Supplement

```text
dnsmos_quality_100 = percent(DNSMOS p808_mos)
```

## 6. Final Metric Score

```text
A_Speech_Naturalness_Artifact_100 =
  0.50 * naturalness_100 +
  0.35 * artifact_100 +
  0.15 * dnsmos_quality_100
```

Rationale:

- `0.50` for naturalness because the metric fundamentally targets whether the speech sounds human and naturally spoken.
- `0.35` for artifact-freeness because audible discontinuity and distortion are the second major failure mode.
- `0.15` for DNSMOS because it is a useful supplementary overall quality proxy but should not dominate the synthetic-speech naturalness judgment.

## 7. Paper Reporting

For the paper, report all three plus the final score, all on 0-100 scale:

- `NISQA-TTS Naturalness@100`
- `NISQA Artifact-Freeness@100`
- `DNSMOS Quality@100`
- `A_Speech_Naturalness_Artifact@100`

Recommended method note:

- all `A`-dimension judges use audio only
- waveform extracted from the benchmark video container
- `NISQA-TTS`, `NISQA`, and `DNSMOS` are run on the extracted mono waveform

## 8. Reproducibility Notes

Current code supports two NISQA setup modes:

- explicit local paths
- auto-download into a cache directory

Explicit local-path configuration:

- `NISQA_REPO_DIR`
- `NISQA_PYTHON_BIN`
- `NISQA_MODEL_PATH`
- `NISQA_TTS_MODEL_PATH`

Equivalent CLI flags exist in `src/evaluate.py`.

Python package installation policy:

- use `pip` directly
- do not rely on `conda install` for the runtime libraries
- install base packages from `requirements.txt`
- for the current default GPU setup, install:
  - `torch==2.8.0`
  - `torchvision==0.23.0`
  - `torchaudio==2.8.0`
  - official CUDA `12.8` wheels via PyTorch index
  - `torchmetrics==1.7.3`

Auto-download defaults:

- enabled by default in `src/evaluate.py`
- official source: `gabrielmittag/NISQA`
- default local asset dir: `models/expert_assets`
- default ref: `master`

Relevant CLI flags:

- `--auto-download-experts/--no-auto-download-experts`
- `--expert-asset-dir`
- `--nisqa-repo-ref`

Current scope of automation:

- code can auto-download the official NISQA repo snapshot and weight files
- code does not auto-install the repo's Python dependencies
- if the runtime environment misses packages such as `librosa`, `run_predict.py` will fail with the captured subprocess error

Output layout:

- each evaluation run writes to `outputs/<video_model_name>/<judge_label>/<targets>/<run_name>/`
- if `--run-name` is not provided, `run_name` defaults to a timestamp such as `20260328_153000`

The initial pipeline is intentionally conservative:

- only `A_Speech_Naturalness_Artifact` uses the full three-model composite
- other `A` metrics can be upgraded later with separate specs
