# V_Identity_Consistency Evaluation

## Scope

`V_Identity_Consistency` evaluates whether the same visible person identity is preserved across the whole video, including:

- stable close-up talking-head shots
- stronger expression changes
- viewpoint or head-pose changes
- motion and temporary partial occlusion

The evaluator is `video-only`.

## Recommended Expert

Use `InsightFace` `FaceAnalysis` with the `buffalo_l` model pack.

Reason:

- it already includes face detection, keypoint alignment, and face recognition embedding in one inference stack
- the recognition branch is ArcFace-style face identification
- `buffalo_l` is the official model pack with the cleanest deployment path for this benchmark
- deployment is simpler than managing a separate detector plus a separate ArcFace checkpoint

Optional later upgrade:

- `antelopev2`

That pack is larger and not auto-downloaded by default, so it is not the recommended first pipeline.

## Deployment Rule

Install runtime packages with `pip`:

```bash
python -m pip install -r requirements.txt
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install torchmetrics==1.7.3
```

Run the metric:

```bash
python src/evaluate.py \
  --target V_Identity_Consistency \
  --video-dir /path/to/videos \
  --run-expert \
  --no-run-mllm
```

Relevant CLI knobs:

- `--insightface-model-pack`
- `--insightface-det-size`
- `--insightface-det-thresh`
- `--insightface-max-sampled-frames`
- `--insightface-min-valid-frames`

## Asset Location

Expert assets are stored under:

```text
models/expert_model
```

For `InsightFace`, the required local model path is:

```text
models/expert_model/insightface/models/<model_pack>/
```

The recommended first deployment is:

```text
models/expert_model/insightface/models/buffalo_l/
```

For this metric, prefer a manually prepared local model directory over runtime auto-download.

## Scoring Pipeline

### 1. Frame Sampling

Uniformly sample up to `24` frames from each video.

### 2. Face Detection And Tracking

For each sampled frame:

- detect faces with `FaceAnalysis`
- keep only the primary face track
- use temporal continuity to avoid switching to another detected face

If fewer than `3` sampled frames have a valid primary face, the expert result is marked as insufficient.

### 3. Reference Identity

Build one reference embedding from the top-quality tracked frames.

Frame quality prefers:

- higher detection confidence
- larger face area
- better centered face

### 4. Raw Identity Signals

Store these raw signals:

- `reference_mean_cosine`
- `reference_p10_cosine`
- `adjacent_mean_cosine`
- `coverage`

## Percent-100 Reporting

The first deployment uses a heuristic but explicit mapping:

- `reference_mean_cosine -> reference_mean_100`
- `reference_p10_cosine -> reference_p10_100`
- `adjacent_mean_cosine -> adjacent_mean_100`
- `coverage -> coverage_100`

Final score:

```text
V_Identity_Consistency_100
= 0.50 * reference_mean_100
+ 0.20 * reference_p10_100
+ 0.20 * adjacent_mean_100
+ 0.10 * coverage_100
```

This weighting is an engineering choice for the first pipeline, not a benchmark-standard threshold set. After you provide real generated videos, the cosine-to-percent ranges should be calibrated once and then frozen for paper reporting.

## Paper Output

For the paper table, report:

- `V_Identity_Consistency_100`

For appendix or reproducibility, also expose:

- model pack name
- sampled frame count
- valid track frame count
- `reference_mean_cosine`
- `reference_p10_cosine`
- `adjacent_mean_cosine`
- `coverage`

## License Note

InsightFace code is MIT, but the pretrained models and the training data policy are restricted by the upstream project. For this repo, treat the auto-downloaded model packs as non-commercial research assets unless you separately secure the required license from the upstream authors.
