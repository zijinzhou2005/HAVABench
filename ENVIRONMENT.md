# Environment Setup

Use `pip` directly for all Python packages.

Recommended Python:

- `Python 3.10`

## 1. Install Base Packages

```bash
python -m pip install -r requirements.txt
```

This file already includes the non-torch runtime for:

- `NISQA` / `NISQA-TTS`
- `InsightFace`
- `onnxruntime-gpu`
- `opencv-python-headless`

## 2. Install Torch For GPU

Default recommendation:

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install torchmetrics==1.7.3
```

Practical recommendation for a GPU machine:

- default to CUDA `12.8` wheels with `torch 2.8.0`
- if your cloud image is tied to another CUDA `12.x` variant, replace `cu128`
  with the matching official PyTorch wheel index

## 3. Expert Assets

`NISQA` repo snapshots and weights are auto-downloaded by default into:

```text
models/expert_model
```

`InsightFace` model packs such as `buffalo_l` should be prepared locally under:

```text
models/expert_model/insightface/models/buffalo_l/
```

This is controlled by:

- `--auto-download-experts`
- `--expert-asset-dir`
- `--nisqa-repo-ref`

For `V_Identity_Consistency`, the recommended path is a manually prepared local model directory rather than runtime auto-download.

## 4. Output Layout

Each evaluation run writes to:

```text
outputs/<video_model_name>/<judge_label>/<targets>/<run_name>/
```

If `--run-name` is not provided, `run_name` defaults to a timestamp such as:

```text
20260328_153000
```

## 5. Example

```bash
python src/evaluate.py \
  --target V_Identity_Consistency \
  --video-dir /path/to/videos \
  --run-expert \
  --no-run-mllm
```

## 6. Suggested Cloud Install Order

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install torchmetrics==1.7.3
```

If `cu128` does not match the runtime on your image, replace the wheel index
with another official CUDA `12.x` index for the same `torch 2.8.0` release.
