# Environment Setup

Use a conda environment plus `pip` for Python packages.

Recommended Python:

- `Python 3.10`

## 1. vLLM / MLLM Server Environment

```bash
conda create -n havabench python=3.10 -y
conda activate havabench
python -m pip install -U pip
python -m pip install vllm
python -m pip install -r requirements.txt
```

Install order matters: `vllm` should be installed before `requirements.txt`.
`requirements.txt` is pinned for the vLLM 0.19.x stack and keeps
`numpy>=2.2,<2.3` plus `numba==0.61.2`.

This file includes the runtime for:

- `NISQA` / `NISQA-TTS`
- `InsightFace`
- `onnxruntime-gpu`
- `opencv-python-headless`
- `torchmetrics` for DNSMOS

## 2. Legacy Expert-Only Environment

Use this only if you are not installing vLLM in the same environment:

```bash
conda create -n havabench_legacy python=3.10 -y
conda activate havabench_legacy
python -m pip install -U pip
python -m pip install -r requirements-legacy-expert.txt
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install torchmetrics==1.7.3
```

Do not install `requirements-legacy-expert.txt` after `vllm`; it will downgrade
`numpy` and `numba`.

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
conda create -n havabench python=3.10 -y
conda activate havabench
python -m pip install --upgrade pip
python -m pip install vllm
python -m pip install -r requirements.txt
python -m pip check
```
