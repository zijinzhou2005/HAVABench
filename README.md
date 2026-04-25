# HAVABench

## Evaluation Environment

Use `pip` directly for all Python packages.

Recommended Python:

- `Python 3.10`

Install base packages first:

```bash
python -m pip install -r requirements.txt
```

Then install the GPU torch stack.

Default recommendation for this repo:

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install torchmetrics==1.7.3
```

This uses the official PyTorch CUDA 12.8 wheels for `torch 2.8.0`.
If your cloud image is tied to another CUDA 12.x variant, switch the wheel
index accordingly.

`requirements.txt` already includes the non-torch expert stack for:

- `NISQA` / `NISQA-TTS`
- `InsightFace` / `ArcFace`-style face identity scoring
- `onnxruntime-gpu` for CUDA 12.x inference

## Expert Assets

Expert assets are downloaded automatically by default into:

```text
models/expert_model
```

This is mainly used for:

- `NISQA`
- `NISQA-TTS`
- `InsightFace` model packs such as `buffalo_l`

`DNSMOS` is loaded through `torchmetrics` and will prepare its own required files at runtime.
For `V_Identity_Consistency`, `InsightFace` is expected to be prepared locally under:

```text
models/expert_model/insightface/models/buffalo_l/
```

The recommended workflow is to unpack the official model pack there before evaluation instead of relying on runtime auto-download.

## Running Evaluation

Example:

```bash
python src/evaluate.py \
  --target V_Identity_Consistency \
  --video-dir /path/to/videos \
  --run-expert \
  --no-run-mllm
```

Each run writes to:

```text
outputs/<video_model_name>/<judge_label>/<targets>/<run_name>/
```

If `--run-name` is not given, `run_name` defaults to a timestamp.

## Prompt And Generation Workflow

For prompt JSON requirements, TI2V reference image generation, media path rules, and handoff notes for continuing prompt creation, see:

- [docs/prompt_and_image_workflow.md](docs/prompt_and_image_workflow.md)
- [scripts/README.md](scripts/README.md)

## More Details

See [ENVIRONMENT.md](/home/chatgpt9/repos/Benchmark/HAVABench/ENVIRONMENT.md) for the fuller environment note.
