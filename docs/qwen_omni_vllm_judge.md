# Qwen-Omni vLLM Judge

## Model Choice

For local vLLM deployment, use `Qwen/Qwen3-Omni-30B-A3B-Instruct` by default.

Reasoning:

- `Qwen3.5-Omni` is stronger as an API model, but current public usage is through Alibaba Cloud / DashScope OpenAI-compatible APIs, not a local vLLM open-weight deployment path.
- `Qwen/Qwen3-Omni-30B-A3B-Instruct` is the local checkpoint currently cached for HAVABench judging.
- `Qwen/Qwen3-Omni-30B-A3B-Thinking` can still be tested later by overriding `MODEL` if you download it separately.

## Download Weights and Start vLLM

```bash
cd /path/to/HAVABench

# Download Qwen3-Omni-30B-A3B-Instruct plus expert assets
bash scripts/download_models.sh

# Single GPU / smaller context
bash scripts/serve_qwen3_omni_vllm.sh

# Example data-parallel run (prints MLLM_BASE_URLS / MLLM_MODEL to export)
PARALLEL_WORKERS=8 bash scripts/serve_qwen3_omni_vllm.sh

# Example tensor-parallel run
TENSOR_PARALLEL_SIZE=4 MAX_MODEL_LEN=65536 bash scripts/serve_qwen3_omni_vllm.sh
```

The script starts:

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --host 127.0.0.1 \
  --port 8901 \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --allowed-local-media-path / \
  -tp 1
```

## Smoke Test

```bash
bash scripts/check_qwen_omni_vllm.sh \
  --base-url http://127.0.0.1:8901 \
  --model qwen3-omni-30b-a3b-instruct
```

With media:

```bash
bash scripts/check_qwen_omni_vllm.sh \
  --base-url http://127.0.0.1:8901 \
  --model qwen3-omni-30b-a3b-instruct \
  --video-path data/videos/<video_model>/A/A1_Speech_Naturalness/A1_001.mp4 \
  --prompt "Describe the visible person and the speech quality briefly."
```

## Run HAVABench Evaluation

```bash
python3 src/evaluate.py \
  --target A1_Speech_Naturalness \
  --video-model-name <video_model> \
  --run-mllm \
  --no-run-expert \
  --mllm-base-url http://127.0.0.1:8901 \
  --mllm-model qwen3-omni-30b-a3b-instruct \
  --mllm-api-format openai_chat
```

Default MLLM media routing:

- `A` and `AT`: send extracted audio only, plus prompt text in the judge instruction.
- `V` and `VT`: send video frames only, plus prompt text in the judge instruction.
- `AV` and `AVT`: send video frames and separately extracted audio, plus prompt text when needed.

## Fallbacks

To use the Thinking checkpoint, download it first and override the model
explicitly:

```bash
bash scripts/download_models.sh --qwen-only --variant thinking
QWEN_MODEL_VARIANT=thinking bash scripts/serve_qwen3_omni_vllm.sh
```

Then pass the same model name to the judge commands:

```bash
MLLM_MODEL=qwen3-omni-30b-a3b-thinking \
bash scripts/run_metric_eval.sh V1 <video_model>
```
