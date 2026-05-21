# Scripts

`scripts/` contains stable shell entrypoints for HAVABench workflows.

Rules:

- Each `.sh` file should represent one user-facing function.
- Python implementation code should live in `src/`; scripts should only set repository paths and call `python -m ...`.
- Do not put API keys or machine-local secrets in this directory.
- One-off inspection, migration, and patch helpers belong in `agents/code/`.

## Daily-Use Entrypoints

- `generate_videos_davinci.sh`: generate videos from prompt JSON with daVinci-MagiHuman.
- `generate_videos_ltx.sh`: generate videos from prompt JSON with LTX-2 two-stage.
- `generate_videos_mova.sh`: generate videos from prompt JSON with MOVA.
- `generate_videos_ovi.sh`: generate videos from prompt JSON with Ovi.
- `generate_images_gemini.sh`: generate TI2V reference images from prompt JSON through a Gemini/OpenAI-compatible API.
- `serve_qwen3_omni_vllm.sh`: launch Qwen3-Omni with vLLM for MLLM judging.
- `serve_minicpm_o_vllm.sh`: launch MiniCPM-o style vLLM workers in simple 1-8 GPU data parallel mode.
- `run_minicpm_mllm_eval.sh`: one-command MiniCPM-o vLLM launch plus MLLM evaluation for any number of video models and targets.
- `check_qwen_omni_vllm.sh`: sanity-check a Qwen-Omni vLLM endpoint.
- `check_gemini_video_understanding.sh`: targeted one-video Gemini/OpenAI-compatible video-understanding smoke test.

For the full prompt JSON contract, image prompt requirements, and image generation workflow, see [`docs/prompt_and_image_workflow.md`](../docs/prompt_and_image_workflow.md).

## Prompt Fields And Overwrite Defaults

Current prompt JSON files keep one neutral `prompt` plus model-specific prompt fields. Video generation scripts use the model-specific field by default:

- daVinci-MagiHuman: `PROMPT_FIELD=prompt_magi`
- MOVA: `PROMPT_FIELD=prompt_mova`
- Ovi: `PROMPT_FIELD=prompt_ovi`
- LTX-2: `PROMPT_FIELD=prompt_ltx`

All video generation scripts default to `OVERWRITE=1`, so rerunning on the server replaces existing videos at the same `video_path`. To skip existing outputs instead:

```bash
OVERWRITE=0 bash scripts/generate_videos_ltx.sh
```

Prompt JSON defaults to `data/prompts/A/A1_Speech_Naturalness.json`. Override it per metric:

```bash
PROMPT_JSON=data/prompts/A/A2_Timbre_Correctness.json bash scripts/generate_videos_ltx.sh
```

## Maintenance Entrypoints

These are not normal generation commands. They rewrite JSON metadata and should be used only when the prompt schema or metric naming rules change.

- `maintenance/add_metric_questions.sh`: add or refresh metric evaluation questions inside prompt JSON files.
- `maintenance/refresh_prompt_media_paths.sh`: recompute `video_path` and `image_path` fields from metric IDs and sample IDs.
- `maintenance/refresh_prompt_video_paths.sh`: older video-only path refresher; prefer `refresh_prompt_media_paths.sh` when image paths are also needed.
- `maintenance/refresh_prompt_tag_summary.sh`: recompute summary/statistics at the top of `data/prompt_tag.json`.

## daVinci-MagiHuman Parallel Modes

Default mode uses simple 8-GPU data parallel generation: 8 independent workers, one model per GPU, one shard of samples per worker. It also defaults to `PROFILE=sr_1080p` and `VIDEO_SECONDS=8`.

The default is equivalent to:

```bash
PARALLEL_WORKERS=8 GPU_IDS=0,1,2,3,4,5,6,7 bash scripts/generate_videos_davinci.sh
```

Each worker runs with `CUDA_VISIBLE_DEVICES=<one gpu>`, `--gpus-per-node 1`, `--cp-size 1`, and a different `--shard-index`.

To force single-worker mode:

```bash
PARALLEL_WORKERS=1 bash scripts/generate_videos_davinci.sh
```

If you need daVinci's original multi-GPU distributed mode instead of data parallelism, set `PARALLEL_WORKERS=1` and then configure `GPUS_PER_NODE` and `CP_SIZE`.

The daVinci example configs contain checkpoint placeholders such as `/path/to/checkpoints/base`. Set checkpoint paths before running:

```bash
CHECKPOINT_ROOT=/path/to/checkpoints bash scripts/generate_videos_davinci.sh
```

or override individual paths such as `BASE_CHECKPOINT`, `AUDIO_MODEL_PATH`, `TEXT_MODEL_PATH`, `VAE_MODEL_PATH`, `TURBO_VAE_CONFIG`, `TURBO_VAE_CKPT`, and `SR_1080P_CHECKPOINT`.

If you directly edit the config files inside daVinci-MagiHuman, no checkpoint override is required:

```bash
bash scripts/generate_videos_davinci.sh
```

## LTX-2 Parallel Modes

Default mode uses simple 8-GPU data parallel generation: 8 independent workers, one LTX process per GPU, one shard of prompt samples per worker.

The default is equivalent to:

```bash
PARALLEL_WORKERS=8 GPU_IDS=0,1,2,3,4,5,6,7 bash scripts/generate_videos_ltx.sh
```

The LTX defaults are configured for 8-second 16:9 output:

```bash
HEIGHT=1088 WIDTH=1920 NUM_FRAMES=193 FRAME_RATE=24 CROP_TO_1080=1
```

LTX requires `NUM_FRAMES = 8*K + 1`, so `193 / 24 = 8.04s`. The model generates `1920x1088`, then the wrapper crops to `1920x1080` by default. Outputs are saved under `data/videos/ltx23/<sample.video_path>`.

The default runner calls the official recommended two-stage pipeline directly:

```bash
python -m ltx_pipelines.ti2vid_two_stages
```

The wrapper expects model files under `$LTX_DIR/checkpoints` by default:

```text
ltx-2.3-22b-dev.safetensors
ltx-2.3-22b-distilled-lora-384.safetensors
ltx-2.3-spatial-upscaler-x2-1.0.safetensors
gemma/
```

Override paths with `CHECKPOINT_ROOT`, `CHECKPOINT_PATH`, `DISTILLED_LORA_PATH`, `SPATIAL_UPSAMPLER_PATH`, and `GEMMA_ROOT`.

To run a dry plan for the first 16 prompts:

```bash
DRY_RUN=1 IDS=1-16 bash scripts/generate_videos_ltx.sh
```

If your LTX checkout is not at `/inspire/hdd/project/qproject-fundationmodel/public/zijin/videogen/LTX-2`, override it:

```bash
LTX_DIR=/path/to/LTX-2 bash scripts/generate_videos_ltx.sh
```

## MOVA Generation

MOVA requires a reference image even for T2V-style samples. The wrapper handles this automatically:

- `generation_mode=t2v`: uses a white reference image.
- `generation_mode=ti2v`: uses `sample.image_path` under `IMAGE_ROOT`.
- Missing TI2V image with the default `MISSING_IMAGE_POLICY=default`: falls back to the white reference image.

The default white image path is:

```text
data/image/_mova_white_ref.png
```

If it does not exist, the wrapper creates it automatically. Since `data/image/` is ignored by git, this generated helper image is not uploaded.

Default MOVA command:

```bash
PROMPT_JSON=data/prompts/A/A2_Timbre_Correctness.json bash scripts/generate_videos_mova.sh
```

## Ovi Generation

Default mode uses simple 8-GPU data parallel generation: 8 independent workers, one Ovi model per GPU, one shard of prompt samples per worker.

The default is equivalent to:

```bash
PARALLEL_WORKERS=8 GPU_IDS=0,1,2,3,4,5,6,7 bash scripts/generate_videos_ovi.sh
```

The wrapper reads `prompt_ovi`, saves videos under `data/videos/ovi/<sample.video_path>`, and calls the Ovi checkout at:

```text
/inspire/hdd/project/qproject-fundationmodel/public/zijin/videogen/Ovi
```

Override it with `OVI_DIR` if needed. It uses the `ovi` conda Python by default:

```text
/inspire/hdd/project/qproject-fundationmodel/public/zijin/miniconda3/envs/ovi/bin/python
```

For a dry plan:

```bash
DRY_RUN=1 IDS=1-16 bash scripts/generate_videos_ovi.sh
```

## MLLM vLLM Data Parallel Serving

`src/evaluate.py` sends all `Q1`-`Q5` questions for one sample in a single request. For throughput, run multiple independent vLLM servers and pass their base URLs to evaluation.

Fast MiniCPM-o evaluation can be run with one command. The normal workflow is to edit the default config block at the top of `scripts/run_minicpm_mllm_eval.sh`, especially:

```bash
PYTHON_BIN=python3
VLLM_BIN=vllm
DEFAULT_VIDEO_MODELS=ltx23,mova720,ovi
DEFAULT_TARGETS=A1_Speech_Naturalness,AV1_Lip_Sync
DEFAULT_WORKERS=8
DEFAULT_GPU_IDS=0,1,2,3,4,5,6,7
```

Then run:

```bash
bash scripts/run_minicpm_mllm_eval.sh
```

The script starts one vLLM worker per selected GPU, waits for all endpoints, then evaluates every requested generated-video model against every requested metric or dimension selector. You can still override the script defaults from the command line for one-off tests:

```bash
bash scripts/run_minicpm_mllm_eval.sh \
  --video-model-name ltx23 \
  --video-model-name mova720 \
  --target AV1_Lip_Sync \
  --target A1_Speech_Naturalness \
  --workers 8 \
  --gpus 0,1,2,3,4,5,6,7
```

You can also pass comma-separated lists:

```bash
bash scripts/run_minicpm_mllm_eval.sh \
  --video-model-names ltx23,mova720,ovi \
  --targets A1_Speech_Naturalness,AV1_Lip_Sync \
  --workers 8
```

Each video model gets its own timestamped run folder, so rerunning the same command writes a new dated result instead of replacing the old result:

```text
outputs/<video_model>/mllm_minicpm-o-4_5/<targets>/minicpm_mllm_<video_model>_<YYYYMMDD_HHMMSS>/
```

The saved files include `summary.json`, `all_results.json`, and one `per_sample/*.json` file per sample by default. `summary.json` includes `mllm_score_summary`, which counts how many parsed answers scored `0`, `1`, and `2`, the total score, max score, and percentage of full score. Per-sample files preserve every question answer, parsed choice, numeric score, reason, and raw model text.

## Gemini Video Understanding Smoke Test

The Gemini MLLM wrapper uses an OpenAI-compatible chat endpoint. This is useful for quick checks, but it is not the same as the official Gemini native Files API path. To test whether the current endpoint can really inspect a local video, run:

```bash
GEMINI_API_KEY=... bash scripts/check_gemini_video_understanding.sh \
  data/videos/mova720/A/A1_Speech_Naturalness/A1_003.mp4
```

By default, the script samples frames with `ffmpeg` and sends them as `image_url` data URLs, because many OpenAI-compatible Gemini proxies do not reliably parse `video_url`. It asks for structured JSON containing the visible scene, main person, action, setting, readable text, confidence, and evidence. To compare against raw `video_url` mode:

```bash
GEMINI_API_KEY=... bash scripts/check_gemini_video_understanding.sh \
  data/videos/mova720/A/A1_Speech_Naturalness/A1_003.mp4 \
  --input-mode video-url
```

A wrong scene description here means the endpoint is not reliable enough for video judging, even if the older decodability smoke test returns `A`.

MiniCPM-o 4.5 style 8-GPU data parallel serving:

```bash
PARALLEL_WORKERS=8 GPU_IDS=0,1,2,3,4,5,6,7 bash scripts/serve_minicpm_o_vllm.sh
```

Single-GPU serving needs no exports:

```bash
bash scripts/serve_minicpm_o_vllm.sh
```

By default, MiniCPM and vLLM caches are stored inside the repository:

```text
models/MLLM/huggingface/
models/MLLM/huggingface/hub/
models/MLLM/vllm/
```

The script starts one vLLM process per GPU and prints:

```bash
export MLLM_BASE_URLS=http://127.0.0.1:8901,http://127.0.0.1:8902,...
export MLLM_MODEL=minicpm-o-4_5
```

Then run evaluation with concurrent MLLM requests:

```bash
MLLM_BASE_URLS=http://127.0.0.1:8901,http://127.0.0.1:8902 \
MLLM_MODEL=minicpm-o-4_5 \
python3 src/evaluate.py \
  --target AV1_Lip_Sync \
  --video-model-name ltx23 \
  --run-mllm \
  --mllm-workers 2
```

If `--mllm-workers` is `0`, evaluation uses one worker per configured endpoint.

## Qwen3-Omni vLLM Serving

Qwen3-Omni uses the same persistent model cache layout as MiniCPM-o:

```text
models/MLLM/huggingface/
models/MLLM/huggingface/hub/
models/MLLM/vllm/
```

The launcher defaults to `$CONDA_PREFIX/bin/vllm` when a conda environment is active, otherwise `vllm` from `PATH`.

If a local snapshot exists under:

```text
models/MLLM/huggingface/hub/models--Qwen--Qwen3-Omni-30B-A3B-Instruct/snapshots/
```

the script serves that snapshot and sets offline Hugging Face flags. Otherwise it
uses the Hugging Face model id `Qwen/Qwen3-Omni-30B-A3B-Instruct`, so the first
run may download into the persistent cache. Do not put Hugging Face tokens in
the script; use your shell environment if the download requires authentication.
The launcher also defaults `VLLM_USE_V1=0`, matching Qwen's current vLLM
compatibility guidance for Qwen3-Omni.

Single-endpoint serving:

```bash
bash scripts/serve_qwen3_omni_vllm.sh
```

Hardware-specific overrides:

```bash
TENSOR_PARALLEL_SIZE=4 PORT=8901 bash scripts/serve_qwen3_omni_vllm.sh
```

After the server is up, check it with:

```bash
QWEN_MODEL=qwen3-omni-30b-a3b-instruct \
bash scripts/check_qwen_omni_vllm.sh
```

Evaluation should use the served model name:

```bash
MLLM_BASE_URLS=http://127.0.0.1:8901 \
MLLM_MODEL=qwen3-omni-30b-a3b-instruct \
python src/evaluate.py --target AV1_Lip_Sync --video-model-name ltx23 --run-mllm --no-run-expert
```
