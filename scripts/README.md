# Scripts

`scripts/` contains stable shell entrypoints for HAVABench workflows.

Rules:

- Each `.sh` file should represent one user-facing function.
- Python implementation code should live in `src/`; scripts should only set repository paths and call `python -m ...`.
- Do not put API keys or machine-local secrets in this directory.
- One-off inspection, migration, and patch helpers belong in `agents/code/`.

## Daily-Use Entrypoints

- `generate_videos_davinci.sh`: generate videos from prompt JSON with daVinci-MagiHuman.
- `generate_images_gemini.sh`: generate TI2V reference images from prompt JSON through a Gemini/OpenAI-compatible API.
- `serve_qwen3_omni_vllm.sh`: launch Qwen3-Omni with vLLM for MLLM judging.
- `check_qwen_omni_vllm.sh`: sanity-check a Qwen-Omni vLLM endpoint.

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
