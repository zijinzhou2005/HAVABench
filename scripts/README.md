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

Default mode uses the original daVinci distributed path controlled by `GPUS_PER_NODE` and `CP_SIZE`.

For simple data parallel generation, where each GPU loads its own model and handles a shard of samples, use:

```bash
PARALLEL_WORKERS=8 GPU_IDS=0,1,2,3,4,5,6,7 bash scripts/generate_videos_davinci.sh
```

In this mode each worker runs with `CUDA_VISIBLE_DEVICES=<one gpu>`, `--gpus-per-node 1`, `--cp-size 1`, and a different `--shard-index`.
