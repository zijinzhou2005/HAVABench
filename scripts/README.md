# Scripts

`scripts/` contains stable shell entrypoints for HAVABench workflows.

Rules:

- Each `.sh` file should represent one user-facing function.
- Python implementation code should live in `src/`; scripts should only set repository paths and call `python -m ...`.
- Do not put API keys or machine-local secrets in this directory.
- One-off inspection, migration, and patch helpers belong in `agents/code/`.

Current public entrypoints:

- `generate_videos_davinci.sh`: generate videos from prompt JSON with daVinci-MagiHuman.
- `generate_images_gemini.sh`: generate TI2V reference images from prompt JSON through a Gemini/OpenAI-compatible API.
- `serve_qwen3_omni_vllm.sh`: launch Qwen3-Omni with vLLM for MLLM judging.
- `check_qwen_omni_vllm.sh`: sanity-check a Qwen-Omni vLLM endpoint.
- `add_metric_questions.sh`: add or refresh metric evaluation questions.
- `refresh_prompt_media_paths.sh`: refresh prompt media paths.
- `refresh_prompt_video_paths.sh`: refresh prompt video paths.
- `refresh_prompt_tag_summary.sh`: refresh prompt tag summary metadata.
