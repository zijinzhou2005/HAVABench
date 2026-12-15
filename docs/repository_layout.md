# HAVABench Repository Layout

This repository should keep benchmark logic reproducible while avoiding accidental commits of local credentials, generated media, or agent scratch work.

## Directory Roles

- `src/`: importable benchmark code. Put reusable evaluation, prompt-generation, schema, media, and model-integration code here.
- `scripts/`: stable shell entrypoints. Top-level scripts are daily-use commands; `scripts/maintenance/` contains JSON/schema maintenance commands.
- `data/prompts/`: metric prompt JSON files. Each sample owns its prompt, tags, questions, and relative `video_path` / `image_path`.
- `data/videos/<model_name>/`: generated videos for each tested model. This is output data and should not be tracked.
- `outputs/`: temporary API responses, generated images, evaluation outputs, and dry-run metadata. This should not be tracked.
- `agents/` (ignored): local-only work notes, scratch scripts, and API playground files. Not part of the public repository.
- `docs/`: durable project documentation intended for users or future collaborators.

## Tracking Policy

- Track benchmark definitions, reusable source code, public CLI scripts, and docs.
- Do not track API keys, `.env` files, local API playground scripts, raw API responses, generated images, generated videos, or caches.
- Do not hardcode credentials in tracked files. Pass secrets through environment variables such as `GEMINI_API_KEY` or `QWEN_API_KEY`.
- If a script is only used once to inspect, migrate, or patch files, put it in `agents/code/` rather than `scripts/`.
- If a file contains local credentials or third-party API playground code, put it under ignored `agents/local/`.

## Script Policy

- `scripts/*.sh`: daily-use shell entrypoints, for example image/video generation, service checks, or one-click server launch.
- `scripts/maintenance/*.sh`: metadata maintenance entrypoints that may rewrite prompt JSON files.
- `src/**/*.py`: Python implementation code called by the shell entrypoints.
- `agents/code/*.py`: scratch or migration helpers. These may be useful later, but they are not public entrypoints.

## API Code Policy

Generic API integration that is part of the benchmark can live under `src/`, but local third-party API experiments should remain ignored unless they are cleaned of credentials and promoted deliberately.

Current Gemini image/chat testing files are treated as local API playground code under `agents/local/` and are ignored by git. The Qwen judge integration in `src/eval_lib/` is benchmark evaluation code and should use environment variables for credentials.
