# Video Generation

`videogen/` is the benchmark-side entrypoint for turning prompt JSON files into generated videos.

Current active model folder:

- `LTX2.3/`

This folder should contain:

- tracked wrapper scripts and docs
- local integration glue for one upstream generator

This folder should not contain:

- model weights
- generated videos
- large caches
- the upstream vendor repo history in Git

## Recommended Layout

```text
videogen/
  README.md
  run_ltx23_batch.py
  ltx23_adapter.py
  videogen.py
  vendor/
    LTX-Video-2.3/        # local clone, ignored by git
  manifests/              # generated jobs, ignored by git
  runs/                   # optional logs, ignored by git
```

## When Cloning LTX2.3 Into This Repo

Do this:

- clone the upstream repo under `videogen/vendor/LTX-Video-2.3/`
- pin one exact commit or tag and record it in your run notes
- keep benchmark parsing logic in this repo, not inside the upstream repo
- keep generated outputs under `data/videos/<model_name>/`
- keep the official output naming: `<metric>_<id>.mp4`

Do not do this:

- do not clone the vendor repo into the project root
- do not commit the vendor repo, weights, caches, or generated videos into this benchmark repo
- do not make large invasive edits to upstream code if a thin wrapper is enough

## What The Upstream LTX Repo Needs To Support

The batch runner in this folder assumes the LTX side can do one prompt -> one video with a stable CLI like:

```bash
python infer_hava.py \
  --prompt "..." \
  --output /abs/path/to/out.mp4 \
  --seed 1001 \
  --width 768 \
  --height 512 \
  --num-frames 97 \
  --fps 24 \
  --guidance-scale 3.5 \
  --num-inference-steps 40
```

If the official LTX script already supports this shape, point `--entry-script` at it.

If it does not, add one thin wrapper inside the vendor repo that:

- accepts exactly one prompt per call
- accepts an explicit `--output`
- accepts seed / size / fps / frame-count as CLI args
- exits non-zero on failure

That is the only upstream patch this benchmark side really needs.

## Runner

Example manifest-only run:

```bash
python videogen/run_ltx23_batch.py --target AVT_High_Constraint --model-name ltx23
```

Example real generation run after LTX is ready:

```bash
python videogen/run_ltx23_batch.py \
  --target AVT_High_Constraint \
  --model-name ltx23 \
  --run \
  --ltx-root videogen/vendor/LTX-Video-2.3 \
  --entry-script videogen/vendor/LTX-Video-2.3/infer_hava.py
```

The runner writes outputs to:

```text
data/videos/<model_name>/<metric>_<id>.mp4
```

That matches the naming convention already used by `src/evaluate.py`.
