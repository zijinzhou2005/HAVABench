#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=runtime_dirs.sh
source "$ROOT/scripts/runtime_dirs.sh"

VIDEOGEN_ROOT="${VIDEOGEN_ROOT:-$ROOT/videogen}"
NAVA_DIR="${NAVA_DIR:-$VIDEOGEN_ROOT/NAVA}"
NAVA_CACHE_ROOT="${NAVA_CACHE_ROOT:-$VIDEOGEN_ROOT/NAVA_cache}"

# Keep NAVA model downloads and runtime caches on the public persistent videogen
# volume, not under /tmp or per-process cache defaults.
export XDG_CACHE_HOME="$NAVA_CACHE_ROOT/xdg"
export HF_HOME="$NAVA_CACHE_ROOT/huggingface"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export TORCH_HOME="$NAVA_CACHE_ROOT/torch"
export TORCHINDUCTOR_CACHE_DIR="$NAVA_CACHE_ROOT/torchinductor"
export TRITON_CACHE_DIR="$NAVA_CACHE_ROOT/triton"
export CUDA_CACHE_PATH="$NAVA_CACHE_ROOT/cuda"
export PIP_CACHE_DIR="$NAVA_CACHE_ROOT/pip"
export SETUPTOOLS_USE_DISTUTILS="${SETUPTOOLS_USE_DISTUTILS:-stdlib}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# NAVA currently calls torch.compile on the T5 encoder. On these H200 images the
# installed Triton stack mis-parses CUDA 13.0 as unsupported, so prefer the
# eager path unless explicitly overridden.
export TORCH_COMPILE_DISABLE="${TORCH_COMPILE_DISABLE:-1}"
export TORCHDYNAMO_DISABLE="${TORCHDYNAMO_DISABLE:-1}"

mkdir -p \
  "$XDG_CACHE_HOME" \
  "$HF_HOME" \
  "$HUGGINGFACE_HUB_CACHE" \
  "$TRANSFORMERS_CACHE" \
  "$TORCH_HOME" \
  "$TORCHINDUCTOR_CACHE_DIR" \
  "$TRITON_CACHE_DIR" \
  "$CUDA_CACHE_PATH" \
  "$PIP_CACHE_DIR"

NAVA_EXTRA_PYTHONPATH="${NAVA_EXTRA_PYTHONPATH:-$NAVA_DIR/python_packages}"
export PYTHONPATH="$ROOT/src:$NAVA_EXTRA_PYTHONPATH:$NAVA_DIR${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${PYTHON:-python3}"
NAVA_PYTHON_BIN="${NAVA_PYTHON_BIN:-python3}"

# Editable defaults. Command-line arguments still override these values.
PROMPT_JSON="${PROMPT_JSON:-data/prompts/A/A1_Speech_Naturalness.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-data/videos/nava}"
IMAGE_ROOT="${IMAGE_ROOT:-data/image}"
PROMPT_FIELD="${PROMPT_FIELD:-prompt_ovi}"
FALLBACK_PROMPT_FIELDS="${FALLBACK_PROMPT_FIELDS:-prompt prompt_mova prompt_ltx}"
IDS="${IDS:-}"
START_ID="${START_ID:-}"
END_ID="${END_ID:-}"
LIMIT="${LIMIT:-}"
OVERWRITE="${OVERWRITE:-1}"
MISSING_IMAGE_POLICY="${MISSING_IMAGE_POLICY:-error}"

# NAVA official defaults: 1280x704, 37 latent frames, 24fps, 50 steps.
CONFIG="${CONFIG:-configs/nava.yaml}"
CKPT="${CKPT:-NAVA.safetensors}"
PATCH_CONFIG_PATHS="${PATCH_CONFIG_PATHS:-1}"
PARALLEL_MODE="${PARALLEL_MODE:-ddp}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29507}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
HEIGHT="${HEIGHT:-704}"
WIDTH="${WIDTH:-1280}"
FRAMES="${FRAMES:-37}"
FPS="${FPS:-24}"
STEPS="${STEPS:-50}"
SEED="${SEED:-}"
GEN_TURN="${GEN_TURN:-1}"
SPK_WAVS="${SPK_WAVS:-}"

REWRITE="${REWRITE:-0}"
REWRITE_MODEL="${REWRITE_MODEL:-pe_src/Qwen3-4B-Thinking-2507}"
TIMBRE_CFG="${TIMBRE_CFG:-0}"
TIMBRE_ALIGN_GUIDANCE_SCALE="${TIMBRE_ALIGN_GUIDANCE_SCALE:-3.0}"
T5_OFFLOAD="${T5_OFFLOAD:-0}"
GROUP_OFFLOAD="${GROUP_OFFLOAD:-0}"
OFFLOAD_GROUP_SIZE="${OFFLOAD_GROUP_SIZE:-10}"
VAE_TILING="${VAE_TILING:-0}"
VAE_TILE_SIZE_H="${VAE_TILE_SIZE_H:-22}"
VAE_TILE_SIZE_W="${VAE_TILE_SIZE_W:-40}"
VAE_TILE_STRIDE_H="${VAE_TILE_STRIDE_H:-14}"
VAE_TILE_STRIDE_W="${VAE_TILE_STRIDE_W:-26}"

args=(
  --prompt-json "$PROMPT_JSON"
  --nava-dir "$NAVA_DIR"
  --config "$CONFIG"
  --ckpt "$CKPT"
  --output-root "$OUTPUT_ROOT"
  --image-root "$IMAGE_ROOT"
  --prompt-field "$PROMPT_FIELD"
  --fallback-prompt-fields $FALLBACK_PROMPT_FIELDS
  --missing-image-policy "$MISSING_IMAGE_POLICY"
  --parallel-mode "$PARALLEL_MODE"
  --python-bin "$NAVA_PYTHON_BIN"
  --master-addr "$MASTER_ADDR"
  --master-port "$MASTER_PORT"
  --nnodes "$NNODES"
  --node-rank "$NODE_RANK"
  --nproc-per-node "$NPROC_PER_NODE"
  --height "$HEIGHT"
  --width "$WIDTH"
  --frames "$FRAMES"
  --fps "$FPS"
  --steps "$STEPS"
  --gen-turn "$GEN_TURN"
  --offload-group-size "$OFFLOAD_GROUP_SIZE"
  --vae-tile-size "$VAE_TILE_SIZE_H" "$VAE_TILE_SIZE_W"
  --vae-tile-stride "$VAE_TILE_STRIDE_H" "$VAE_TILE_STRIDE_W"
)

if [[ -n "$SEED" ]]; then
  args+=(--seed "$SEED")
fi

if [[ -n "$IDS" ]]; then
  args+=(--ids "$IDS")
fi
if [[ -n "$START_ID" ]]; then
  args+=(--start-id "$START_ID")
fi
if [[ -n "$END_ID" ]]; then
  args+=(--end-id "$END_ID")
fi
if [[ -n "$LIMIT" ]]; then
  args+=(--limit "$LIMIT")
fi
if [[ -n "$SPK_WAVS" ]]; then
  args+=(--spk-wavs "$SPK_WAVS")
fi
if [[ "${OVERWRITE:-0}" == "1" || "${OVERWRITE:-false}" == "true" ]]; then
  args+=(--overwrite)
fi
if [[ "${DRY_RUN:-0}" == "1" || "${DRY_RUN:-false}" == "true" ]]; then
  args+=(--dry-run)
fi
if [[ "$PATCH_CONFIG_PATHS" == "1" || "$PATCH_CONFIG_PATHS" == "true" ]]; then
  args+=(--patch-config-paths)
else
  args+=(--no-patch-config-paths)
fi
if [[ "$REWRITE" == "1" || "$REWRITE" == "true" ]]; then
  args+=(--rewrite --rewrite-model "$REWRITE_MODEL")
fi
if [[ "$TIMBRE_CFG" == "1" || "$TIMBRE_CFG" == "true" ]]; then
  args+=(--timbre-cfg --timbre-align-guidance-scale "$TIMBRE_ALIGN_GUIDANCE_SCALE")
fi
if [[ "$T5_OFFLOAD" == "1" || "$T5_OFFLOAD" == "true" ]]; then
  args+=(--t5-offload)
fi
if [[ "$GROUP_OFFLOAD" == "1" || "$GROUP_OFFLOAD" == "true" ]]; then
  args+=(--group-offload)
fi
if [[ "$VAE_TILING" == "1" || "$VAE_TILING" == "true" ]]; then
  args+=(--vae-tiling)
fi

exec "$PYTHON_BIN" -m video_generation.nava "${args[@]}" "$@"
