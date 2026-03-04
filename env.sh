# ~/zijin_env.sh
export ZIJIN_GLOBAL=/inspire/hdd/global_user/sujiadi-p-sujiadi/zijin
export PIP_CACHE_DIR=$ZIJIN_GLOBAL/cache/pip
export HF_HOME=$ZIJIN_GLOBAL/cache/huggingface
export TORCH_HOME=$ZIJIN_GLOBAL/cache/torch

mkdir -p "$PIP_CACHE_DIR" "$HF_HOME" "$TORCH_HOME"