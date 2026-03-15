# ~/zijin_env.sh
export ZIJIN_GLOBAL=/inspire/hdd/global_user/sujiadi-p-sujiadi/zijin
export PIP_CACHE_DIR=$ZIJIN_GLOBAL/cache/pip
export HF_HOME=$ZIJIN_GLOBAL/cache/huggingface
export TORCH_HOME=$ZIJIN_GLOBAL/cache/torch
export HAVABENCH_EVAL_PIP_PACKAGES="torch torchaudio torchmetrics ffmpeg-python librosa onnxruntime requests"

mkdir -p "$PIP_CACHE_DIR" "$HF_HOME" "$TORCH_HOME"

# After activating the target environment, install evaluation dependencies with:
# pip install $HAVABENCH_EVAL_PIP_PACKAGES
