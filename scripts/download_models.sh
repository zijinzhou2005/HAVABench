#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-${CONDA_PREFIX:+$CONDA_PREFIX/bin/python}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
EXPERT_DIR="${HAVA_EXPERT_CACHE_DIR:-${EXPERT_DIR:-$ROOT/models/expert_model}}"
HF_HOME="${HF_HOME:-$ROOT/models/MLLM/huggingface}"
export HF_HOME
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"

VARIANT="instruct"
DOWNLOAD_QWEN=1
DOWNLOAD_EXPERTS=1
CHECK_ONLY=0
WHISPER_MODEL=""

print_usage() {
  cat <<'EOF'
Usage:
  bash scripts/download_models.sh [options]

Download the model weights and expert assets used by the public HAVABench
evaluation scripts.

Defaults:
  - Download Qwen/Qwen3-Omni-30B-A3B-Instruct into models/MLLM/huggingface
  - Download expert assets into models/expert_model:
      InsightFace buffalo_l, DNSMOS ONNX models, CLAP (laion/clap-htsat-unfused)

Options:
  --variant instruct|thinking|both   Qwen3-Omni variant to download. Default: instruct.
  --qwen-only                       Download Qwen3-Omni weights only.
  --experts-only                    Download expert assets only.
  --whisper-model NAME              Also pre-download an OpenAI Whisper model for
                                    the AT1/AT2 ASR expert (requires `pip install
                                    openai-whisper`). Example: tiny, large-v3-turbo.
  --check                           Check which assets are present; do not download.
  -h, --help                        Show this help.

Environment:
  PYTHON_BIN              Python interpreter (default: conda env python or python3)
  HF_HOME                 Qwen cache home (default: models/MLLM/huggingface)
  HF_ENDPOINT             Optional Hugging Face mirror, e.g. https://hf-mirror.com
  HAVA_EXPERT_CACHE_DIR   Expert asset directory (default: models/expert_model)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant)
      VARIANT="$2"
      shift 2
      ;;
    --qwen-only)
      DOWNLOAD_QWEN=1
      DOWNLOAD_EXPERTS=0
      shift
      ;;
    --experts-only)
      DOWNLOAD_QWEN=0
      DOWNLOAD_EXPERTS=1
      shift
      ;;
    --whisper-model)
      WHISPER_MODEL="$2"
      shift 2
      ;;
    --check)
      CHECK_ONLY=1
      shift
      ;;
    -h|--help)
      print_usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      print_usage >&2
      exit 2
      ;;
  esac
done

case "$VARIANT" in
  instruct) VARIANTS=("instruct") ;;
  thinking) VARIANTS=("thinking") ;;
  both) VARIANTS=("instruct" "thinking") ;;
  *)
    echo "--variant must be instruct, thinking, or both; got: $VARIANT" >&2
    exit 2
    ;;
esac

qwen_repo_id() {
  case "$1" in
    instruct) echo "Qwen/Qwen3-Omni-30B-A3B-Instruct" ;;
    thinking) echo "Qwen/Qwen3-Omni-30B-A3B-Thinking" ;;
  esac
}

download_qwen() {
  local variant repo_id
  for variant in "${VARIANTS[@]}"; do
    repo_id="$(qwen_repo_id "$variant")"
    echo "[download] Qwen3-Omni ($variant): $repo_id"
    "$PYTHON_BIN" - "$repo_id" "$HF_HOME" <<'PY'
import os
import sys
from pathlib import Path

repo_id = sys.argv[1]
hf_home = Path(sys.argv[2])
os.environ.setdefault("HF_HOME", str(hf_home))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hf_home / "hub"))
try:
    from huggingface_hub import snapshot_download
except ImportError as exc:
    raise SystemExit(
        "huggingface_hub is required. Install the environment first "
        "(python -m pip install vllm && python -m pip install -r requirements.txt)."
    ) from exc
path = snapshot_download(repo_id=repo_id)
print(f"[download] ready: {path}")
PY
  done
}

download_experts() {
  echo "[download] expert assets -> $EXPERT_DIR"
  "$PYTHON_BIN" - "$EXPERT_DIR" "$WHISPER_MODEL" <<'PY'
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

expert_dir = Path(sys.argv[1]).expanduser()
whisper_model = sys.argv[2].strip()

def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "HAVABench-model-downloader"})
    with urllib.request.urlopen(req, timeout=180) as response:
        data = response.read()
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    print(f"[download] {dest} ({len(data) / 1e6:.1f} MB)")

# 1) InsightFace buffalo_l
insight_root = expert_dir / "insightface"
buffalo_dir = insight_root / "models" / "buffalo_l"
if buffalo_dir.exists() and any(buffalo_dir.glob("*.onnx")):
    print(f"[skip] InsightFace buffalo_l already present: {buffalo_dir}")
else:
    zip_path = insight_root / "buffalo_l.zip"
    if not zip_path.is_file() or zip_path.stat().st_size == 0:
        fetch(
            "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
            zip_path,
        )
    buffalo_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(buffalo_dir)
    print(f"[download] unpacked InsightFace buffalo_l -> {buffalo_dir}")

# 2) DNSMOS ONNX models (same files torchmetrics fetches at runtime)
dnsmos_files = {
    "https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/model_v8.onnx":
        expert_dir / "dnsmos" / "DNSMOS" / "model_v8.onnx",
    "https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx":
        expert_dir / "dnsmos" / "DNSMOS" / "sig_bak_ovr.onnx",
    "https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/pDNSMOS/sig_bak_ovr.onnx":
        expert_dir / "dnsmos" / "pDNSMOS" / "sig_bak_ovr.onnx",
}
for url, dest in dnsmos_files.items():
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"[skip] DNSMOS already present: {dest}")
    else:
        fetch(url, dest)

# 3) CLAP model used by the A2/AV3 semantic audio experts
clap_dir = expert_dir / "a2_clap"
if clap_dir.is_dir() and (clap_dir / "config.json").is_file() and any(
    (clap_dir / name).is_file() for name in ("pytorch_model.bin", "model.safetensors")
):
    print(f"[skip] CLAP model already present: {clap_dir}")
else:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is required to download the CLAP model. "
            "Install the environment first."
        ) from exc
    clap_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id="laion/clap-htsat-unfused", local_dir=str(clap_dir))
    print(f"[download] CLAP -> {clap_dir}")

# 4) Optional OpenAI Whisper model for AT1/AT2 ASR expert
if whisper_model:
    try:
        import whisper
    except ImportError as exc:
        raise SystemExit(
            "openai-whisper is not installed. Run: python -m pip install openai-whisper"
        ) from exc
    whisper_dir = expert_dir / "whisper"
    whisper_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] Whisper {whisper_model} -> {whisper_dir}")
    whisper.load_model(whisper_model, download_root=str(whisper_dir), device="cpu")
    print(f"[download] Whisper {whisper_model} ready")
PY
}

check_assets() {
  local missing=0
  echo "== Python =="
  if command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "[ok] $PYTHON_BIN"
  else
    echo "[missing] python interpreter: $PYTHON_BIN"
    missing=1
  fi
  echo "== Qwen3-Omni =="
  local variant repo_id cache_dir
  for variant in "${VARIANTS[@]}"; do
    repo_id="$(qwen_repo_id "$variant")"
    cache_dir="$HUGGINGFACE_HUB_CACHE/models--${repo_id//\//--}"
    if compgen -G "$cache_dir/snapshots/*" >/dev/null; then
      echo "[ok] $repo_id -> $cache_dir"
    else
      echo "[missing] $repo_id (expected under $cache_dir)"
      missing=1
    fi
  done
  echo "== Experts =="
  if compgen -G "$EXPERT_DIR/insightface/models/buffalo_l/*.onnx" >/dev/null; then
    echo "[ok] InsightFace buffalo_l"
  else
    echo "[missing] InsightFace buffalo_l"
    missing=1
  fi
  for required in \
    "$EXPERT_DIR/dnsmos/DNSMOS/model_v8.onnx" \
    "$EXPERT_DIR/dnsmos/DNSMOS/sig_bak_ovr.onnx" \
    "$EXPERT_DIR/dnsmos/pDNSMOS/sig_bak_ovr.onnx"; do
    if [[ -s "$required" ]]; then
      echo "[ok] $required"
    else
      echo "[missing] $required"
      missing=1
    fi
  done
  if [[ -f "$EXPERT_DIR/a2_clap/config.json" ]]; then
    echo "[ok] CLAP ($EXPERT_DIR/a2_clap)"
  else
    echo "[missing] CLAP ($EXPERT_DIR/a2_clap)"
    missing=1
  fi
  echo "== System tools =="
  for tool in ffmpeg; do
    if command -v "$tool" >/dev/null 2>&1; then
      echo "[ok] $tool"
    else
      echo "[missing] $tool (required for audio extraction/muting)"
      missing=1
    fi
  done
  if command -v whisper >/dev/null 2>&1; then
    echo "[ok] whisper CLI (optional, for AT1/AT2 ASR expert)"
  else
    echo "[optional] whisper CLI not found (needed only for AT1/AT2 ASR expert)"
  fi
  if command -v tesseract >/dev/null 2>&1; then
    echo "[ok] tesseract (optional, for OCR expert)"
  else
    echo "[optional] tesseract not found (needed only for OCR expert)"
  fi
  return "$missing"
}

if [[ "$CHECK_ONLY" == "1" ]]; then
  check_assets
  exit $?
fi

if [[ "$DOWNLOAD_QWEN" == "1" ]]; then
  download_qwen
fi
if [[ "$DOWNLOAD_EXPERTS" == "1" || -n "$WHISPER_MODEL" ]]; then
  # --whisper-model implies expert assets even with --qwen-only omitted
  if [[ "$DOWNLOAD_EXPERTS" == "1" ]]; then
    download_experts
  else
    DOWNLOAD_EXPERTS=1
    download_experts
  fi
fi

echo
echo "[done] Model download finished. Run 'bash scripts/download_models.sh --check' to verify."
