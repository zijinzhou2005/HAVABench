#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_ROOT="${ROOT}/outputs/mova_generation_20260727/selected280"
SERVER_OUTPUT="${RUN_ROOT}/server_outputs"
SERVER_LOG="${RUN_ROOT}/logs/sglang_server.log"
CLIENT_LOG="${RUN_ROOT}/logs/selected280_client.log"
SERVER_EXIT="${RUN_ROOT}/sglang_server.exit"
CLIENT_EXIT="${RUN_ROOT}/selected280_client.exit"
SERVER_SESSION="havabench_mova_selected280_server"
CLIENT_SESSION="havabench_mova_selected280_client"
SERVER_URL="http://127.0.0.1:30002"
SGLANG="sglang"
PYTHON="python3"
MODEL="$ROOT/videogen/MOVA/checkpoints/MOVA-720p"

mkdir -p "${RUN_ROOT}/logs" "${SERVER_OUTPUT}"
rm -f "${SERVER_EXIT}" "${CLIENT_EXIT}"

if tmux has-session -t "${SERVER_SESSION}" 2>/dev/null; then
  echo "Server session already exists: ${SERVER_SESSION}" >&2
  exit 2
fi
if tmux has-session -t "${CLIENT_SESSION}" 2>/dev/null; then
  echo "Client session already exists: ${CLIENT_SESSION}" >&2
  exit 2
fi

server_cmd=$(cat <<EOF
set -o pipefail
cd $(printf %q "${ROOT}")
$(printf %q "${SGLANG}") serve \
  --model-type diffusion \
  --model-path $(printf %q "${MODEL}") \
  --num-gpus 8 \
  --tp-size 1 \
  --sp-degree 8 \
  --ulysses-degree 4 \
  --ring-degree 2 \
  --dit-cpu-offload \
  --text-encoder-cpu-offload \
  --image-encoder-cpu-offload \
  --vae-cpu-offload \
  --pin-cpu-memory \
  --enable-torch-compile \
  --master-port 30005 \
  --scheduler-port 5616 \
  --host 127.0.0.1 \
  --port 30002 \
  --strict-ports \
  --output-path $(printf %q "${SERVER_OUTPUT}") \
  >>$(printf %q "${SERVER_LOG}") 2>&1
status=\$?
printf '%s\n' "\$status" >$(printf %q "${SERVER_EXIT}")
exit "\$status"
EOF
)
tmux new-session -d -s "${SERVER_SESSION}" "bash -lc $(printf %q "${server_cmd}")"

ready=0
for _ in $(seq 1 120); do
  if curl -fsS "${SERVER_URL}/health" >/dev/null 2>&1; then
    ready=1
    break
  fi
  if ! tmux has-session -t "${SERVER_SESSION}" 2>/dev/null; then
    echo "MOVA server exited before becoming healthy." >&2
    tail -n 80 "${SERVER_LOG}" >&2 || true
    exit 3
  fi
  sleep 5
done
if [[ "${ready}" != 1 ]]; then
  echo "MOVA server did not become healthy within 10 minutes." >&2
  exit 4
fi

client_cmd=$(cat <<EOF
set -o pipefail
cd $(printf %q "${ROOT}")
$(printf %q "${PYTHON}") agents/code/run_mova_selected80_via_sglang.py \
  --server $(printf %q "${SERVER_URL}") \
  --selection paper/aaai2027/artifacts/mova_selected280_20260727/selection_280.csv \
  --expected-jobs 280 \
  --output-root data/videos/mova720_selected280 \
  --reuse-root data/videos/mova720_selected80 \
  --run-root outputs/mova_generation_20260727/selected280 \
  >>$(printf %q "${CLIENT_LOG}") 2>&1
status=\$?
printf '%s\n' "\$status" >$(printf %q "${CLIENT_EXIT}")
exit "\$status"
EOF
)
tmux new-session -d -s "${CLIENT_SESSION}" "bash -lc $(printf %q "${client_cmd}")"

echo "server_session=${SERVER_SESSION}"
echo "client_session=${CLIENT_SESSION}"
echo "server_url=${SERVER_URL}"
echo "server_log=${SERVER_LOG}"
echo "client_log=${CLIENT_LOG}"
