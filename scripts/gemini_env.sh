# Shared Gemini/OpenAI-compatible API environment loader.
# Source from scripts after ROOT is set. It loads .env.local first, then lets an
# explicit GEMINI_CONFIG_FILE override Gemini key/base/model without committing
# local secrets.

# Gemini requests must not inherit the user's local proxy. All scripts sourcing
# this loader use a direct connection unless they explicitly implement a
# separate, reviewed transport outside this shared environment.
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY
unset http_proxy https_proxy all_proxy

if [[ -z "${ROOT:-}" ]]; then
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi

if [[ -f "$ROOT/.env.local" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT/.env.local"
  set +a
fi

_trim_gemini_env_value() {
  local value="$1"
  value="${value#"${value%%[![:space:]]*}"}"
  value="${value%"${value##*[![:space:]]}"}"
  printf '%s' "$value"
}

_load_gemini_config_file() {
  local config_path="$1"
  if [[ "$config_path" != /* ]]; then
    config_path="$ROOT/$config_path"
  fi
  if [[ ! -f "$config_path" ]]; then
    echo "GEMINI_CONFIG_FILE not found: $config_path" >&2
    return 2
  fi

  local raw line key value
  while IFS= read -r raw || [[ -n "$raw" ]]; do
    line="$(_trim_gemini_env_value "$raw")"
    if [[ -z "$line" || "$line" == \#* ]]; then
      continue
    fi
    if [[ "$line" == *=* ]]; then
      key="$(_trim_gemini_env_value "${line%%=*}")"
      value="$(_trim_gemini_env_value "${line#*=}")"
      case "$key" in
        api_key) export GEMINI_API_KEY="$value" ;;
        base_url) export GEMINI_BASE_URL="$value" ;;
        model) export GEMINI_MLLM_MODEL="$value" ;;
        endpoint_path) export GEMINI_ENDPOINT_PATH="$value" ;;
      esac
    elif [[ "$line" == sk-* ]]; then
      export GEMINI_API_KEY="$line"
    fi
  done < "$config_path"
}

if [[ -n "${GEMINI_CONFIG_FILE:-}" ]]; then
  _load_gemini_config_file "$GEMINI_CONFIG_FILE"
fi

unset -f _trim_gemini_env_value _load_gemini_config_file
