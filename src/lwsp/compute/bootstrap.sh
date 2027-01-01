# Sets up a rented GPU machine, then starts the control plane and the coding agent.
# bootstrap.py puts the values this script uses, all in capitals, above it. Safe to run again.
set -euo pipefail

export HF_HOME HF_XET_HIGH_PERFORMANCE=1 UV_HTTP_TIMEOUT=300
export LWSP_ISOLATED_HOME=1
export IS_SANDBOX=1  # these machines run as root, where Claude Code otherwise refuses --dangerously-skip-permissions
export LWSP_URL="http://127.0.0.1:$PORT"
mkdir -p "$HF_HOME" "$WORK_DIR"

agent_env=()  # what the agent's terminal needs to be told, because tmux starts with a clean environment
if [[ -n "$CACHE_DIR" ]]; then  # keep compiled kernels between sessions
  export VLLM_CACHE_ROOT="$CACHE_DIR/vllm" FLASHINFER_WORKSPACE_BASE="$CACHE_DIR/flashinfer"
  export TORCHINDUCTOR_CACHE_DIR="$CACHE_DIR/torchinductor" TRITON_CACHE_DIR="$CACHE_DIR/triton"
  for name in VLLM_CACHE_ROOT FLASHINFER_WORKSPACE_BASE TORCHINDUCTOR_CACHE_DIR TRITON_CACHE_DIR; do
    mkdir -p "${!name}"
    agent_env+=(-e "$name=${!name}")
  done
fi

# Minimal CUDA images may lack both curl and tmux.
if ! command -v tmux >/dev/null || ! command -v curl >/dev/null; then
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y tmux curl ca-certificates
fi
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

python="$VENV/bin/python"
if [[ ! -x "$python" ]]; then
  echo "[lwsp] Creating the Python environment..."
  if [[ -n "$USE_IMAGE_ENGINE" ]]; then
    uv venv --seed --system-site-packages --python "$(command -v python3)" "$VENV"
  else
    uv venv --python 3.12 "$VENV"
  fi
fi
echo "[lwsp] Installing lwsp ($ENGINE)..."
if [[ -n "$USE_IMAGE_ENGINE" ]]; then
  "$python" -m pip install "${PACKAGES[@]}"
elif [[ -n "$PREBAKED" ]]; then
  uv pip install --no-deps --python "$python" "${PACKAGES[@]}"
else
  uv pip install --python "$python" "${PACKAGES[@]}"
fi
"$python" -c "import lwsp, torch"
if [[ "$ENGINE" != mock ]]; then
  # Check this now, because the engine would only fail after the model is downloaded.
  if ! gpu_error="$("$python" -W ignore -c "import torch; torch.zeros(1).cuda()" 2>&1)"; then
    echo "The GPU doesn't work with this version of PyTorch: $(tail -n 1 <<< "$gpu_error" | cut -c1-300)" >&2
    echo "If its driver is too old, choose another --gpu or --provider. Launching again may give you the same machine." >&2
    exit 1
  fi
  "$python" -c "import $ENGINE"
fi

export PATH="$VENV/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
PYTHONPATH="$("$python" -c 'import site; print(site.getsitepackages()[0])'):${PYTHONPATH:-}"
export PYTHONPATH

if ! command -v -- "$AGENT" >/dev/null; then
  if [[ -n "$AGENT_INSTALLER" ]]; then
    echo "[lwsp] Installing coding agent '$AGENT'..."
    bash -c "$AGENT_INSTALLER"
  elif [[ -n "$AGENT_PACKAGE" ]]; then
    echo "[lwsp] Installing coding agent '$AGENT' ($AGENT_PACKAGE)..."
    if ! command -v npm >/dev/null || ! node -e 'process.exit(Number(process.versions.node.split(".")[0]) < 22 ? 1 : 0)'; then
      uv pip install --python "$python" 'nodejs-wheel==24.22.1'
      hash -r
    fi
    npm install --global --prefix "$VENV" "$AGENT_PACKAGE"
  else
    echo "Agent '$AGENT' is unavailable. Install it in the image or select claude, codex, opencode or agy." >&2
    exit 1
  fi
  hash -r
fi
if [[ -n "$AGENT_PACKAGE$AGENT_INSTALLER" ]]; then "$AGENT" --version; fi

# A copied Codex sign-in is a file, so tell Codex to read it from there and not from a system keychain.
if [[ "$AGENT" == codex && -f "$HOME/.codex/auth.json" ]]; then
  if ! grep -q cli_auth_credentials_store "$HOME/.codex/config.toml" 2>/dev/null; then
    printf '\ncli_auth_credentials_store = "file"\n' >> "$HOME/.codex/config.toml"
  fi
fi

if [[ -n "$SEED_ARCHIVE" && -f "$SEED_ARCHIVE" ]]; then
  echo "[lwsp] Restoring the saved session..."
  "$python" -m lwsp.agent_state restore "$SEED_ARCHIVE" --work-dir "$WORK_DIR" --agent "$AGENT" \
    --marker-file "$CHAT_RESTORED" ${RESUME_CHAT:+--resume-chat}
  rm -f "$SEED_ARCHIVE"
fi

pidfile="$WORK_DIR/.lwsp-runner-$PORT.pid"
"$python" -m lwsp.server.previous "$pidfile" "$WORK_DIR" "$PORT"
# The server listens on all interfaces here, so never start it without a non-blank key.
key="${LWSP_API_KEY:-}"
if [[ -z "${key//[[:space:]]/}" ]]; then
  echo "LWSP_API_KEY is missing; refusing to start an unprotected control plane." >&2
  exit 1
fi
echo "[lwsp] Starting $ENGINE and the control plane on $MODEL..."
nohup "$python" -m lwsp.server.runner --config "$SERVER_CONFIG" > "$CONTROL_LOG" 2>&1 &
runner=$!
echo "$runner" > "$pidfile"

# Wait until the engine is up, showing the latest line of its log now and then.
last_hint=""
for ((i = 1; i <= WAIT_S; i++)); do
  if ! kill -0 "$runner" 2>/dev/null; then
    tail -50 "$CONTROL_LOG" >&2
    if [[ -f "$ENGINE_LOG" ]]; then
      echo "--- engine log ---" >&2
      tail -30 "$ENGINE_LOG" >&2
      echo "--- first errors in the engine log ---" >&2  # the cause is often far above the last lines
      grep -E '(Error|Exception): ' "$ENGINE_LOG" | cut -c1-300 | head -4 >&2 || true
    fi
    exit 1
  fi
  if curl -sf "$LWSP_URL/health" >/dev/null 2>&1; then break; fi
  if ((i % 10 == 0)); then
    log="$CONTROL_LOG"
    if [[ -s "$ENGINE_LOG" ]]; then log="$ENGINE_LOG"; fi
    hint="$(tail -n 1 "$log" | tr -d '\r' | cut -c1-140)"
    if [[ -n "$hint" && "$hint" != "$last_hint" ]]; then
      echo "[lwsp] $hint"
      last_hint="$hint"
    fi
  fi
  sleep 1
done
curl -sf "$LWSP_URL/health" >/dev/null

# The agent runs in tmux, so you can leave and come back.
if ! tmux has-session -t "=$TMUX_SESSION" 2>/dev/null; then
  for name in PATH PYTHONPATH LWSP_URL IS_SANDBOX HF_HOME HF_XET_HIGH_PERFORMANCE; do
    agent_env+=(-e "$name=${!name}")
  done
  tmux new-session -d -s "$TMUX_SESSION" -c "$WORK_DIR" "${agent_env[@]}" "$AGENT_COMMAND"
fi
sleep 1
if ! tmux has-session -t "=$TMUX_SESSION" 2>/dev/null; then
  echo "Agent '$AGENT' exited during startup. Check its arguments and authentication." >&2
  exit 1
fi
echo "[lwsp] Setup complete."
