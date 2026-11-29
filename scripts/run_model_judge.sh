#!/usr/bin/env bash
set -euo pipefail
SOURCE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CAMCAT_STUDIO_DATA="${CAMCAT_STUDIO_DATA:-/data/zjr/camcat_studio}"
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$CAMCAT_STUDIO_DATA/tmp"
export TORCH_HOME="$CAMCAT_STUDIO_DATA/cache/torch"
export HF_HOME="$CAMCAT_STUDIO_DATA/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export TORCH_EXTENSIONS_DIR="$CAMCAT_STUDIO_DATA/cache/torch_extensions"
export MPLCONFIGDIR="$CAMCAT_STUDIO_DATA/cache/matplotlib"
export XDG_CACHE_HOME="$CAMCAT_STUDIO_DATA/cache/xdg"
export CUDA_CACHE_PATH="$CAMCAT_STUDIO_DATA/cache/cuda"
export NUMBA_CACHE_DIR="$CAMCAT_STUDIO_DATA/cache/numba"
export TRITON_CACHE_DIR="$CAMCAT_STUDIO_DATA/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$CAMCAT_STUDIO_DATA/cache/torchinductor"
export TVM_FFI_CACHE_DIR="$CAMCAT_STUDIO_DATA/cache/tvm-ffi"
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0
export LANGCHAIN_TRACING_V2=false
export LANGSMITH_TRACING=false
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export PATH="$CAMCAT_STUDIO_DATA/tools/ffmpeg:$PATH"
export NO_PROXY="127.0.0.1,localhost,::1${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
export PIP_CACHE_DIR="$CAMCAT_STUDIO_DATA/cache/pip"
export RUFF_CACHE_DIR="$CAMCAT_STUDIO_DATA/cache/ruff"
export PYTHONPATH="$SOURCE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ -f "$CAMCAT_STUDIO_DATA/config/fonts.conf" ]]; then
  export FONTCONFIG_FILE="$CAMCAT_STUDIO_DATA/config/fonts.conf"
fi
mkdir -p "$TMPDIR" "$TORCH_HOME" "$HF_HUB_CACHE" "$TORCH_EXTENSIONS_DIR" "$MPLCONFIGDIR" \
  "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$NUMBA_CACHE_DIR" "$TRITON_CACHE_DIR" \
  "$TORCHINDUCTOR_CACHE_DIR" "$TVM_FFI_CACHE_DIR" "$CAMCAT_STUDIO_DATA/judge/logs"
cd -- "$SOURCE_ROOT"
ACTION="${1:-status}"
if [[ $# -gt 0 ]]; then shift; fi
TAG="${CAMCAT_JUDGE_TAG:-judge_v1_20261123}"
if [[ ! "$TAG" =~ ^[a-zA-Z0-9_-]+$ ]]; then echo 'Invalid tag' >&2; exit 2; fi
OUTPUT="$CAMCAT_STUDIO_DATA/benchmarks/runs/model_judge/$TAG"
UNIT="camcat-model-judge-$TAG"
case "$ACTION" in
  setup)
    if [[ ! -x "$CAMCAT_STUDIO_DATA/judge-venv/bin/python" ]]; then
      "$CAMCAT_STUDIO_DATA/venv/bin/python" -B -m venv "$CAMCAT_STUDIO_DATA/judge-venv"
    fi
    "$CAMCAT_STUDIO_DATA/judge-venv/bin/pip" install -r requirements.judge.txt
    "$CAMCAT_STUDIO_DATA/judge-venv/bin/pip" freeze > "$CAMCAT_STUDIO_DATA/judge/dependencies.lock.txt"
    ;;
  run|prepare)
    ARGS=()
    if [[ "$ACTION" == prepare ]]; then ARGS+=(--prepare-only); fi
    exec "$CAMCAT_STUDIO_DATA/judge-venv/bin/python" -B -u -m scripts.run_model_judge \
      --tag "$TAG" "${ARGS[@]}" "$@"
    ;;
  transcribe)
    exec "$CAMCAT_STUDIO_DATA/asr-venv/bin/python" -B -u \
      -m scripts.judge_repurpose_media transcribe "$@"
    ;;
  render)
    exec "$CAMCAT_STUDIO_DATA/judge-venv/bin/python" -B -u \
      -m scripts.judge_repurpose_media render "$@"
    ;;
  start)
    mkdir -p "$OUTPUT"
    exec systemd-run --user --collect --unit="$UNIT" --property="WorkingDirectory=$SOURCE_ROOT" \
      --property="EnvironmentFile=-$CAMCAT_STUDIO_DATA/config/network.env" \
      --property=MemoryMax=72G --property=CPUQuota=800% --property=TasksMax=1024 \
      --property=TimeoutStopSec=45 --property=Restart=no \
      --property=IOSchedulingClass=best-effort --property=IOSchedulingPriority=7 \
      --property="StandardOutput=append:$OUTPUT/queue.log" \
      --property="StandardError=append:$OUTPUT/queue.log" \
      --setenv="CAMCAT_JUDGE_TAG=$TAG" \
      /bin/bash "$SOURCE_ROOT/scripts/run_model_judge.sh" run "$@"
    ;;
  status)
    exec "$CAMCAT_STUDIO_DATA/venv/bin/python" -B -m scripts.judge_status "$OUTPUT"
    ;;
  stop) exec systemctl --user stop "$UNIT" ;;
  logs) exec tail -n 45 -f "$OUTPUT/queue.log" ;;
  *) echo 'Usage: run_model_judge.sh {setup|prepare|start|status|logs|stop} [--retry-errors]' >&2; exit 2 ;;
esac
