#!/usr/bin/env bash
# Environment setup for 262K Megatron-FSDP Blockwise FP8 SFT.
# Installs pinned upstream commits of Megatron-LM, Megatron-Bridge, and Apex (zero source patches).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_ROOT="${MEGATRON_RUNTIME:-$(pwd)/megatron_runtime}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
MAX_JOBS="${MAX_JOBS:-8}"

MEGATRON_LM_COMMIT="e54d3896a1c5ce14b08d0a493a078c77c01a182c"
MEGATRON_BRIDGE_COMMIT="60f7921aa13bff30d801c6b37c063a29786e3626"
APEX_COMMIT="4db540366dd9e3c1545825550685f630e3efbe01"
FA3_REPO="https://github.com/Dao-AILab/flash-attention.git"

mkdir -p "$RUNTIME_ROOT"
cd "$RUNTIME_ROOT"

export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

if ! command -v uv >/dev/null 2>&1; then
  echo "[1/5] Installing uv..."
  pip install --upgrade uv
fi

echo "[1/5] Creating virtual environment at $RUNTIME_ROOT/venv..."
if [[ ! -d "$RUNTIME_ROOT/venv" ]]; then
  uv venv --python "$PYTHON_BIN" "$RUNTIME_ROOT/venv"
fi
PY="$RUNTIME_ROOT/venv/bin/python"

echo "[2/5] Installing PyTorch and Python dependencies..."
if [[ -n "${PYTORCH_INDEX_URL:-}" ]]; then
  uv pip install --python "$PY" torch torchvision --index-url "$PYTORCH_INDEX_URL"
else
  uv pip install --python "$PY" torch torchvision
fi
uv pip install --python "$PY" -r "$SCRIPT_DIR/requirements.txt"

echo "[3/5] Installing kernel extensions (Transformer Engine, Apex, FlashAttention-3)..."
NVTE_FRAMEWORK=pytorch MAX_JOBS="$MAX_JOBS" \
  uv pip install --python "$PY" --no-build-isolation "transformer-engine[pytorch]==2.16.0"

if [[ ! -d "$RUNTIME_ROOT/apex/.git" ]]; then
  git clone https://github.com/NVIDIA/apex.git "$RUNTIME_ROOT/apex"
fi
git -C "$RUNTIME_ROOT/apex" fetch origin "$APEX_COMMIT" || git -C "$RUNTIME_ROOT/apex" fetch --all
git -C "$RUNTIME_ROOT/apex" checkout "$APEX_COMMIT"
MAX_JOBS="$MAX_JOBS" APEX_PARALLEL_BUILD="$MAX_JOBS" NVCC_APPEND_FLAGS="--threads 2" \
  APEX_CPP_EXT=1 APEX_CUDA_EXT=1 \
  uv pip install --python "$PY" --no-deps --no-build-isolation "$RUNTIME_ROOT/apex"

if [[ ! -d "$RUNTIME_ROOT/flash-attention/.git" ]]; then
  git clone "$FA3_REPO" "$RUNTIME_ROOT/flash-attention"
fi
MAX_JOBS="$MAX_JOBS" \
  uv pip install --python "$PY" --no-build-isolation "$RUNTIME_ROOT/flash-attention/hopper"

echo "[4/5] Cloning and linking unmodified Megatron-LM & Megatron-Bridge..."
if [[ ! -d "$RUNTIME_ROOT/Megatron-LM/.git" ]]; then
  git clone https://github.com/NVIDIA/Megatron-LM.git "$RUNTIME_ROOT/Megatron-LM"
fi
git -C "$RUNTIME_ROOT/Megatron-LM" fetch origin "$MEGATRON_LM_COMMIT" || git -C "$RUNTIME_ROOT/Megatron-LM" fetch --all
git -C "$RUNTIME_ROOT/Megatron-LM" checkout "$MEGATRON_LM_COMMIT"
uv pip install --python "$PY" --no-deps --no-build-isolation -e "$RUNTIME_ROOT/Megatron-LM"

if [[ ! -d "$RUNTIME_ROOT/Megatron-Bridge/.git" ]]; then
  git clone https://github.com/NVIDIA-NeMo/Megatron-Bridge.git "$RUNTIME_ROOT/Megatron-Bridge"
fi
git -C "$RUNTIME_ROOT/Megatron-Bridge" fetch origin "$MEGATRON_BRIDGE_COMMIT" || git -C "$RUNTIME_ROOT/Megatron-Bridge" fetch --all
git -C "$RUNTIME_ROOT/Megatron-Bridge" checkout "$MEGATRON_BRIDGE_COMMIT"
uv pip install --python "$PY" --no-deps --no-build-isolation -e "$RUNTIME_ROOT/Megatron-Bridge"

cat > "$RUNTIME_ROOT/activate.sh" <<EOF
#!/usr/bin/env bash
export MEGATRON_RUNTIME="$RUNTIME_ROOT"
export CUDA_HOME="\${CUDA_HOME:-$CUDA_HOME}"
export PATH="\$MEGATRON_RUNTIME/venv/bin:\$CUDA_HOME/bin:\$PATH"
export LD_LIBRARY_PATH="\$CUDA_HOME/lib64:\${LD_LIBRARY_PATH:-}"
export PYTHONPATH="\$MEGATRON_RUNTIME/Megatron-LM:\$MEGATRON_RUNTIME/Megatron-Bridge/src:\${PYTHONPATH:-}"
EOF
chmod +x "$RUNTIME_ROOT/activate.sh"

echo "[5/5] Verifying core module imports..."
source "$RUNTIME_ROOT/activate.sh"
"$PY" - <<'PYCHECK'
import torch
import transformer_engine as te
import flash_attn_interface as fa3
import fla
import liger_kernel
import megatron.core
import megatron.bridge

print(
    f"Environment OK | torch={torch.__version__} | TE={te.__version__} | "
    f"mcore={megatron.core.__version__} | FA3={fa3.__file__}"
)
PYCHECK
echo "Setup complete. Activate with: source $RUNTIME_ROOT/activate.sh"
