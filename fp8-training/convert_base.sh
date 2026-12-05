#!/usr/bin/env bash
# Import HuggingFace Qwen3.8-27B base model weights into Megatron-LM DCP format via Megatron-Bridge.
set -euo pipefail

: "${MEGATRON_RUNTIME:?Please source activate.sh or set MEGATRON_RUNTIME}"
: "${HF_MODEL_DIR:?Please set HF_MODEL_DIR to the local HuggingFace base model directory}"
: "${BASE_DCP_DIR:?Please set BASE_DCP_DIR to the output Megatron DCP directory}"

source "$MEGATRON_RUNTIME/activate.sh"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

TP_SIZE="${CONVERT_TP_SIZE:-4}"
NPROC="${CONVERT_NPROC:-$TP_SIZE}"

cd "$MEGATRON_RUNTIME/Megatron-Bridge"
"$MEGATRON_RUNTIME/venv/bin/python" -m torch.distributed.run \
  --standalone \
  --nproc_per_node="$NPROC" \
  scripts/conversion/run_conversion.py import \
  --device gpu \
  --hf-model "$HF_MODEL_DIR" \
  --megatron-path "$BASE_DCP_DIR" \
  --tp "$TP_SIZE" \
  --pp 1 \
  --ep 1 \
  --etp 1 \
  --torch-dtype bfloat16

echo "Base model imported to: $BASE_DCP_DIR/iter_0000000"
