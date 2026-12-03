#!/usr/bin/env bash
# Launch distributed 262K Blockwise FP8 SFT on Megatron-LM.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

: "${MEGATRON_RUNTIME:?Please set MEGATRON_RUNTIME (created by environment/setup_env.sh)}"
: "${HF_MODEL_DIR:?Please set HF_MODEL_DIR (local HuggingFace Qwen3.8-27B directory)}"
: "${BASE_DCP_ITER_DIR:?Please set BASE_DCP_ITER_DIR (e.g. /path/to/base_dcp/iter_0000000)}"
: "${SFT_DATA_ROOT:?Please set SFT_DATA_ROOT (e.g. /path/to/dataset/runtime)}"
: "${SFT_PACK_DIR:?Please set SFT_PACK_DIR (directory containing packs.jsonl & packing_report.json)}"
: "${SFT_OUT_DIR:?Please set SFT_OUT_DIR (output directory for logs & checkpoints)}"

source "$MEGATRON_RUNTIME/activate.sh"
export PYTHONPATH="$SCRIPT_DIR:$PYTHONPATH"
PY="$MEGATRON_RUNTIME/venv/bin/python"

NNODES="${NNODES:-1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
NODE_RANK="${NODE_RANK:-${RANK:-0}}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
unset CUDA_DEVICE_MAX_CONNECTIONS

export NVTE_ALLOW_NONDETERMINISTIC_ALGO=1
export NVTE_FLASH_ATTN=1
export NVTE_FUSED_ATTN=0
export NVTE_UNFUSED_ATTN=0

export SFT_PRECISION="${SFT_PRECISION:-fp8}"
export SFT_OPTIMIZER="${SFT_OPTIMIZER:-hybrid_muon}"
export SFT_MUON_MOMENTUM="${SFT_MUON_MOMENTUM:-0.95}"
export SFT_MUON_LR_MULT="${SFT_MUON_LR_MULT:-1.0}"
export SFT_FP8_FORMAT="${SFT_FP8_FORMAT:-e4m3}"
export SFT_FP8_RECIPE="${SFT_FP8_RECIPE:-blockwise}"
export SFT_FP8_PARAM_GATHER="${SFT_FP8_PARAM_GATHER:-0}"
export SFT_DISABLE_PARAM_TRANSPOSE_CACHE="${SFT_DISABLE_PARAM_TRANSPOSE_CACHE:-1}"
export SFT_FP8_WGRAD="${SFT_FP8_WGRAD:-1}"
export SFT_FIRST_LAST_LAYERS_BF16="${SFT_FIRST_LAST_LAYERS_BF16:-1}"
export SFT_NUM_LAYERS_START_BF16="${SFT_NUM_LAYERS_START_BF16:-2}"
export SFT_NUM_LAYERS_END_BF16="${SFT_NUM_LAYERS_END_BF16:-2}"

export SFT_HEAD_MODE="${SFT_HEAD_MODE:-liger}"
export SFT_FSDP_HEAD_PREHOOK=1
export SFT_GDN_FUSION="${SFT_GDN_FUSION:-1}"
export SFT_DP_BALANCE="${SFT_DP_BALANCE:-1}"
export SFT_PREFETCH_DEPTH="${SFT_PREFETCH_DEPTH:-4}"
export SFT_PIN_MEMORY="${SFT_PIN_MEMORY:-1}"
export SFT_FINALIZE_EMPTY_CACHE_FREE_GIB="${SFT_FINALIZE_EMPTY_CACHE_FREE_GIB:-4.0}"

export SFT_FA3_REPLAY_CACHE="${SFT_FA3_REPLAY_CACHE:-1}"
export SFT_FA3_REPLAY_GPU_LAYERS="${SFT_FA3_REPLAY_GPU_LAYERS:-0}"
export SFT_FA3_REPLAY_PREFETCH_AHEAD="${SFT_FA3_REPLAY_PREFETCH_AHEAD:-1}"
export SFT_TERMINAL_FC2_REPLAY="${SFT_TERMINAL_FC2_REPLAY:-1}"

export SFT_RECOMPUTE_GRANULARITY="${SFT_RECOMPUTE_GRANULARITY:-full}"
export SFT_RECOMPUTE_METHOD="${SFT_RECOMPUTE_METHOD:-uniform}"
export SFT_RECOMPUTE_NUM_LAYERS="${SFT_RECOMPUTE_NUM_LAYERS:-4}"

export PYTORCH_ALLOC_CONF="expandable_segments:True"

export SFT_RUN_DIR="$SFT_OUT_DIR/train"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/zgcm_sft_triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/zgcm_sft_inductor}"
mkdir -p "$SFT_RUN_DIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

GBS="${SFT_GBS:-8}"
CAPACITY="${SFT_PACK_CAPACITY:-262144}"
SAVE_INTERVAL="${SFT_SAVE_INTERVAL:-150}"

if [[ -z "${SFT_TRAIN_ITERS:-}" ]]; then
  TRAIN_ITERS=$("$PY" - "$SFT_PACK_DIR/packing_report.json" "$GBS" <<'EOF'
import json, sys
r = json.loads(open(sys.argv[1]).read())
gbs = int(sys.argv[2])
epochs = int(r.get("epochs", 3))
print(epochs * (int(r["padded_packs_per_epoch"]) // gbs))
EOF
)
else
  TRAIN_ITERS="$SFT_TRAIN_ITERS"
fi
DECAY_ITERS="${SFT_DECAY_ITERS:-$TRAIN_ITERS}"

EXTRA_ARGS=()
if [[ "$SFT_PRECISION" == "fp8" ]]; then
  EXTRA_ARGS+=(--fp8-format "$SFT_FP8_FORMAT" --fp8-recipe "$SFT_FP8_RECIPE")
  if [[ "$SFT_FIRST_LAST_LAYERS_BF16" == "1" ]]; then
    EXTRA_ARGS+=(
      --first-last-layers-bf16
      --num-layers-at-start-in-bf16 "$SFT_NUM_LAYERS_START_BF16"
      --num-layers-at-end-in-bf16 "$SFT_NUM_LAYERS_END_BF16"
    )
  fi
fi
if [[ "$SAVE_INTERVAL" != "0" ]]; then
  EXTRA_ARGS+=(--save "$SFT_RUN_DIR/checkpoints" --save-interval "$SAVE_INTERVAL")
fi
if [[ -n "${SFT_LOAD_DIR:-}" ]]; then
  EXTRA_ARGS+=(--load "$SFT_LOAD_DIR")
fi

"$PY" -m torch.distributed.run \
  --nnodes="$NNODES" \
  --nproc_per_node="$NPROC_PER_NODE" \
  --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" \
  --master_port="$MASTER_PORT" \
  "$SCRIPT_DIR/train.py" \
  --tensor-model-parallel-size 1 \
  --pipeline-model-parallel-size 1 \
  --context-parallel-size "${SFT_CP_SIZE:-8}" \
  --num-layers "${SFT_NUM_LAYERS:-128}" \
  --hidden-size "${SFT_HIDDEN_SIZE:-5120}" \
  --num-attention-heads "${SFT_NUM_HEADS:-24}" \
  --kv-channels "${SFT_KV_CHANNELS:-256}" \
  --ffn-hidden-size "${SFT_FFN_HIDDEN_SIZE:-17408}" \
  --group-query-attention \
  --num-query-groups "${SFT_NUM_QUERY_GROUPS:-4}" \
  --seq-length "$CAPACITY" \
  --max-position-embeddings "$CAPACITY" \
  --tokenizer-type NullTokenizer \
  --vocab-size "${SFT_VOCAB_SIZE:-248320}" \
  --micro-batch-size 1 \
  --global-batch-size "$GBS" \
  --train-iters "$TRAIN_ITERS" \
  --eval-iters 0 \
  --dataloader-type external \
  --num-workers 0 \
  --bf16 \
  --attention-backend flash \
  --flash-attention-version 3 \
  --lr "${SFT_LR:-1e-5}" \
  --min-lr "${SFT_MIN_LR:-1e-6}" \
  --lr-decay-style cosine \
  --lr-decay-iters "$DECAY_ITERS" \
  --lr-warmup-iters "${SFT_WARMUP_ITERS:-0}" \
  --weight-decay "${SFT_WEIGHT_DECAY:-0}" \
  --adam-beta1 0.9 \
  --adam-beta2 0.95 \
  --adam-eps 1e-8 \
  --clip-grad 1.0 \
  --seed "${SFT_SEED:-42}" \
  --log-interval 1 \
  --distributed-timeout-minutes 30 \
  --use-megatron-fsdp \
  --megatron-fsdp-version 1 \
  --data-parallel-sharding-strategy optim_grads_params \
  --megatron-fsdp-main-grads-dtype fp32 \
  --megatron-fsdp-grad-comm-dtype "${SFT_GRAD_COMM_DTYPE:-fp32}" \
  --use-distributed-optimizer \
  --overlap-grad-reduce \
  --overlap-param-gather \
  --ckpt-format fsdp_dtensor \
  "${EXTRA_ARGS[@]}" 2>&1 | tee "$SFT_RUN_DIR/rank_${NODE_RANK}.log"
