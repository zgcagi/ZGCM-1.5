# ZGCM-1.5 262K FP8 SFT Training Framework

[中文说明](README_zh.md)

Native **Megatron-LM** full-parameter supervised fine-tuning (SFT) framework for **ZGCM-1.5-27B** (`Qwen3.8-27B` hybrid Gated DeltaNet + GQA architecture) at **262,144 context length**.

## Highlights

- **Zero Upstream Source Modifications**: Runs directly on unmodified `Megatron-LM`, `Megatron-Bridge`, and `TransformerEngine` via official hooks and lightweight runtime plugins.
- **262K Document-Isolated THD Packing**: 16-token aligned offline L²-balanced bin packing (`build_packs.py`) + online exact-multiset DP load balancing and pinned prefetching (`packed_data.py`).
- **Topology & Memory Efficiency**: `TP=1, PP=1` with Ring Context Parallelism (`CP=8`), **Megatron-FSDP v1** (`optim_grads_params` + overlapped parameter all-gather & gradient reduce-scatter), and masked **Liger Fused Linear Cross-Entropy**.
- **Blockwise FP8 Mixed Precision**: `e4m3` blockwise scaling (`1×128` activations / `128×128` weights) with `first_last_layers_bf16=[2, 2]`, FP32 master weights, and FP32 gradient reduction.
- **Distributed Hybrid Muon Optimizer**: Single-wave batched `all_to_all_single` spectral orthogonalization across decomposed logical projection matrices (`fsdp_hybrid_muon.py`), natively compatible with `fsdp_dtensor` checkpointing (can also switch to standard `adam`).
- **Lossless Recompute Acceleration**: Pinned-host async prefetch replay cache for FlashAttention-3 (`fa3_replay_cache.py`) and terminal MLP `linear_fc2` forward GEMM skip (`te_terminal_fc2_replay.py`).

---

## Directory Layout

```text
fp8-training/
├── environment/
│   ├── setup_env.sh             # Environment builder (pins Megatron-LM, Bridge, Apex, TE, FA3)
│   └── requirements.txt         # Python package dependencies
├── encode_sft_data.py           # Step 1: Encode chat/multimodal JSONL(.gz) -> offline .pt windows + parquet
├── build_packs.py               # Step 2: Build 262K L^2-balanced document-isolated pack schedules
├── convert_base.sh              # Step 3: Import HuggingFace base model into Megatron DCP format
├── run_fp8_sft.sh               # Step 4: Distributed FP8 SFT training launcher
├── train.py                     # Native Megatron-LM SFT training entrypoint
├── packed_data.py               # 262K THD packed dataloader & DP L^2 balancer
├── fsdp_hybrid_muon.py          # Distributed optimizer extension
├── fa3_replay_cache.py          # FA3 recompute pinned-host async prefetch cache
├── te_terminal_fc2_replay.py    # Uniform recompute terminal MLP fc2 GEMM skip
├── compat.py                    # FA3 kwargs, TP=1 GDN conv1d stride alignment & communicator guards
└── export_to_hf.py              # Step 5: Export fsdp_dtensor checkpoint to BF16 HuggingFace safetensors
```

---

## End-to-End Quickstart

### 1. Environment Setup

```bash
export MEGATRON_RUNTIME=/path/to/megatron_runtime
bash environment/setup_env.sh
source "$MEGATRON_RUNTIME/activate.sh"
```

---

### 2. Data Preparation & 262K Packing

Training consumes pre-encoded `.pt` window records indexed by a Parquet table, followed by offline 262K packing.

#### Step 2a: Encode Trajectories (`encode_sft_data.py`)

`encode_sft_data.py` converts `.jsonl` or `.jsonl.gz` files (standard multi-turn `messages` + optional `tools`, images, `loss` / `message_loss_weights`, or pre-tokenized `input_ids` + `loss_ranges`) into offline windows and extracts deduplicated BF16 frozen vision embeddings when images are present:

```bash
python encode_sft_data.py \
  --input /path/to/ZGCM-1.5-Data/deepswe/train.jsonl.gz \
          /path/to/ZGCM-1.5-Data/nl2repo/train.jsonl.gz \
  --hf-model /path/to/Qwen3.8-27B \
  --out-dir /path/to/sft_dataset \
  --max-length 262144
```

> **Note on [`zgcagi/ZGCM-1.5-Data`](https://huggingface.co/datasets/zgcagi/ZGCM-1.5-Data)**: Most benchmark subsets provide `train.jsonl.gz` directly compatible with `encode_sft_data.py`. For subsets with specialized event-stream or segmented asset schemas (such as `terminal-bench` or `workspace-bench`), extract their rendered training windows / token loss ranges as documented in the dataset card and pass them as `{input_ids, loss_ranges}` JSONL or write `.pt` records matching the schema below:
> - `runtime/records/<name>.pt`: `{"input_ids": int32[L], "loss_mask": uint8[L], "position_ids": int32[4, L] (optional mRoPE), "vision_refs": [{"key": sha256, "start": s, "end": e}]}`
> - `all_train/train.parquet`: columns `id, file, tokens, supervised_tokens, benchmark, multimodal`

#### Step 2b: Build 262K L²-Balanced Packs (`build_packs.py`)

```bash
python build_packs.py \
  --data-dir /path/to/sft_dataset \
  --out-dir /path/to/sft_packs \
  --capacity 262144 \
  --gbs 8 \
  --epochs 3
```

---

### 3. Import HuggingFace Base Model to Megatron DCP

Import the HuggingFace `Qwen3.8-27B` checkpoint into Megatron distributed checkpoint format:

```bash
export HF_MODEL_DIR=/path/to/Qwen3.8-27B
export BASE_DCP_DIR=/path/to/base_dcp
bash convert_base.sh
```

---

### 4. Launch Distributed FP8 Training

Launch `run_fp8_sft.sh` via standard `torchrun` multi-node / multi-GPU environment variables (`NNODES`, `NPROC_PER_NODE`, `NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT`):

```bash
export MEGATRON_RUNTIME=/path/to/megatron_runtime
export HF_MODEL_DIR=/path/to/Qwen3.8-27B
export BASE_DCP_ITER_DIR=/path/to/base_dcp/iter_0000000
export SFT_DATA_ROOT=/path/to/sft_dataset/runtime
export SFT_PACK_DIR=/path/to/sft_packs
export SFT_OUT_DIR=/path/to/outputs/zgcm_fp8_run

bash run_fp8_sft.sh
```

#### Common Optional Environment Knobs

| Variable | Default | Description |
|---|---|---|
| `SFT_PRECISION` | `fp8` | `fp8` (Blockwise E4M3 + first/last 2 layers BF16) or `bf16` |
| `SFT_OPTIMIZER` | `hybrid_muon` | Optimizer backend (`hybrid_muon` or `adam`) |
| `SFT_LR` / `SFT_MIN_LR` | `1e-5` / `1e-6` | Peak and minimum learning rate under cosine decay |
| `SFT_GBS` | `8` | Global batch size in 262K packs |
| `SFT_SAVE_INTERVAL` | `150` | Checkpoint save interval (`fsdp_dtensor` format) |
| `SFT_LOAD_DIR` | *(unset)* | Path to `<run>/checkpoints` directory when resuming training |
| `SFT_FA3_REPLAY_CACHE` | `1` | Enable (`1`) or disable (`0`) FA3 pinned-host recompute replay cache |
| `SFT_TERMINAL_FC2_REPLAY` | `1` | Enable (`1`) or disable (`0`) terminal MLP `fc2` recompute GEMM skip |

---

### 5. Export Checkpoint to BF16 HuggingFace Format

Convert any saved `fsdp_dtensor` iteration checkpoint (FP32 master weights) back into a standard BF16 HuggingFace Safetensors directory (merging the frozen visual tower from `--base-hf` and verifying read-back integrity) for direct serving with vLLM / SGLang:

```bash
source "$MEGATRON_RUNTIME/activate.sh"

python export_to_hf.py \
  --base-hf /path/to/Qwen3.8-27B \
  --ckpt /path/to/outputs/zgcm_fp8_run/train/checkpoints/iter_0001000 \
  --out /path/to/exported_hf_model \
  --export
```
