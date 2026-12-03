# ZGCM-1.5 262K FP8 全参数 SFT 训练框架

[English Documentation](README.md)

面向 **ZGCM-1.5-27B**（基于 `Qwen3.8-27B` Gated DeltaNet + GQA 混合架构）的原生 **Megatron-LM** **262,144 超长上下文**全参数监督微调（SFT）训练框架。

## 核心特性

- **上游框架零源码修改**：直接基于原版 `Megatron-LM`、`Megatron-Bridge` 与 `TransformerEngine` 运行，全部定制通过官方扩展接口与轻量运行时插件挂载。
- **262K 样本隔离 THD 打包与均衡**：离线 16-token 对齐与 L² 最小堆均衡装箱（`build_packs.py`）+ 在线精确多重集 DP 负载均衡与异步锁页内存预取（`packed_data.py`）。
- **高效并行与低显存开销**：采用 `TP=1, PP=1` 配合上下文并行（`CP=8`）、**Megatron-FSDP v1**（`optim_grads_params` 全分片与通信计算重叠）及带监督掩码过滤的 **Liger Fused Linear Cross-Entropy**。
- **Blockwise FP8 混合精度**：采用 `e4m3` 分块在线缩放（激活 `1×128` / 权重 `128×128`），首尾各 2 个子层保持 BF16（`first_last_layers_bf16=[2, 2]`），保留 FP32 主权重与 FP32 梯度归约。
- **分布式单波次 Hybrid Muon 优化器**：将隐藏层融合权重解耦还原为独立逻辑子矩阵，通过单波次预分配缓冲 `all_to_all_single` 完成全并行谱正交化更新（`fsdp_hybrid_muon.py`），原生兼容 `fsdp_dtensor` 存盘续训（也可一键切回标准 `adam`）。
- **无损重计算加速**：内置 FlashAttention-3 主机锁页内存池异步预取重放缓存（`fa3_replay_cache.py`）与 Uniform 重计算块末端 `MLP.linear_fc2` 二次前向 GEMM 零误差跳过（`te_terminal_fc2_replay.py`）。

---

## 目录结构

```text
fp8-training/
├── environment/
│   ├── setup_env.sh             # 环境自动构建脚本（锁定 Megatron-LM / Bridge / Apex / TE / FA3）
│   └── requirements.txt         # Python 依赖包版本清单
├── encode_sft_data.py           # 步骤 1：多轮工具/多模态 JSONL(.gz) -> 离线 .pt 窗口与 parquet 索引
├── build_packs.py               # 步骤 2：构建 262K L^2 均衡样本隔离分包计划
├── convert_base.sh              # 步骤 3：HuggingFace 底座模型导入为 Megatron DCP 格式
├── run_fp8_sft.sh               # 步骤 4：分布式 FP8 SFT 训练启动脚本
├── train.py                     # 原生 Megatron-LM SFT 训练主程序
├── packed_data.py               # 262K THD 隔离开包加载器与在线 DP L^2 均衡预取
├── fsdp_hybrid_muon.py          # 分布式优化器扩展模块
├── fa3_replay_cache.py          # FA3 重计算锁页内存异步预取重放缓存
├── te_terminal_fc2_replay.py    # Uniform 重计算末端 MLP fc2 前向 GEMM 跳过
├── compat.py                    # FA3 参数适配、TP=1 GDN 卷积对齐及通信/显存守卫
└── export_to_hf.py              # 步骤 5：fsdp_dtensor 断点零误差导出为标准 BF16 HuggingFace 模型
```

---

## 五步运行指南

### 1. 构建训练环境

```bash
export MEGATRON_RUNTIME=/path/to/megatron_runtime
bash environment/setup_env.sh
source "$MEGATRON_RUNTIME/activate.sh"
```

---

### 2. 数据预编码与 262K 分包

训练采用“预编码 `.pt` 窗口 + 离线 262K 打包”两步准备流程。

#### 步骤 2a：轨迹分词与离线视觉特征提取（`encode_sft_data.py`）

`encode_sft_data.py` 读取 `.jsonl` 或 `.jsonl.gz`（支持标准多轮 `messages` + 可选 `tools`、图片路径、`loss` / `message_loss_weights` 轮次权重，或预分词的 `{input_ids, loss_ranges}` 格式），生成精确的逐 token `loss_mask`，并在含图片时自动调用冻结的底座视觉塔提取去重后的 BF16 视觉特征：

```bash
python encode_sft_data.py \
  --input /path/to/ZGCM-1.5-Data/deepswe/train.jsonl.gz \
          /path/to/ZGCM-1.5-Data/nl2repo/train.jsonl.gz \
  --hf-model /path/to/Qwen3.8-27B \
  --out-dir /path/to/sft_dataset \
  --max-length 262144
```

> **关于公开数据集 [`zgcagi/ZGCM-1.5-Data`](https://huggingface.co/datasets/zgcagi/ZGCM-1.5-Data) 的接入说明**：大部分子集提供的 `train.jsonl.gz` 可直接传入 `encode_sft_data.py`。对于采用专用事件流或分段资产结构的子集（如 `terminal-bench`、`workspace-bench`），可按数据集 README 说明提取其预渲染训练窗口与监督区间后以 `{input_ids, loss_ranges}` JSONL 喂入 `encode_sft_data.py`，或直接按如下中间契约落盘：
> - `runtime/records/<name>.pt`：`{"input_ids": int32[L], "loss_mask": uint8[L], "position_ids": int32[4, L] (多模态 mRoPE 可选), "vision_refs": [{"key": sha256, "start": s, "end": e}]}`
> - `all_train/train.parquet`：包含 `id, file, tokens, supervised_tokens, benchmark, multimodal` 列

#### 步骤 2b：离线构建 262K L² 均衡包（`build_packs.py`）

```bash
python build_packs.py \
  --data-dir /path/to/sft_dataset \
  --out-dir /path/to/sft_packs \
  --capacity 262144 \
  --gbs 8 \
  --epochs 3
```

---

### 3. 导入 HuggingFace 底座模型为 Megatron DCP

将 HuggingFace 格式的 `Qwen3.8-27B` 转换为 Megatron 分布式底座：

```bash
export HF_MODEL_DIR=/path/to/Qwen3.8-27B
export BASE_DCP_DIR=/path/to/base_dcp
bash convert_base.sh
```

---

### 4. 启动分布式 FP8 训练

通过标准 `torchrun` 分布式环境变量（`NNODES`、`NPROC_PER_NODE`、`NODE_RANK`、`MASTER_ADDR`、`MASTER_PORT`）启动 `run_fp8_sft.sh`：

```bash
export MEGATRON_RUNTIME=/path/to/megatron_runtime
export HF_MODEL_DIR=/path/to/Qwen3.8-27B
export BASE_DCP_ITER_DIR=/path/to/base_dcp/iter_0000000
export SFT_DATA_ROOT=/path/to/sft_dataset/runtime
export SFT_PACK_DIR=/path/to/sft_packs
export SFT_OUT_DIR=/path/to/outputs/zgcm_fp8_run

bash run_fp8_sft.sh
```

#### 常用可选环境变量开关

| 变量名 | 默认值 | 说明 |
|---|---|---|
| `SFT_PRECISION` | `fp8` | `fp8`（Blockwise E4M3 + 首尾各 2 层 BF16）或 `bf16` |
| `SFT_OPTIMIZER` | `hybrid_muon` | 优化器后端（`hybrid_muon` 或 `adam`） |
| `SFT_LR` / `SFT_MIN_LR` | `1e-5` / `1e-6` | Cosine 退火的峰值与最小学习率 |
| `SFT_GBS` | `8` | 全局批大小（以 262K Pack 为单位） |
| `SFT_SAVE_INTERVAL` | `150` | `fsdp_dtensor` 断点保存步数间隔 |
| `SFT_LOAD_DIR` | *(未设置)* | 断点续训时指向 `<run>/checkpoints` 目录 |
| `SFT_FA3_REPLAY_CACHE` | `1` | 开启（`1`）或关闭（`0`）FA3 锁页内存重计算重放缓存 |
| `SFT_TERMINAL_FC2_REPLAY` | `1` | 开启（`1`）或关闭（`0`）末端 `MLP.linear_fc2` 重计算跳过 |

---

### 5. 导出标准 BF16 HuggingFace 模型

将训练保存的任意 `fsdp_dtensor` 断点（FP32 主权重）转换回标准 BF16 HuggingFace Safetensors 目录（自动合回 `--base-hf` 中的冻结视觉塔并执行磁盘回读逐比特校验），可直接用于 vLLM / SGLang 推理部署：

```bash
source "$MEGATRON_RUNTIME/activate.sh"

python export_to_hf.py \
  --base-hf /path/to/Qwen3.8-27B \
  --ckpt /path/to/outputs/zgcm_fp8_run/train/checkpoints/iter_0001000 \
  --out /path/to/exported_hf_model \
  --export
```
