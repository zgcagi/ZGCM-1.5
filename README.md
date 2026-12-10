<div align="center">
<img src="assets/zgcm-1.5-logo-spaced.png" width="480" alt="ZGCM-1.5">

**A Fully Open Study of the Gains and Limits of Benchmaxxing in Post-Training**

ZGCM Team · Zhongguancun Academy · Zhongguancun Institute of Artificial Intelligence

<p align="center">
  <a href="#wechat-community"><img src="assets/icons/wechat.svg" width="18" height="18" alt=""> <b>WeChat Community</b></a>
  &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2612.09708">📄 Tech Report</a>
  &nbsp;·&nbsp;
  <a href="https://zgcagi.github.io/ZGCM-1.5/">🌐 Project Page</a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/zgcagi/ZGCM-1.5-27B"><img src="assets/icons/huggingface.svg" width="18" height="18" alt=""> Model</a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/zgcagi/ZGCM-1.5-Data"><img src="assets/icons/huggingface.svg" width="18" height="18" alt=""> Data</a>
</p>

<p align="center">
  <a href="#evaluation-results">📊 Results</a>
  &nbsp;·&nbsp;
  <a href="https://zgcagi.github.io/ZGCM-1.5/#video">🎬 Intro Video</a>
  &nbsp;·&nbsp;
  <a href="https://zgcagi.github.io/ZGCM-1.5/poster/">🖼️ Poster</a>
  &nbsp;·&nbsp;
  <a href="#getting-started"><img src="assets/icons/github.svg" width="18" height="18" alt=""> Training Code</a>
  &nbsp;·&nbsp;
  <a href="https://github.com/zgcagi/ZGCM-Infer#deploy-on-one-h100"><img src="assets/icons/github.svg" width="18" height="18" alt=""> W4A8 Inference</a>
</p>

</div>

## Introduction

**ZGCM-1.5-27B** is a fully open **27B-parameter multimodal agentic language model** post-trained from Qwen3.8-27B, supporting **262,144 tokens (256K)** of context, native step-by-step reasoning (`<think>`), multi-step tool calling, and image–text understanding. Built to investigate *when benchmark-guided post-training makes agents more useful in practice*, ZGCM-1.5 uses **Environment–Task RSI** (recursive self-improvement) to iteratively diagnose capability gaps from model failures on public benchmarks, synthesize substantive new executable tasks and environments screened for contamination, and collect verified execution trajectories for supervised fine-tuning (SFT).

Spanning software engineering, terminal operation, financial research, office/workspace workflows, procedural tool use, and biological data analysis, ZGCM-1.5-27B consistently outperforms its base model across all 16 targeted settings and transfers effectively to held-out evaluations such as ALE, OfficeQA-Pro V2, HLE, and SWE-bench Pro. Alongside model weights and benchmark-grouped trajectories, we release our zero-patch 262K FP8 Megatron-LM SFT framework—delivering **3.23× faster training**—together with MXFP4 quantization-aware post-training recipes enabling **3.16× faster MXFP4 inference**.

![ZGCM-1.5 overview: benchmark performance and key technical components](assets/zgcm-1.5-overview.png)

## WeChat Community

Scan the QR code to join the ZGCM-1.5 community group. Click the image to open it at full size. If the code has expired, open an Issue and ask the maintainers for the latest one.

<p align="center">
  <a href="assets/zgcm-1.5-wechat-group-5.jpg">
    <img src="assets/zgcm-1.5-wechat-group-5.jpg" width="320" alt="ZGCM-1.5 WeChat Group 5 QR code">
  </a>
</p>

## Highlights

- **Strong agentic performance & transfer at 27B scale.** ZGCM-1.5-27B improves over Qwen3.8-27B across all 16 in-distribution settings. Among open-weight models below 400B total parameters, it achieves the highest scores on **GDPval-AA v2 (1602 Elo)**, **NL2Repo (50.01%)**, **SWE Atlas QnA (58.06%)**, **FrontierFinance (59.02%)**, **SkillsBench (51.82%)**, **Workspace-Bench / Lite**, and **BioMysteryBench (62.20%)**, while ranking second on **Terminal-Bench 2.1 (83.15%)** and **AutomationBench (50.08%)**. On held-out out-of-distribution (OOD) benchmarks, it gains **+10.00 pts** on OfficeQA-Pro V2, **+5.50 pts** on SWE-bench Pro, **+4.70 pts** on HLE w/ Tools, and lifts ALE pass rate from 17.14% to **21.50%**.
- **Environment–Task RSI & rollout-time skill distillation.** Failures on public benchmarks guide capability decomposition and new executable task construction with rigorous quality validation and decontamination. Combining direct teacher distillation, **skill-assisted teacher distillation**, and **skill-assisted self-distillation** internalizes procedural guidance into student weights—eliminating the need for prompt-time skills during inference.
- **3.23× faster 262K training & 3.16× faster MXFP4 inference.** An AI4AI agent-optimized training harness reduces 3-epoch joint SFT wall time on 64 GPUs from `40h 58m` to **`12h 41m` (3.23× speedup)** via L²-balanced 262K THD packing, FlashAttention-3 async host replay caching, and blockwise FP8. Sensitivity-screened MXFP4 quantization-aware SFT with vLLM W4A8 serving cuts single-GPU weight memory by **65.7%** (`50.22 → 17.23 GiB`), reduces P95 TTFT by **75.4%**, and reaches **3.16×** two-GPU BF16 throughput (`5,302 vs. 1,678 tokens/s`).
- **Empirical lessons on the gains and limits of benchmaxxing.** Seven findings examine teacher learnability, skill-guided rollouts, complementary-task synergy, robustness under evaluator updates (`APEX-Agents 1.0 → 1.1`, where single-domain specialization drops `-12.87` pts while ZGCM-1.5-27B gains **`+8.67 / +12.09`** pts), and execution trade-offs such as tool-call inflation and context-budget exhaustion.
- **A fully open release.** Model weights ([`zgcagi/ZGCM-1.5-27B`](https://huggingface.co/zgcagi/ZGCM-1.5-27B)), verified rollout datasets across 12 benchmark families ([`zgcagi/ZGCM-1.5-Data`](https://huggingface.co/datasets/zgcagi/ZGCM-1.5-Data)), and the 262K FP8 SFT training stack ([`fp8-training/`](fp8-training/)) are openly available.

## Evaluation Results

### In-distribution benchmarks

Scores are percentages except for GDPval-AA v2 (Elo). Among open-weight models below 400B total parameters, **bold** marks the best score on each row and <u>underline</u> marks the second-best. Public flagship scores (`*`) are external references that may differ in harness, inference budget, or task split.

| Benchmark | **ZGCM-1.5-27B** | **ZGCM-1.5-27B-MXFP4** | Qwen3.8-27B | AREX-2-27B | Nanbeige4.3-33B | Ornith-1.5-122B | Naive-N0.5-Flash (309B) | Nex-N2.5-Pro (397B) | GLM-5.2 (744B)* | Kimi K3 (2.8T)* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Software Engineering & Terminal** | | | | | | | | | | |
| DeepSWE v1.1 | 57.50 | 52.50 | 42.20 | 38.90 | <u>63.70</u> | 25.70 | **67.80** | 55.80 | 43.78 | 68.51 |
| NL2Repo (OpenHands) | **50.01** | 48.41 | 44.83 | 38.72 | 41.37 | 43.91 | <u>49.59</u> | 43.54 | 48.90 | 63.10 |
| SWE Atlas QnA | **58.06** | 56.45 | 47.37 | 34.68 | <u>50.80</u> | 50.00 | — | 31.45 | 48.12 | 65.32 |
| Terminal-Bench 2.1 | <u>83.15</u> | 80.90 | 70.79 | 73.03 | 80.90 | 81.20 | **86.70** | 82.70 | 82.70 | 88.30 |
| **Professional & Financial Research** | | | | | | | | | | |
| GDPval-AA v2 (Elo) | **1602** | 1573 | 1427 | 1267 | 1348 | 1245 | — | <u>1536</u> | 1524 | 1687 |
| AutomationBench (Pass@1) | <u>50.08</u> | 51.83 | 40.00 | 32.17 | **56.33** | 21.33 | 30.58 | 38.17 | 26.17 | 46.67 |
| APEX-Agents 1.0 (Mean) | <u>44.56</u> | 45.11 | 43.33 | 41.42 | 34.87 | **48.07** | 21.14 | 36.28 | 52.20 | 55.40 |
| APEX-Agents 1.0 (Pass@1) | <u>31.46</u> | 31.67 | 29.79 | 27.50 | 21.94 | **32.08** | 8.33 | 23.54 | 35.60 | 39.30 |
| FrontierFinance | **59.02** | 58.68 | <u>48.37</u> | 42.79 | 47.86 | 33.81 | — | 37.90 | 42.80 | 46.40 |
| **Tool Use & Procedural Skills** | | | | | | | | | | |
| Toolathlon-Verified (Pass@1) | 68.50 | 68.50 | 65.70 | 54.60 | **74.00** | <u>70.80</u> | — | 68.50 | 59.88 | 76.54 |
| SkillsBench | **51.82** | 50.72 | 38.38 | 39.54 | <u>43.79</u> | 30.47 | 30.89 | 20.33 | 45.08 | 51.90 |
| **Document & Workspace Workflows** | | | | | | | | | | |
| Workspace-Bench (Success) | **12.63** | 11.34 | <u>9.54</u> | 8.25 | 8.76 | 7.47 | 4.12 | 3.35 | — | — |
| Workspace-Bench (Micro Rubric) | **57.24** | 56.97 | <u>57.22</u> | 52.01 | 46.64 | 51.06 | 40.11 | 24.74 | — | — |
| Workspace-Bench-Lite (Success) | **22.00** | 19.00 | <u>18.00</u> | 15.00 | 16.00 | 13.00 | 7.00 | 6.00 | — | — |
| Workspace-Bench-Lite (Micro Rubric) | **67.30** | 63.08 | <u>63.51</u> | 58.81 | 51.57 | 55.62 | 48.43 | 29.62 | 69.30 | 72.38 |
| **Biological Data Analysis** | | | | | | | | | | |
| BioMysteryBench | **62.20** | 59.55 | 55.56 | 52.22 | 44.44 | 57.78 | <u>58.89</u> | 57.78 | 64.40 | 72.59 |

### Out-of-distribution generalization & evaluator shift

Held-out benchmarks are strictly excluded from task synthesis and training. Qwen3.8-27B, AREX-2-27B, and ZGCM-1.5-27B are evaluated under identical agent harnesses and task subsets (HLE and SWE-bench Pro use fixed subsets of 216 and 110 tasks, respectively).

| Model | TerminalWorld | ALE (Score) | ALE (Pass Rate) | OfficeQA-Pro V2 | BankerTool (Pass@1) | HLE w/ Tools | SWE-bench Pro |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | <u>51.03</u> | <u>44.43</u> | <u>17.14</u> | 33.33 | **20.00** | 40.70 | 53.60 |
| AREX-2-27B | **56.19** | 41.89 | 15.24 | <u>35.56</u> | <u>16.00</u> | <u>42.10</u> | <u>58.20</u> |
| **ZGCM-1.5-27B** | 46.04 | **45.94** | **21.50** | **43.33** | <u>16.00</u> | **45.40** | **59.10** |
| **ZGCM-1.5-27B-MXFP4** | 52.69 | 41.29 | 15.24 | 47.78 | 22.00 | 46.30 | 55.50 |
| *GLM-5.2-744B† (Public Ref.)* | *—* | *—* | *20.39* | *40.00* | *12.40* | *54.70* | *62.10* |

To test robustness when a benchmark updates its evaluator and rubrics (`APEX-Agents 1.0 → 1.1`), we compare single-benchmark specialization (`Domain Expert`) against multi-domain consolidation (`DomainMix` and full `ZGCM-1.5-27B`):

| Model | APEX-Agents 1.0 (Mean / Pass@1) | Δ vs. Base (1.0) | APEX-Agents 1.1 (Mean / Pass@1) | Δ vs. Base (1.1) |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.8-27B (Base) | 43.33 / 29.79 | — | 61.70 / 47.08 | — |
| ZGCM-1.5 Domain Expert | **49.06** / **33.89** | +5.73 / +4.10 | 48.83 / 37.50 | -12.87 / -9.58 |
| ZGCM-1.5 DomainMix | 44.37 / <u>32.08</u> | +1.04 / +2.29 | <u>70.26</u> / <u>57.08</u> | +8.56 / +10.00 |
| **ZGCM-1.5-27B** | <u>44.56</u> / 31.46 | +1.23 / +1.67 | **70.37** / **59.17** | **+8.67 / +12.09** |
| **ZGCM-1.5-27B-MXFP4** | 45.11 / 31.67 | +1.78 / +1.88 | 70.06 / 59.17 | +8.36 / +12.09 |

### Seven key findings

1. **Teacher–Student Compatibility:** Teacher selection should account for how well the student learns from demonstrations, not only whether the teacher solves the task; short 1-epoch checks on constructed training tasks prevent off-policy degradation.
2. **Internalizing Rollout-Time Skills:** Equipping teachers with optimized procedural skills (`SkillOpt-Lite`) during rollout collection brings distilled students close to teacher performance without requiring skills at evaluation time, though often with more tool calls.
3. **Multi-Skill Self-Distillation:** Prompting the base model with multiple task-family or versioned skills broadens the pool of verified self-generated trajectories and improves skill-free student performance after context distillation.
4. **Capability-Aligned Generalization:** Long-horizon planning, document processing, tool use, and error recovery transfer strongly to office, reasoning, and SWE tasks, whereas low-level command exploration (`TerminalWorld`) and strict format-bound workflows (`BankerToolBench`) transfer unevenly.
5. **Synergy and Specialization Trade-offs:** Multi-domain training benefits from complementary practice in shared execution skills—such as locating information, editing files, and recovering from errors—allowing joint models to outperform single-domain experts on several benchmarks, while benchmark-specific training remains valuable for specialized tools, deliverables, or scoring rules.
6. **Over-Reasoning and User-Experience Cost:** Optimizing for modern benchmarks can induce excessively long reasoning traces and redundant tool calls that degrade user experience—sometimes exhausting the context window before delivering a usable result on held-out tasks, mitigated in part by general-purpose training data.
7. **Robustness to Evaluator Shift:** Single-benchmark experts trained exclusively on `APEX-Agents 1.0`-style synthetic tasks and rubrics can drop sharply under evaluator updates (`-12.87` pts on `APEX-Agents 1.1`), whereas diverse multi-domain mixtures cultivate reusable capabilities that retain gains (`+8.67` pts).

## Post-Training Pipeline & Dataset

### Environment–Task RSI & trajectory generation

![Overview of the ZGCM-1.5-27B post-training pipeline](assets/zgcm-1.5-pipeline.png)

For each targeted benchmark, ZGCM-1.5 iteratively converts evaluation failures into new executable task packages and environments, validates solvability and rubric discrimination, screens out contaminated instances, and collects verified trajectories via three routes:

1. **Direct Teacher Distillation:** Trajectories sampled from `DeepSeek-V4.1-Flash` or `Qwen3.8-Max`, validated with 1-epoch student learnability checks.
2. **Skill-Assisted Teacher Distillation:** `Qwen3.8-Flash` guided by procedural skills optimized with `SkillOpt-Lite`, with explicit skill instructions stripped from student prompts prior to SFT.
3. **Skill-Assisted Self-Distillation:** `Qwen3.8-27B` paired with task-family skills or pooled skill versions to elicit verified self-demonstrations without external teachers.

![Overview of the capability-driven task construction and decontamination pipeline](assets/zgcm-1.5-task-construction.png)

### Data mixture & open dataset (`ZGCM-1.5-Data`)

Combining accumulated benchmark-derived trajectories (upsampled for smaller domains) with general-purpose reasoning, math, coding, search, and chat rollouts from Qwen3.8-27B yields **23,996 training windows**, **481.98M supervised tokens**, and **1.08B total tokens**. General data accounts for 64.0% of windows and 27.2% of supervised tokens, balancing long-horizon agentic executions with concise stopping behavior.

![Training data composition by examples, supervised tokens, and total tokens](assets/zgcm-1.5-data-mix.png)

[`zgcagi/ZGCM-1.5-Data`](https://huggingface.co/datasets/zgcagi/ZGCM-1.5-Data) releases the exported agent rollout trajectories grouped across the 12 targeted benchmark families (including referenced multimodal assets for `GDPval` and `Workspace-Bench`):

| Benchmark Subset | Exported Records | Notes |
| --- | ---: | --- |
| `automationbench` | 1,500 | `train.jsonl.gz` verified workflow trajectories |
| `nl2repo` | 1,160 | Repository-level coding trajectories |
| `workspace-bench` | 739 train / 10 val | 1,194 context segments + multimodal asset manifest |
| `apex-agents` | 501 | Long-horizon professional agent trajectories |
| `swe-atlas-qna` | 482 | Codebase question-answering trajectories |
| `frontierfinance` | 407 | Financial research trajectories (R<sub>all</sub> &gt; 40%) |
| `gdpval` | 314 | Strict subset + bundled image assets |
| `skillsbench` | 248 | Synthetic-task trajectories |
| `terminal-bench` | 208 | `reward=1` compressed event streams & training windows |
| `toolathlon` | 80 | Multi-tool execution trajectories |
| `biomysterybench` | 77 | Biological data analysis trajectories |
| `deepswe` | 63 | Long-horizon software engineering trajectories |

## Model Specification, Training & Serving Efficiency

### Model overview

| Attribute | ZGCM-1.5-27B |
| --- | --- |
| Base checkpoint | `Qwen3.8-27B` |
| Architecture | `Qwen3_5ForConditionalGeneration` (64-layer hybrid Gated DeltaNet + full GQA + frozen vision encoder) |
| Parameters | 27B |
| Maximum context | 262,144 tokens (256K) |
| Modalities | Text & Image input, Text output |
| Native capabilities | Step-by-step reasoning (`<think>`), multi-step tool calling, coding & agentic workflows |
| Checkpoint precision | `bfloat16` (with MXFP4 / W4A8 quantization recipe) |

### AI4AI 262K FP8 SFT optimization (`3.23×` speedup)

Using an autonomous profiling and benchmarking harness over fixed global batches and 64 GPUs, eleven cumulative system optimizations (`B1`–`B11`) cut 3-epoch joint SFT wall time at 262,144 sequence length from `40h 58m` (`B0`) to **`12h 41m` (`3.23×` speedup)**:

- **Offline & online token balancing (`B1`–`B3`, `B7`):** Precomputed vision embeddings, 16-token aligned L²-balanced document-isolated THD packing, and dynamic DP compute-cost balancing across Ring Context Parallelism (`CP=8`) and Megatron-FSDP v1.
- **Kernel & selective recomputation (`B4`–`B6`, `B10`–`B11`):** FlashAttention-3 for full-attention layers, TF32 matmuls for the fused Liger linear cross-entropy backward pass, pinned-host async replay caching for short-context FA3 outputs, overlapped activation offload, and terminal MLP `linear_fc2` recomputation skip.
- **Mixed precision & host prefetching (`B8`–`B9`):** Blockwise FP8 (`e4m3`) linear projections (keeping boundary layers in BF16 and master weights/reductions in FP32) paired with asynchronous host document prefetching.

![Three-epoch joint SFT speedup waterfall across 11 stages on 64 GPUs](assets/zgcm-1.5-sft-speedup.png)

### MXFP4 quantization-aware post-training & W4A8 serving (`3.16×` throughput)

A diagnostic sensitivity screen on WikiText-2 and ARC-Easy identified two quantization-sensitive groups—the large projections in the final two decoder layers and the Gated DeltaNet output projections (60 unique matrices). Protecting those 60 matrices plus the LM head in `W8A16` while quantizing the remaining 340 decoder matrices to `MXFP4` (`E2M1` with per-32-element `E8M0` scales) via straight-through estimator (STE) QDQ fine-tuning enables direct **W4A8 serving** in vLLM:

- **Single 80 GB GPU:** Reduces weight footprint by **65.7%** (`50.22 → 17.23 GiB`), achieves **2.16×–2.24×** BF16 throughput on 4K–8K prompts, and cuts P95 time-to-first-token by **75.4%** (`92.3 → 22.7 s` at 96 concurrent requests); pairing with an FP8 KV cache nearly doubles token capacity (`0.80M → 1.58M` tokens).
- **Two GPUs (~32 GiB/GPU budget):** Fits two independent W4A8 replicas versus one sharded BF16 replica, reaching **5,302 tokens/s** vs. 1,678 tokens/s (**3.16×** throughput) at 96 concurrent requests.

![ZGCM-1.5-27B W4A8 vs BF16 inference latency and throughput in vLLM](assets/zgcm-1.5-mxfp4-serving.png)

## Quickstart

### Per-token W4A8 on one H100

To serve the [packed MXFP4 checkpoint](https://huggingface.co/zgcagi/ZGCM-1.5-27B-MXFP4) on one H100 80 GB with vLLM, follow the ZGCM-Infer deployment guide. [English quickstart](https://github.com/zgcagi/ZGCM-Infer#deploy-on-one-h100) · [中文部署教程](https://github.com/zgcagi/ZGCM-Infer/blob/main/docs/deploy-per-token.md)

### Serving with vLLM

```bash
vllm serve zgcagi/ZGCM-1.5-27B \
  --tensor-parallel-size 2 \
  --dtype bfloat16 \
  --max-model-len 262144 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder
```

### Inference with Transformers

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "zgcagi/ZGCM-1.5-27B"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    dtype="bfloat16",
    device_map="auto",
)

messages = [
    {
        "role": "user",
        "content": [{"type": "text", "text": "Write a concise Python implementation of topological sort."}],
    }
]

text = processor.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)
inputs = processor(text=[text], return_tensors="pt").to(model.device)
generated_ids = model.generate(
    **inputs,
    max_new_tokens=4096,
    do_sample=True,
    temperature=1.0,
    top_p=0.95,
    top_k=20,
)
output_ids = generated_ids[0][inputs["input_ids"].shape[1]:]
print(processor.decode(output_ids, skip_special_tokens=True))
```

## Resources

| Resource | Location |
| --- | --- |
| Technical report | [arXiv:2612.09708](https://arxiv.org/abs/2612.09708) |
| Model weights | [`zgcagi/ZGCM-1.5-27B`](https://huggingface.co/zgcagi/ZGCM-1.5-27B) |
| MXFP4 weights (W4A8) | [`zgcagi/ZGCM-1.5-27B-MXFP4`](https://huggingface.co/zgcagi/ZGCM-1.5-27B-MXFP4) |
| Per-token W4A8 inference code and deployment guide | [`zgcagi/ZGCM-Infer`](https://github.com/zgcagi/ZGCM-Infer) |
| Post-training dataset | [`zgcagi/ZGCM-1.5-Data`](https://huggingface.co/datasets/zgcagi/ZGCM-1.5-Data) |
| Project page & intro video | [zgcagi.github.io/ZGCM-1.5](https://zgcagi.github.io/ZGCM-1.5/) · [Intro Video](https://zgcagi.github.io/ZGCM-1.5/#video) |
| Conference poster | [Interactive Poster](https://zgcagi.github.io/ZGCM-1.5/poster/) · [Print PDF](https://zgcagi.github.io/ZGCM-1.5/poster/ZGCM-1.5_NeurIPS2026_poster.pdf) |

## Getting Started

Each top-level directory in this repository is self-contained with its own setup scripts and documentation:

| Directory | Area | Documentation |
| --- | --- | --- |
| [`fp8-training/`](fp8-training/) | Zero-patch Megatron-LM 262K FP8 SFT framework (`CP=8`, Megatron-FSDP v1, L² THD packing, FA3 replay cache) | [`fp8-training/README.md`](fp8-training/README.md) · [中文说明](fp8-training/README_zh.md) |
| [`promo/`](promo/) | Source and build pipelines for the project website, narrated intro video, and poster | [`promo/README.md`](promo/README.md) |

To reproduce 262K FP8 SFT with [`fp8-training/`](fp8-training/):
1. Build the pinned environment via `fp8-training/environment/setup_env.sh`.
2. Encode trajectories and multimodal windows (`encode_sft_data.py`), then build L²-balanced 262K pack schedules (`build_packs.py`).
3. Import the base checkpoint into Megatron distributed checkpoint format (`convert_base.sh`) and launch training (`run_fp8_sft.sh`).
4. Export trained checkpoints back to Hugging Face format with `export_to_hf.py`.

## License

- **Code & Model Weights:** This repository and [`zgcagi/ZGCM-1.5-27B`](https://huggingface.co/zgcagi/ZGCM-1.5-27B) are released under the [Apache License 2.0](LICENSE).
- **Dataset:** [`zgcagi/ZGCM-1.5-Data`](https://huggingface.co/datasets/zgcagi/ZGCM-1.5-Data) is released under the MIT License (third-party content appearing in recorded interactions retains its original notices and terms).

## Citation

If you find ZGCM-1.5 useful in your research, please cite our technical report:

```bibtex
@misc{zgcm2026zgcm15,
  title={ZGCM-1.5-27B: A Fully Open Study of the Gains and Limits of Benchmaxxing in Post-Training},
  author={Haoxiang Guan and Jiyan He and Yifei Shen and Xiaoqing Zhang and Shuai Chen and Zhangquan Chen and Wenjun Feng and Jinghao Guo and Guang Liang and Xinping Lei and Hao Liu and Shuai Liu and Yuxuan Ren and Jinbo Sun and Chuyang Wei and Yantai Xie and Yanzhi Zhang and Kexin Zhou and Minghang Zhu and Kai Chen and Yitong Duan and Weiyang Jin and Tie-Yan Liu and Duyu Tang and Yu Shi and Zihan Zhang and Shuxin Zheng},
  year={2026},
  eprint={2612.09708},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2612.09708}
}
```
