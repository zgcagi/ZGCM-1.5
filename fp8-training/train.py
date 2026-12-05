"""Native Megatron-LM 262K SFT entry: Blockwise FP8 + Megatron-FSDP v1.

Supports 262K THD document-isolated packing, FA3 pinned-host replay cache, terminal FC2 replay skip,
TP=1 GDN conv1d alignment fusion, and masked Liger Fused Linear Cross-Entropy.
"""
from __future__ import annotations

import gc
import json
import logging
import math
import os
from pathlib import Path
import time
import types

import compat

compat.install_triton_memory_guard()
compat.install_fa3_te_compat()

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig
from megatron.bridge import AutoBridge
from megatron.core import dist_checkpointing, parallel_state, tensor_parallel
from megatron.core.enums import ModelType
from megatron.core.ops.loss.cross_entropy import vocab_parallel_cross_entropy
from megatron.core.ops.loss.fused_cross_entropy import fused_vocab_parallel_cross_entropy
from megatron.core.transformer.enums import AttnBackend
from megatron.training import pretrain
from megatron.training.argument_utils import pretrain_cfg_container_from_args
from megatron.training.arguments import parse_and_validate_args
from megatron.training.callbacks import Callback
from megatron.training.global_vars import get_run_config, set_run_config
from transformer_engine.pytorch.attention.dot_product_attention import backends as te_backends
import flash_attn_interface as fa3

assert te_backends._flash_attn_fwd_v3 is fa3._flash_attn_forward
assert te_backends._flash_attn_bwd_v3 is fa3._flash_attn_backward

import fa3_replay_cache
import fsdp_hybrid_muon
from packed_data import get_active_prefetcher, get_vpp_chunk_iterator
import te_terminal_fc2_replay

_USE_FA3_REPLAY = os.environ.get("SFT_FA3_REPLAY_CACHE", "1") == "1"
_FA3_REPLAY_GPU_LAYERS = int(os.environ.get("SFT_FA3_REPLAY_GPU_LAYERS", "0"))
_FA3_REPLAY_PREFETCH_AHEAD = int(os.environ.get("SFT_FA3_REPLAY_PREFETCH_AHEAD", "1"))
_USE_TERMINAL_FC2_REPLAY = os.environ.get("SFT_TERMINAL_FC2_REPLAY", "1") == "1"
_SFT_OPTIMIZER = os.environ.get("SFT_OPTIMIZER", "hybrid_muon").lower()

if _USE_FA3_REPLAY:
    fa3_replay_cache.install(
        max_gpu_layers=_FA3_REPLAY_GPU_LAYERS,
        prefetch_ahead=_FA3_REPLAY_PREFETCH_AHEAD,
    )
if _USE_TERMINAL_FC2_REPLAY:
    te_terminal_fc2_replay.install()
if os.environ.get("SFT_GDN_FUSION", "1") == "1":
    compat.install_gdn_conv_compat()

logging.basicConfig(level=logging.INFO)
LOG = logging.getLogger(__name__)
COUNTERS = {"tokens": 0, "samples": 0, "wait": 0.0, "head_s": 0.0}
_LIGER_FLCE = None


def _get_liger_flce():
    global _LIGER_FLCE
    if _LIGER_FLCE is None:
        from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss

        _LIGER_FLCE = LigerFusedLinearCrossEntropyLoss(reduction="sum", accum_dtype=torch.float32)
    return _LIGER_FLCE


def chunked_head(*, hidden_states, output_layer, output_weight, labels, config, context, **kw):
    group, loss_mask = context
    t0 = time.perf_counter()
    tp_size = config.tensor_model_parallel_size

    if tp_size > 1:
        if config.sequence_parallel:
            hidden_states = tensor_parallel.gather_from_sequence_parallel_region(hidden_states, group=group)
        else:
            hidden_states = tensor_parallel.copy_to_tensor_model_parallel_region(hidden_states, group=group)

    if output_weight is None and os.environ.get("SFT_FSDP_HEAD_PREHOOK", "1") == "1":
        _ = output_layer(hidden_states[:0])

    weight = output_layer.weight if output_weight is None else output_weight
    assert weight.dtype == torch.bfloat16, f"Expected BF16 output_layer.weight, got {weight.dtype}"
    assert weight.ndim == 2 and weight.shape[1] == hidden_states.shape[-1]

    targets = labels.transpose(0, 1).contiguous()
    seq_len, batch_sz = targets.shape
    assert batch_sz == 1, f"Expected batch_sz=1 for packed THD, got {batch_sz}"

    if loss_mask is not None:
        mask_1d = loss_mask.transpose(0, 1).contiguous().view(-1)
        valid_idx = torch.nonzero(mask_1d, as_tuple=False).squeeze(-1)
    else:
        valid_idx = torch.arange(seq_len, device=hidden_states.device)
    n_valid = int(valid_idx.numel())

    if n_valid == 0:
        zero_anchor = F.linear(hidden_states[:1], weight).float().sum() * 0.0
        losses_full = hidden_states.new_zeros((seq_len, batch_sz), dtype=torch.float32) + zero_anchor
        COUNTERS["head_s"] += time.perf_counter() - t0
        return losses_full.transpose(0, 1).contiguous()

    h_valid = hidden_states.index_select(0, valid_idx)
    y_valid = targets.index_select(0, valid_idx)
    head_mode = os.environ.get("SFT_HEAD_MODE", "liger" if tp_size == 1 else "chunked")

    if tp_size == 1 and head_mode == "liger":
        flce = _get_liger_flce()
        loss_sum = flce(weight, h_valid.squeeze(1), y_valid.squeeze(1)).float()
        losses_full = hidden_states.new_zeros((seq_len, batch_sz), dtype=torch.float32)
        losses_full = losses_full.index_copy(0, valid_idx[:1], loss_sum.view(1, 1))
        COUNTERS["head_s"] += time.perf_counter() - t0
        return losses_full.transpose(0, 1).contiguous()

    chunk_size = int(os.environ.get("SFT_HEAD_CHUNK_SIZE", "1024"))
    grad_on = torch.is_grad_enabled()
    chunks = []

    if tp_size == 1:
        def compute_local(h, w, y):
            logits = F.linear(h.squeeze(1), w).float()
            return F.cross_entropy(logits, y.squeeze(1), reduction="none").unsqueeze(1)

        for start in range(0, n_valid, chunk_size):
            h = h_valid[start : start + chunk_size]
            y = y_valid[start : start + chunk_size]
            chunks.append(checkpoint(compute_local, h, weight, y, use_reentrant=False) if grad_on else compute_local(h, weight, y))
    else:
        def compute_fused(h, w, y):
            return fused_vocab_parallel_cross_entropy(F.linear(h, w), y, tp_group=group)

        def compute_eager(h, w, y):
            return vocab_parallel_cross_entropy(F.linear(h, w).float(), y, tp_group=group)

        full_end = (n_valid // chunk_size) * chunk_size
        for start in range(0, full_end, chunk_size):
            h = h_valid[start : start + chunk_size]
            y = y_valid[start : start + chunk_size]
            chunks.append(checkpoint(compute_fused, h, weight, y, use_reentrant=False) if grad_on else compute_fused(h, weight, y))
        if full_end < n_valid:
            h = h_valid[full_end:n_valid]
            y = y_valid[full_end:n_valid]
            chunks.append(checkpoint(compute_eager, h, weight, y, use_reentrant=False) if grad_on else compute_eager(h, weight, y))

    valid_losses = torch.cat(chunks, dim=0)
    if loss_mask is not None:
        losses_full = valid_losses.new_zeros((seq_len, batch_sz))
        losses_full = losses_full.index_copy(0, valid_idx, valid_losses)
    else:
        losses_full = valid_losses
    COUNTERS["head_s"] += time.perf_counter() - t0
    return losses_full.transpose(0, 1).contiguous()


def offline_forward(self, *, ids, labels, positions, feature_indices, features, packed, loss_mask=None):
    lm = self.language_model
    emb = None
    if lm.pre_process:
        emb = lm.embedding(input_ids=ids, position_ids=None)
        if features is not None and len(features):
            emb = emb.index_copy(0, feature_indices, features[:, None].to(emb.dtype))
        if lm.config.sequence_parallel:
            emb = tensor_parallel.scatter_to_sequence_parallel_region(emb, group=lm.pg_collection.tp)
    return lm(
        input_ids=ids,
        position_ids=positions,
        attention_mask=None,
        decoder_input=emb,
        labels=labels,
        packed_seq_params=packed,
        compute_mtp_loss=False,
        output_processor=chunked_head,
        output_processor_context=(lm.pg_collection.tp, loss_mask),
    )


def prepare_models(models):
    resume = get_run_config().checkpoint.load
    if not resume:
        dcp_dir = os.environ["BASE_DCP_ITER_DIR"]
        fp8_enabled = bool(getattr(models[0].config, "fp8", None))
        if len(models) == 1:
            req = {"model": models[0].sharded_state_dict()}
            sd, missing, unexpected = dist_checkpointing.load(req, dcp_dir, strict="return_all")
            extra_missing = [k for k in missing if k.endswith("._extra_state")] if fp8_enabled else []
            real_missing = [k for k in missing if not (fp8_enabled and k.endswith("._extra_state"))]
            assert not real_missing and not unexpected, (real_missing, unexpected)
            incomp = models[0].load_state_dict(sd["model"], strict=(not extra_missing))
            if extra_missing:
                bad_m = [k for k in incomp.missing_keys if not k.endswith("._extra_state")]
                assert not bad_m and not incomp.unexpected_keys, (bad_m, incomp.unexpected_keys)
        else:
            req = {f"model{i}": m.sharded_state_dict() for i, m in enumerate(models)}
            sd, missing, unexpected = dist_checkpointing.load(req, dcp_dir, strict="return_all")
            extra_missing = [k for k in missing if k.endswith("._extra_state")] if fp8_enabled else []
            real_missing = [k for k in missing if not (fp8_enabled and k.endswith("._extra_state"))]
            assert not real_missing and not unexpected, (real_missing, unexpected)
            for i, m in enumerate(models):
                incomp = m.load_state_dict(sd[f"model{i}"], strict=(not extra_missing))
                if extra_missing:
                    bad_m = [k for k in incomp.missing_keys if not k.endswith("._extra_state")]
                    assert not bad_m and not incomp.unexpected_keys, (bad_m, incomp.unexpected_keys)
        del sd
        gc.collect()
        torch.cuda.empty_cache()

    for model in models:
        if getattr(model.language_model, "mtp", None) is not None:
            model.language_model.mtp.requires_grad_(False)
        model.forward = types.MethodType(offline_forward, model)
    return models


def post_wrap_cleanup(models):
    if _USE_TERMINAL_FC2_REPLAY:
        recompute_gran = os.environ.get("SFT_RECOMPUTE_GRANULARITY", "full")
        recompute_method = os.environ.get("SFT_RECOMPUTE_METHOD", "uniform")
        recompute_num_layers = int(os.environ.get("SFT_RECOMPUTE_NUM_LAYERS", "4"))
        if recompute_gran == "full" and recompute_method == "uniform":
            n_fc2 = te_terminal_fc2_replay.register_terminal_fc2_layers(
                models, recompute_num_layers=recompute_num_layers
            )
            if dist.get_rank() == 0:
                LOG.info("Registered %d terminal MLP fc2 layers for replay skip", n_fc2)
    gc.collect()
    torch.cuda.empty_cache()
    return models


def datasets_provider(_, vp_stage=None):
    vp_size = parallel_state.get_virtual_pipeline_model_parallel_world_size() or 1
    stage = 0 if vp_stage is None else int(vp_stage)
    return get_vpp_chunk_iterator(COUNTERS, vp_stage=stage, vp_size=vp_size), None, None


def forward_step(iterator, model):
    batch, mask = next(iterator)
    output = model(**batch, loss_mask=mask)

    def loss_func(losses):
        numerator = (losses.float() * mask).sum()
        count = mask.sum().to(torch.int)
        assert torch.isfinite(numerator), "Nonfinite loss"
        return numerator, count, {"lm loss": torch.stack((numerator.detach(), count.to(numerator.dtype)))}

    return output, loss_func


class TelemetryCallback(Callback):
    def on_train_start(self, ctx):
        compat.warm_megatron_communicators()
        self.out = Path(os.environ["SFT_RUN_DIR"])
        self.out.mkdir(parents=True, exist_ok=True)
        self.started = time.monotonic()
        self.total_tokens = 0

    def on_train_step_start(self, ctx):
        torch.cuda.reset_peak_memory_stats()
        self.start = time.monotonic()
        COUNTERS.update(tokens=0, samples=0, wait=0.0, head_s=0.0)
        if _USE_FA3_REPLAY:
            fa3_replay_cache.reset_step_stats()
        if _USE_TERMINAL_FC2_REPLAY:
            te_terminal_fc2_replay.reset_step_stats()
        if os.environ.get("SFT_GDN_FUSION", "1") == "1":
            compat.reset_gdn_conv_stats()

    def on_train_step_end(self, ctx):
        torch.cuda.synchronize()
        local_seconds = time.monotonic() - self.start
        seconds = torch.tensor(local_seconds, device="cuda")
        dist.all_reduce(seconds, op=dist.ReduceOp.MAX)
        is_rep = (
            parallel_state.get_tensor_model_parallel_rank() == 0
            and parallel_state.get_context_parallel_rank() == 0
            and parallel_state.is_pipeline_last_stage(ignore_virtual=True)
        )
        tok = torch.tensor(
            [COUNTERS["tokens"], COUNTERS["samples"]] if is_rep else [0, 0],
            device="cuda",
            dtype=torch.long,
        )
        dist.all_reduce(tok)
        row = {
            "step": ctx.train_state.iteration + 1,
            "rank": dist.get_rank(),
            "grad_norm": float(ctx.grad_norm) if ctx.grad_norm is not None else None,
            "skipped": bool(ctx.skipped_iter),
            "seconds": float(seconds),
            "global_tokens": int(tok[0]),
            "real_samples": int(tok[1]),
            "tokens_per_second": float(tok[0] / seconds),
            "data_wait_seconds": float(COUNTERS["wait"]),
            "head_seconds": float(COUNTERS["head_s"]),
            "peak_allocated_GiB": torch.cuda.max_memory_allocated() / (2 ** 30),
            "peak_reserved_GiB": torch.cuda.max_memory_reserved() / (2 ** 30),
        }
        if _SFT_OPTIMIZER in ("hybrid_muon", "muon_adam"):
            ms = fsdp_hybrid_muon.get_step_telemetry()
            row["muon_step_seconds"] = float(ms["muon_step_seconds"])
            row["muon_active_params"] = int(ms["muon_active_params"])
            row["muon_logical_matrices"] = int(ms["muon_logical_matrices"])
        if _USE_FA3_REPLAY:
            st_fa3 = fa3_replay_cache.get_step_stats()
            row["fa3_replay_hits"] = int(st_fa3["fa3_replay_hits"])
            row["fa3_replay_prefetched_hits"] = int(st_fa3["fa3_replay_prefetched_hits"])
        if _USE_TERMINAL_FC2_REPLAY:
            row["fc2_replay_skips"] = int(te_terminal_fc2_replay.get_step_stats()["fc2_replay_skips"])
        if os.environ.get("SFT_GDN_FUSION", "1") == "1":
            row["gdn_conv_aligned_calls"] = int(compat.get_gdn_conv_stats()["aligned_calls"])

        reported_loss = torch.tensor(float((ctx.loss_dict or {}).get("lm loss", 0.0)), device="cuda")
        dist.broadcast(reported_loss, src=dist.get_world_size() - 1)
        row["lm_loss"] = float(reported_loss)
        self.total_tokens += int(tok[0])
        row["training_wall_seconds"] = time.monotonic() - self.started
        row["cumulative_tokens"] = self.total_tokens
        row["end_to_end_tokens_per_second"] = self.total_tokens / row["training_wall_seconds"]
        assert math.isfinite(row["lm_loss"]) and not row["skipped"], row

        with (self.out / f"metrics_rank{dist.get_rank()}.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        if dist.get_rank() == 0:
            LOG.info("STEP_METRICS %s", json.dumps(row))

    def on_train_end(self, ctx):
        pref = get_active_prefetcher()
        if pref is not None:
            pref.close()


def main() -> None:
    compat.install_finalize_memory_guard()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    hf_model_dir = os.environ["HF_MODEL_DIR"]
    args = parse_and_validate_args(args_defaults={"tokenizer_type": "NullTokenizer"})
    bridge = AutoBridge.from_hf_config(AutoConfig.from_pretrained(hf_model_dir, local_files_only=True))
    model = bridge.get_model_config()
    tc = model.transformer
    for key in (
        "tensor_model_parallel_size",
        "pipeline_model_parallel_size",
        "virtual_pipeline_model_parallel_size",
        "context_parallel_size",
        "sequence_parallel",
        "gradient_accumulation_fusion",
        "overlap_p2p_comm",
        "use_cpu_initialization",
    ):
        if hasattr(args, key) and hasattr(tc, key):
            setattr(tc, key, getattr(args, key))

    tc.batch_p2p_comm = not tc.overlap_p2p_comm
    tc.params_dtype = torch.bfloat16
    tc.pipeline_dtype = torch.bfloat16
    tc.bf16 = True
    tc.fp16 = False
    tc.perform_initialization = False
    tc.attention_dropout = 0.0
    tc.hidden_dropout = 0.0
    tc.attention_backend = AttnBackend.flash
    tc.flash_attention_version = 3

    prec = os.environ.get("SFT_PRECISION", "fp8").lower()
    assert prec in ("bf16", "fp8"), f"Unsupported SFT_PRECISION={prec}"
    if prec == "fp8":
        tc.fp8 = os.environ.get("SFT_FP8_FORMAT", "e4m3")
        tc.fp8_recipe = os.environ.get("SFT_FP8_RECIPE", "blockwise")
        tc.fp8_param = os.environ.get("SFT_FP8_PARAM_GATHER", "0") == "1"
        tc.disable_parameter_transpose_cache = os.environ.get("SFT_DISABLE_PARAM_TRANSPOSE_CACHE", "1") == "1"
        tc.fp8_wgrad = os.environ.get("SFT_FP8_WGRAD", "1") == "1"
        tc.fp8_dot_product_attention = False
        tc.fp8_multi_head_attention = False
        tc.first_last_layers_bf16 = os.environ.get("SFT_FIRST_LAST_LAYERS_BF16", "1") == "1"
        tc.num_layers_at_start_in_bf16 = int(os.environ.get("SFT_NUM_LAYERS_START_BF16", "2"))
        tc.num_layers_at_end_in_bf16 = int(os.environ.get("SFT_NUM_LAYERS_END_BF16", "2"))
    else:
        tc.fp8 = None
        tc.fp8_recipe = "tensorwise"
        tc.fp8_param = False

    tc.calculate_per_token_loss = True
    tc.variable_seq_lengths = True
    if os.environ.get("SFT_GDN_FUSION", "1") == "1" and hasattr(tc, "gdn_pre_gated_delta_rule_fusion"):
        tc.gdn_pre_gated_delta_rule_fusion = True

    recompute_gran = os.environ.get("SFT_RECOMPUTE_GRANULARITY", "full")
    if recompute_gran == "none":
        tc.recompute_granularity = None
        tc.recompute_method = None
        tc.recompute_num_layers = None
        tc.recompute_modules = None
    elif recompute_gran == "selective":
        tc.recompute_granularity = "selective"
        tc.recompute_method = None
        tc.recompute_num_layers = None
        tc.recompute_modules = [
            m.strip() for m in os.environ.get("SFT_RECOMPUTE_MODULES", "core_attn,gdn,mlp,layernorm").split(",") if m.strip()
        ]
    else:
        tc.recompute_granularity = "full"
        tc.recompute_method = os.environ.get("SFT_RECOMPUTE_METHOD", "uniform")
        tc.recompute_num_layers = int(os.environ.get("SFT_RECOMPUTE_NUM_LAYERS", "4"))

    if _SFT_OPTIMIZER in ("hybrid_muon", "muon_adam"):
        fsdp_hybrid_muon.install(tc)
    elif _SFT_OPTIMIZER != "adam":
        raise ValueError(f"Unsupported SFT_OPTIMIZER={_SFT_OPTIMIZER}")

    model.seq_length = args.seq_length
    tc.max_seq_length_per_sample = args.seq_length
    model.freeze_vision_model = True
    model.freeze_vision_projection = True
    model.pre_wrap_hooks = [prepare_models]
    model.post_wrap_hooks = [post_wrap_cleanup]
    model.finalize()
    cfg = pretrain_cfg_container_from_args(args, model)
    cfg.ddp.average_in_collective = False
    set_run_config(cfg)
    datasets_provider.is_distributed = True
    pretrain(cfg, datasets_provider, ModelType.encoder_or_decoder, forward_step, callbacks=[TelemetryCallback()])


if __name__ == "__main__":
    main()
