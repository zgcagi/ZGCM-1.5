"""Runtime compatibility shims and memory/communicator guards for 262K Megatron-LM training.

Consolidates four lightweight process-local helpers (zero modifications to upstream libraries):
1. FA3 <-> Transformer Engine keyword argument translation (`window_size`, `causal`).
2. `causal_conv1d_bwd_function` channel-last `stride % 8 == 0` alignment wrapper for `TP=1` GDN fusion.
3. FLA Triton cold-start autotuner OOM candidate isolation (`chunk_bwd_kernel_dqkwg`).
4. Ring-CP bidirectional communicator warmup and low-free-memory finalize cache guard.
"""
from __future__ import annotations

import functools
import json
import logging
import os

import torch
import torch.distributed as dist

LOG = logging.getLogger(__name__)

GDN_CONV_STATS = {
    "installed": False,
    "calls": 0,
    "aligned_calls": 0,
}
_ORIG_CONV1D_BWD = None


def install_fa3_te_compat() -> None:
    """Translate TE split window/causal kwargs to bundled FlashAttention-3 tuple API."""
    import flash_attn_interface as fa3

    if getattr(fa3._flash_attn_forward, "_sft_te_compat", False):
        return

    def _adapt(fn):
        @functools.wraps(fn)
        def wrapped(*args, **kw):
            if "window_size_left" in kw or "window_size_right" in kw:
                assert "window_size" not in kw, "Ambiguous window specification"
                kw["window_size"] = (kw.pop("window_size_left", -1), kw.pop("window_size_right", -1))
            if "is_causal" in kw:
                assert "causal" not in kw, "Ambiguous causal specification"
                kw["causal"] = kw.pop("is_causal")
            return fn(*args, **kw)

        wrapped._sft_te_compat = True
        return wrapped

    fa3._flash_attn_forward = _adapt(fa3._flash_attn_forward)
    fa3._flash_attn_backward = _adapt(fa3._flash_attn_backward)


def install_triton_memory_guard() -> None:
    """Release inactive PyTorch cache blocks before Triton autotune benches and reject OOM tiles."""
    try:
        from triton.runtime.autotuner import Autotuner
    except ImportError:
        return

    if getattr(Autotuner._bench, "_sft_memory_guard", False):
        return

    orig_bench = Autotuner._bench
    orig_run = Autotuner.run

    def _bench(self, *args, **kwargs):
        torch.cuda.empty_cache()
        try:
            result = orig_bench(self, *args, **kwargs)
            if min(result) < float("inf"):
                self._sft_valid_candidates = getattr(self, "_sft_valid_candidates", 0) + 1
            return result
        except Exception as exc:
            if (
                getattr(self.base_fn, "__name__", "") == "chunk_bwd_kernel_dqkwg"
                and "Triton Error [CUDA]: out of memory" in str(exc)
            ):
                self._sft_oom_candidates = getattr(self, "_sft_oom_candidates", 0) + 1
                LOG.warning("Rejected OOM autotune candidate for chunk_bwd_kernel_dqkwg: %s", kwargs.get("config"))
                torch.cuda.empty_cache()
                return [float("inf")] * 3
            raise

    def _run(self, *args, **kwargs):
        self._sft_valid_candidates = 0
        self._sft_oom_candidates = 0
        result = orig_run(self, *args, **kwargs)
        if self._sft_oom_candidates and not self._sft_valid_candidates:
            raise RuntimeError("All Triton autotune candidates failed with CUDA OOM")
        return result

    _bench._sft_memory_guard = True
    Autotuner._bench = _bench
    Autotuner.run = _run


def _is_misaligned_channel_last(t) -> bool:
    if t is None or not isinstance(t, torch.Tensor) or t.ndim != 3:
        return False
    if t.stride(1) != 1:
        return False
    return (t.stride(0) % 8 != 0) or (t.stride(2) % 8 != 0)


def _to_aligned_channel_last(t: torch.Tensor) -> torch.Tensor:
    assert t.shape[1] % 8 == 0, f"conv_dim={t.shape[1]} must be divisible by 8"
    return t.permute(0, 2, 1).contiguous().permute(0, 2, 1)


def _empty_aligned_channel_last(t: torch.Tensor) -> torch.Tensor:
    assert t.shape[1] % 8 == 0, f"conv_dim={t.shape[1]} must be divisible by 8"
    return torch.empty((t.shape[0], t.shape[2], t.shape[1]), dtype=t.dtype, device=t.device).permute(0, 2, 1)


def _aligned_causal_conv1d_bwd(
    x, weight, bias, dout, seq_idx, initial_states, dfinal_states, dx, return_dinitial_states, activation
):
    GDN_CONV_STATS["calls"] += 1
    x_bad = _is_misaligned_channel_last(x)
    dout_bad = _is_misaligned_channel_last(dout)
    dx_bad = _is_misaligned_channel_last(dx)

    if not (x_bad or dout_bad or dx_bad):
        return _ORIG_CONV1D_BWD(
            x, weight, bias, dout, seq_idx, initial_states, dfinal_states, dx, return_dinitial_states, activation
        )

    GDN_CONV_STATS["aligned_calls"] += 1
    x_in = _to_aligned_channel_last(x) if x_bad else x
    dout_in = _to_aligned_channel_last(dout) if dout_bad else dout
    dx_in = _empty_aligned_channel_last(dx) if dx_bad else dx
    ret = _ORIG_CONV1D_BWD(
        x_in, weight, bias, dout_in, seq_idx, initial_states, dfinal_states, dx_in, return_dinitial_states, activation
    )
    if dx_bad:
        dx.copy_(dx_in)
        return (dx, ret[1], ret[2], ret[3])
    return ret


def install_gdn_conv_compat() -> bool:
    """Wrap causal_conv1d_bwd_function to satisfy stride%8 alignment when TP=1."""
    global _ORIG_CONV1D_BWD
    if GDN_CONV_STATS["installed"]:
        return True
    if os.environ.get("SFT_GDN_CONV_ALIGN_PATCH", "1") != "1":
        return False

    import megatron.core.fusions.fused_pre_gated_delta_rule as fpgdr

    orig = getattr(fpgdr, "causal_conv1d_bwd_function", None)
    if orig is None:
        return False
    if orig is not _aligned_causal_conv1d_bwd:
        _ORIG_CONV1D_BWD = orig
        fpgdr.causal_conv1d_bwd_function = _aligned_causal_conv1d_bwd
    GDN_CONV_STATS["installed"] = True
    return True


def reset_gdn_conv_stats() -> None:
    GDN_CONV_STATS["calls"] = 0
    GDN_CONV_STATS["aligned_calls"] = 0


def get_gdn_conv_stats() -> dict:
    return dict(GDN_CONV_STATS)


def _warm_ring_group(group, device: torch.device) -> None:
    if group is None:
        return
    ranks = dist.get_process_group_ranks(group)
    if len(ranks) <= 1:
        return
    local = dist.get_rank(group)
    for direction in (1, -1):
        send = torch.tensor([dist.get_rank()], device=device, dtype=torch.int64)
        recv = torch.empty_like(send)
        dst = ranks[(local + direction) % len(ranks)]
        src = ranks[(local - direction) % len(ranks)]
        if local % 2 == 0:
            reqs = [dist.isend(send, dst, group), dist.irecv(recv, src, group)]
        else:
            reqs = [dist.irecv(recv, src, group), dist.isend(send, dst, group)]
        for req in reqs:
            req.wait()
        assert recv.item() == src, (recv.item(), src)


def warm_megatron_communicators() -> None:
    """Eagerly initialize Ring-CP P2P and DP/WORLD collectives before peak memory allocation."""
    from megatron.core import parallel_state as ps

    torch.cuda.empty_cache()
    device = torch.device("cuda", torch.cuda.current_device())
    _warm_ring_group(ps.get_context_parallel_group(), device)
    _warm_ring_group(ps.get_pipeline_model_parallel_group(), device)
    for group in (ps.get_data_parallel_group(with_context_parallel=True), dist.group.WORLD):
        val = torch.ones(1, device=device, dtype=torch.int64)
        dist.all_reduce(val, group=group)
        assert val.item() == dist.get_world_size(group)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def install_finalize_memory_guard() -> None:
    """Reclaim cached CUDA allocator blocks before gradient finalization only when free HBM is low."""
    import megatron.training.training as training

    original = training.finalize_model_grads
    if getattr(original, "_sft_finalize_guard", False):
        return
    threshold_bytes = int(float(os.environ.get("SFT_FINALIZE_EMPTY_CACHE_FREE_GIB", "4.0")) * (1024 ** 3))

    def guarded(*args, **kwargs):
        if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] < threshold_bytes:
            torch.cuda.empty_cache()
        return original(*args, **kwargs)

    guarded._sft_finalize_guard = True
    training.finalize_model_grads = guarded
