"""Skip terminal MLP `linear_fc2` forward GEMM during checkpoint recompute (Pass 2).

Zero-source-edit plugin for Transformer Engine + TP=1 + Megatron-FSDP,
supporting both BF16 and FP8 (`blockwise` / `tensorwise`).

For any uniform checkpoint chunk `[start, end)` ending on a plain residual `MLPLayer`
(`y = residual + dropout(linear_fc2(x))` with `dropout=0`, `bias=None`, `TP=1`):
- Pass 1 (`not torch.is_grad_enabled()`) executes the full `linear_fc2` forward GEMM.
- Pass 2 (`torch.is_grad_enabled()` inside checkpoint backward) quantizes and saves inputs/weights
  for backward, while skipping `general_gemm` because neither `bias_dropout_add` backward nor
  TE `_Linear.backward` reads the numerical value of `fc2`'s forward output.
"""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps

import torch

_in_checkpoint_replay = ContextVar("sft_in_checkpoint_replay", default=False)
_active_replay = ContextVar("sft_terminal_fc2_replay", default=None)

_INSTALLED = False
_ENABLED = False

STATS = {
    "fc2_replay_skips": 0,
    "fc2_registered_layers": 0,
}


@dataclass
class _ProjectionReplay:
    skipped: bool = False


def reset_step_stats() -> None:
    STATS["fc2_replay_skips"] = 0


def get_step_stats() -> dict:
    return dict(STATS)


def _tensor_shape_and_device(obj):
    if isinstance(obj, torch.Tensor):
        return tuple(obj.shape), obj.device
    if hasattr(obj, "size") and hasattr(obj, "device"):
        return tuple(obj.size()), obj.device
    for attr in ("_rowwise_data", "_data", "_columnwise_data"):
        inner = getattr(obj, attr, None)
        if isinstance(inner, torch.Tensor):
            return tuple(inner.shape), inner.device
    raise RuntimeError(f"Cannot extract shape/device from TE tensor object {type(obj)}")


def _wrap_checkpoint_replay_flag() -> None:
    import megatron.core.recompute as recompute_mod

    orig_pac = recompute_mod.precision_aware_checkpoint
    if getattr(orig_pac, "_sft_fc2_replay_flag", False):
        return

    @wraps(orig_pac)
    def wrapped_pac(function, config, tp_group, *args, **kwargs):
        if _ENABLED and not config.fp4:
            inner = function

            @wraps(inner)
            def flagged(*f_args, **f_kwargs):
                if torch.is_grad_enabled():
                    token = _in_checkpoint_replay.set(True)
                    try:
                        return inner(*f_args, **f_kwargs)
                    finally:
                        _in_checkpoint_replay.reset(token)
                return inner(*f_args, **f_kwargs)

            function = flagged
        return orig_pac(function, config, tp_group, *args, **kwargs)

    wrapped_pac._sft_fc2_replay_flag = True
    recompute_mod.precision_aware_checkpoint = wrapped_pac


def install() -> None:
    """Install TE 2.16.x `general_gemm` hook and checkpoint replay scope."""
    global _INSTALLED, _ENABLED
    _ENABLED = True
    if _INSTALLED:
        return

    import transformer_engine as te
    from transformer_engine.pytorch.module import linear

    if not te.__version__.startswith("2.16."):
        raise RuntimeError(
            f"Terminal FC2 replay requires Transformer Engine 2.16.x (got {te.__version__}); "
            "set SFT_TERMINAL_FC2_REPLAY=0 to disable on other TE versions."
        )

    orig_gemm = linear.general_gemm

    @wraps(orig_gemm)
    def replay_gemm(*args, **kwargs):
        state = _active_replay.get()
        if state is None:
            return orig_gemm(*args, **kwargs)
        if len(args) != 2:
            raise RuntimeError(f"Unexpected TE 2.16 general_gemm positional args: len={len(args)}")
        weight, inputs = args
        w_shape, _ = _tensor_shape_and_device(weight)
        x_shape, dev = _tensor_shape_and_device(inputs)
        out_dtype = kwargs.get("out_dtype", torch.bfloat16)
        if (
            state.skipped
            or kwargs.get("grad", False)
            or len(w_shape) != 2
            or len(x_shape) not in (2, 3)
            or out_dtype != torch.bfloat16
            or kwargs.get("bias") is not None
            or kwargs.get("ub") is not None
            or kwargs.get("ub_type") is not None
            or kwargs.get("extra_output") is not None
        ):
            raise RuntimeError(
                f"Unexpected TE 2.16 terminal FC2 replay GEMM: "
                f"skipped={state.skipped} w={w_shape}/{type(weight).__name__} "
                f"x={x_shape}/{type(inputs).__name__} out_dtype={out_dtype}"
            )
        out_shape = (*x_shape[:-1], w_shape[0])
        state.skipped = True
        STATS["fc2_replay_skips"] += 1
        return torch.zeros((), dtype=out_dtype, device=dev).expand(out_shape), None, None, None

    linear.general_gemm = replay_gemm
    _wrap_checkpoint_replay_flag()
    _INSTALLED = True


def _unwrap_model(model):
    cur = model
    while hasattr(cur, "module"):
        cur = cur.module
    return cur


def register_terminal_fc2_layers(models, *, recompute_num_layers: int) -> int:
    """Wrap `linear_fc2.forward` on every terminal MLPLayer of each uniform checkpoint chunk."""
    if not _INSTALLED:
        raise RuntimeError("Call te_terminal_fc2_replay.install() before register_terminal_fc2_layers()")

    from megatron.core.extensions.transformer_engine import TERowParallelLinear
    from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
    from megatron.core.ssm.mlp_layer import MLPLayer
    from megatron.core.transformer.mlp import MLP

    registered = 0
    for wrapped_model in models:
        model = _unwrap_model(wrapped_model)
        decoder = getattr(getattr(model, "language_model", model), "decoder", None)
        if decoder is None or not hasattr(decoder, "layers"):
            raise RuntimeError(f"Could not locate decoder.layers on {type(model)}")
        layers = decoder.layers
        n_layers = len(layers)
        step = int(recompute_num_layers)
        if step <= 0:
            raise ValueError(f"Invalid recompute_num_layers={recompute_num_layers}")

        for start in range(0, n_layers, step):
            end_idx = min(start + step, n_layers) - 1
            layer = layers[end_idx]
            if type(layer) is not MLPLayer:
                continue
            if (
                type(layer.mlp) is not MLP
                or layer.mlp_bda is not get_bias_dropout_add
                or layer.hidden_dropout != 0.0
                or getattr(layer, "recompute_pre_mlp_layernorm", False)
                or getattr(layer, "mlp_norm_manager", None) is not None
            ):
                raise RuntimeError(f"Terminal MLPLayer {end_idx} failed plain residual MLP invariant")
            projection = layer.mlp.linear_fc2
            if (
                type(projection) is not TERowParallelLinear
                or projection.parallel_mode != "row"
                or projection.tp_size != 1
                or projection.sequence_parallel
                or projection.apply_bias
                or projection.te_return_bias
                or any(
                    getattr(projection, flag, False)
                    for flag in (
                        "ub_overlap_rs_fprop",
                        "ub_overlap_ag_fprop",
                        "ub_overlap_ag_dgrad",
                        "ub_overlap_rs_dgrad",
                        "ub_bulk_wgrad",
                        "ub_bulk_dgrad",
                    )
                )
            ):
                raise RuntimeError(f"Terminal MLPLayer {end_idx} linear_fc2 failed TP=1 invariant")

            if getattr(projection.forward, "_sft_terminal_fc2_wrapped", False):
                registered += 1
                continue

            orig_fwd = projection.forward

            @wraps(orig_fwd)
            def wrapped_fc2_forward(inputs, *args, _orig=orig_fwd, **kwargs):
                if _ENABLED and _in_checkpoint_replay.get() and torch.is_grad_enabled():
                    if not (
                        inputs.is_cuda
                        and inputs.requires_grad
                        and not torch.cuda.is_current_stream_capturing()
                    ):
                        raise RuntimeError("Terminal FC2 replay requires grad-enabled CUDA execution")
                    state = _ProjectionReplay()
                    token = _active_replay.set(state)
                    try:
                        out = _orig(inputs, *args, **kwargs)
                        if not state.skipped:
                            raise RuntimeError("Terminal FC2 replay did not intercept TE general_gemm")
                        return out
                    finally:
                        _active_replay.reset(token)
                return _orig(inputs, *args, **kwargs)

            wrapped_fc2_forward._sft_terminal_fc2_wrapped = True
            projection.forward = wrapped_fc2_forward
            registered += 1

    STATS["fc2_registered_layers"] = registered
    return registered
