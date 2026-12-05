"""Distributed hybrid spectral (Muon) + Adam optimizer for Megatron-FSDP v1 + FP8.

Design overview:
- Applies whole-matrix Newton-Schulz spectral orthogonalization (Muon) to hidden 2D
  projection weights while routing embeddings, output_layer, norms, biases, and 1D/3D
  parameters (e.g., GDN conv1d / A_log / dt_bias) to native TE FusedAdam / Adam.
- Decomposes Megatron's fused linear layers (SwiGLU linear_fc1, gated/ungated GQA
  linear_qkv, GDN in_proj) into their constituent logical weight matrices prior to
  orthogonalization and recomposes the update tensor afterward, so spectral scaling
  0.2 * sqrt(max(m, n)) operates on true per-projection dimensions.
- Coordinates FSDP-sharded FP32 DTensors across the DPxCP process group using
  deterministic LPT owner assignment and a single per-wave all_to_all_single exchange
  with pre-allocated BF16 communication buffers.
- Persists Muon's FP32 Nesterov momentum inside state[p]["exp_avg"] alongside a zero
  state[p]["exp_avg_sq"] DTensor so Megatron's native fsdp_dtensor checkpoint
  save/resume (including fused-projection state-dict splitting) works out of the box
  without modifying shared Megatron-LM sources.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import os
import time
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

LOG = logging.getLogger(__name__)

_AUX_ONLY_TOKENS = frozenset(
    {"embed_tokens", "embedding", "word_embeddings", "lm_head", "output_layer"}
)
_NS5_COEFFS = (3.4445, -4.7750, 2.0315)
_NS5_STEPS = 5
_NS5_EPS = 1e-7
_RMS_SCALE_FACTOR = 0.2


@dataclass(frozen=True)
class ProjectionSpec:
    """Describes how a Megatron fused weight maps to logical 2D projection matrices."""

    kind: str
    logical_count: int


@dataclass
class ShardedMatrixPlan:
    """Per-parameter FSDP shard layout and rank ownership metadata."""

    name: str
    param: torch.nn.Parameter
    group: dict[str, Any]
    owner_rank: int
    shard_counts: list[int]
    shard_ranges: list[tuple[int, int]]
    shape: tuple[int, int]
    numel: int
    spec: ProjectionSpec


@dataclass
class StepTelemetry:
    """Per-step optimizer timing and coverage metrics."""

    step_seconds: float = 0.0
    active_params: int = 0
    logical_matrices: int = 0


_LAST_TELEMETRY = StepTelemetry()


def get_step_telemetry() -> dict[str, Any]:
    return {
        "muon_step_seconds": _LAST_TELEMETRY.step_seconds,
        "muon_active_params": _LAST_TELEMETRY.active_params,
        "muon_logical_matrices": _LAST_TELEMETRY.logical_matrices,
    }


def is_spectral_matrix_param(param_name: str, tensor: torch.Tensor) -> bool:
    """Return True if parameter should be updated by whole-matrix Muon."""
    if tensor.ndim != 2 or param_name.endswith(".bias"):
        return False
    return _AUX_ONLY_TOKENS.isdisjoint(param_name.split("."))


def ns5_orthogonalize(matrix: torch.Tensor, *, rms_match: bool = True) -> torch.Tensor:
    """Run 5-step quintic Newton-Schulz orthogonalization in BF16 with RMS scaling."""
    a, b, c = _NS5_COEFFS
    transposed = matrix.shape[0] > matrix.shape[1]
    x = matrix.transpose(0, 1) if transposed else matrix
    x = x / (x.norm() + _NS5_EPS)
    for _ in range(_NS5_STEPS):
        gram = x @ x.transpose(0, 1)
        poly = b * gram + (c * gram) @ gram
        x = a * x + poly @ x
    out = x.transpose(0, 1) if transposed else x
    if rms_match:
        out.mul_(_RMS_SCALE_FACTOR * math.sqrt(max(matrix.shape)))
    return out


def infer_projection_spec(
    param_name: str, shape: tuple[int, int], transformer_cfg: Any
) -> ProjectionSpec:
    """Classify Megatron fused projections into their logical sub-matrix layout."""
    rows, _cols = shape

    if param_name.endswith(".mlp.linear_fc1.weight") and getattr(
        transformer_cfg, "gated_linear_unit", True
    ):
        assert rows % 2 == 0, f"SwiGLU linear_fc1 row count must be even: {shape} ({param_name})"
        return ProjectionSpec(kind="swiglu_fc1", logical_count=2)

    if param_name.endswith(".self_attention.linear_qkv.weight"):
        num_kv = int(getattr(transformer_cfg, "num_query_groups", 0) or 0)
        num_q = int(getattr(transformer_cfg, "num_attention_heads", 0) or 0)
        head_dim = int(getattr(transformer_cfg, "kv_channels", 0) or 0)
        has_gate = bool(getattr(transformer_cfg, "attention_output_gate", False))
        if num_kv > 0 and num_q > 0 and head_dim > 0 and num_q % num_kv == 0:
            q_per_kv = num_q // num_kv
            expected_rows = num_kv * ((2 * q_per_kv + 2) if has_gate else (q_per_kv + 2)) * head_dim
            if rows == expected_rows:
                return ProjectionSpec(
                    kind="gqa_qkv_gated" if has_gate else "gqa_qkv",
                    logical_count=3,
                )

    if param_name.endswith(".self_attention.in_proj.weight"):
        nk = int(getattr(transformer_cfg, "linear_num_key_heads", 0) or 0)
        dk = int(getattr(transformer_cfg, "linear_key_head_dim", 0) or 0)
        nv = int(getattr(transformer_cfg, "linear_num_value_heads", 0) or 0)
        dv = int(getattr(transformer_cfg, "linear_value_head_dim", 0) or 0)
        if nk > 0 and dk > 0 and nv > 0 and dv > 0:
            if rows == 2 * nk * dk + 2 * nv * dv + 2 * nv:
                return ProjectionSpec(kind="gdn_in_proj", logical_count=4)

    return ProjectionSpec(kind="plain", logical_count=1)


def orthogonalize_projection(
    weight: torch.Tensor, spec: ProjectionSpec, transformer_cfg: Any
) -> torch.Tensor:
    """Decompose a fused projection, orthogonalize each logical matrix, and recompose."""
    kind = spec.kind
    if kind == "plain":
        return ns5_orthogonalize(weight)

    if kind == "swiglu_fc1":
        gate_w, up_w = torch.chunk(weight, 2, dim=0)
        return torch.cat((ns5_orthogonalize(gate_w), ns5_orthogonalize(up_w)), dim=0)

    if kind == "gdn_in_proj":
        qk_dim = int(transformer_cfg.linear_num_key_heads) * int(
            transformer_cfg.linear_key_head_dim
        )
        v_dim = int(transformer_cfg.linear_num_value_heads) * int(
            transformer_cfg.linear_value_head_dim
        )
        n_vheads = int(transformer_cfg.linear_num_value_heads)
        parts = torch.split(weight, [2 * qk_dim + v_dim, v_dim, n_vheads, n_vheads], dim=0)
        return torch.cat(tuple(ns5_orthogonalize(part) for part in parts), dim=0)

    if kind in ("gqa_qkv_gated", "gqa_qkv"):
        num_kv = int(transformer_cfg.num_query_groups)
        num_q = int(transformer_cfg.num_attention_heads)
        head_dim = int(transformer_cfg.kv_channels)
        q_dim = (num_q // num_kv) * head_dim
        hidden = weight.shape[1]

        if kind == "gqa_qkv_gated":
            blocks = weight.view(num_kv, 2 * q_dim + 2 * head_dim, hidden)
            q_blk, g_blk, k_blk, v_blk = torch.split(
                blocks, [q_dim, q_dim, head_dim, head_dim], dim=1
            )
            qg_orth = ns5_orthogonalize(
                torch.cat((q_blk, g_blk), dim=1).reshape(num_kv * 2 * q_dim, hidden)
            ).view(num_kv, 2 * q_dim, hidden)
            q_orth, g_orth = torch.split(qg_orth, [q_dim, q_dim], dim=1)
            k_orth = ns5_orthogonalize(k_blk.reshape(num_kv * head_dim, hidden)).view(
                num_kv, head_dim, hidden
            )
            v_orth = ns5_orthogonalize(v_blk.reshape(num_kv * head_dim, hidden)).view(
                num_kv, head_dim, hidden
            )
            return torch.cat((q_orth, g_orth, k_orth, v_orth), dim=1).reshape(weight.shape)

        blocks = weight.view(num_kv, q_dim + 2 * head_dim, hidden)
        q_blk, k_blk, v_blk = torch.split(blocks, [q_dim, head_dim, head_dim], dim=1)
        q_orth = ns5_orthogonalize(q_blk.reshape(num_kv * q_dim, hidden)).view(
            num_kv, q_dim, hidden
        )
        k_orth = ns5_orthogonalize(k_blk.reshape(num_kv * head_dim, hidden)).view(
            num_kv, head_dim, hidden
        )
        v_orth = ns5_orthogonalize(v_blk.reshape(num_kv * head_dim, hidden)).view(
            num_kv, head_dim, hidden
        )
        return torch.cat((q_orth, k_orth, v_orth), dim=1).reshape(weight.shape)

    raise ValueError(f"Unsupported projection spec kind: {kind}")


def _assign_owners_lpt(numels: list[int], world_size: int) -> list[int]:
    """Deterministically assign matrices to ranks via longest-processing-time first."""
    rank_loads = [0] * world_size
    owners = [0] * len(numels)
    for idx in sorted(range(len(numels)), key=lambda i: (-numels[i], i)):
        dst = min(range(world_size), key=lambda r: (rank_loads[r], r))
        owners[idx] = dst
        rank_loads[dst] += numels[idx]
    return owners


def _verify_and_build_ranges(
    name: str, total_numel: int, counts: list[int], raw_slices: list[tuple[int, int] | None]
) -> list[tuple[int, int]]:
    if sum(counts) != total_numel:
        raise RuntimeError(f"FSDP shard sum mismatch for {name}: {sum(counts)} != {total_numel}")
    if all(s is not None for s in raw_slices):
        ranges = [(int(s[0]), int(s[1])) for s in raw_slices]  # type: ignore[index]
        for rank_idx, (cnt, (start, stop)) in enumerate(zip(counts, ranges)):
            if stop - start != cnt:
                raise RuntimeError(
                    f"Shard range mismatch for {name} rank={rank_idx}: ({start},{stop}) vs {cnt}"
                )
        cursor = 0
        for start, stop in sorted((s, e) for s, e in ranges if e > s):
            if start != cursor:
                raise RuntimeError(
                    f"Non-contiguous FSDP ranges for {name}: expected {cursor}, got {start}"
                )
            cursor = stop
        if cursor != total_numel:
            raise RuntimeError(
                f"Incomplete FSDP coverage for {name}: covered {cursor} != {total_numel}"
            )
        return ranges

    ranges = []
    cursor = 0
    for cnt in counts:
        ranges.append((cursor, cursor + cnt))
        cursor += cnt
    return ranges


class AllToAllMatrixBroker:
    """Coordinates distributed all-to-all matrix gather, NS5 orthogonalization, and scatter."""

    def __init__(
        self,
        plans: list[ShardedMatrixPlan],
        pg: dist.ProcessGroup,
        transformer_cfg: Any,
        per_rank_wave_elems: int,
    ) -> None:
        self.plans = plans
        self.pg = pg
        self.world_size = dist.get_world_size(pg)
        self.rank = dist.get_rank(pg)
        self.transformer_cfg = transformer_cfg
        self.device = plans[0].param.to_local().device

        wave_budget = int(per_rank_wave_elems) * max(1, self.world_size)
        self.waves: list[list[int]] = []
        cur: list[int] = []
        cur_elems = 0
        for idx, plan in enumerate(plans):
            if cur and cur_elems + plan.numel > wave_budget:
                self.waves.append(cur)
                cur = []
                cur_elems = 0
            cur.append(idx)
            cur_elems += plan.numel
        if cur:
            self.waves.append(cur)

    def _all_to_all(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        dst_splits: list[int],
        src_splits: list[int],
    ) -> None:
        if self.world_size == 1:
            dst.copy_(src)
        else:
            dist.all_to_all_single(dst, src, dst_splits, src_splits, group=self.pg)

    def execute_wave(
        self,
        wave: list[int],
        active_mask: list[int],
        beta: float,
        lr_mult: float,
        ensure_state_fn: Any,
    ) -> None:
        active_indices = [idx for idx in wave if active_mask[idx]]
        if not active_indices:
            return

        by_owner: list[list[int]] = [[] for _ in range(self.world_size)]
        for idx in active_indices:
            by_owner[self.plans[idx].owner_rank].append(idx)

        send_splits = [
            sum(self.plans[idx].shard_counts[self.rank] for idx in bucket)
            for bucket in by_owner
        ]
        recv_splits = [
            sum(self.plans[idx].shard_counts[r] for idx in by_owner[self.rank])
            for r in range(self.world_size)
        ]

        # Pre-allocate flat BF16 send buffer and pack FP32 Nesterov momentum lookahead
        total_send = sum(send_splits)
        send_buf = torch.empty(total_send, device=self.device, dtype=torch.bfloat16)
        write_cursor = 0
        for bucket in by_owner:
            for idx in bucket:
                plan = self.plans[idx]
                st = ensure_state_fn(plan.param)
                local_n = plan.shard_counts[self.rank]
                if local_n == 0:
                    continue
                grad_flat = plan.param.grad.to_local().reshape(-1)
                mom_flat = st["exp_avg"].to_local().reshape(-1)
                mom_flat.mul_(beta).add_(grad_flat)
                send_buf.narrow(0, write_cursor, local_n).copy_(
                    grad_flat.add(mom_flat, alpha=beta)
                )
                write_cursor += local_n
        assert write_cursor == total_send

        recv_buf = torch.empty(sum(recv_splits), device=self.device, dtype=torch.bfloat16)
        self._all_to_all(recv_buf, send_buf, recv_splits, send_splits)

        rank_cursors = []
        acc = 0
        for sz in recv_splits:
            rank_cursors.append(acc)
            acc += sz

        # Reassemble owned full matrices, run NS5 orthogonalization, and write back in-place
        finite_flags: list[torch.Tensor] = []
        for idx in by_owner[self.rank]:
            plan = self.plans[idx]
            full_flat = torch.empty(plan.numel, device=self.device, dtype=torch.bfloat16)
            segments: list[tuple[int, int, torch.Tensor]] = []
            for r in range(self.world_size):
                cnt = plan.shard_counts[r]
                if cnt == 0:
                    continue
                start, _stop = plan.shard_ranges[r]
                packed_view = recv_buf.narrow(0, rank_cursors[r], cnt)
                full_flat.narrow(0, start, cnt).copy_(packed_view)
                segments.append((start, cnt, packed_view))
                rank_cursors[r] += cnt

            update_mat = orthogonalize_projection(
                full_flat.view(plan.shape), plan.spec, self.transformer_cfg
            )
            finite_flags.append(torch.isfinite(update_mat).all())
            update_flat = update_mat.reshape(-1)
            for start, cnt, packed_view in segments:
                packed_view.copy_(update_flat.narrow(0, start, cnt))

        all_finite = (
            torch.stack(finite_flags).all().int()
            if finite_flags
            else torch.ones((), device=self.device, dtype=torch.int32)
        )
        if self.world_size > 1:
            dist.all_reduce(all_finite, op=dist.ReduceOp.MIN, group=self.pg)
        if not all_finite.item():
            raise FloatingPointError("Nonfinite orthogonalized update in FSDPHybridMuonOptimizer")

        # Scatter orthogonalized updates back to shard owners and apply FP32 step
        self._all_to_all(send_buf, recv_buf, send_splits, recv_splits)
        read_cursor = 0
        for bucket in by_owner:
            for idx in bucket:
                plan = self.plans[idx]
                local_n = plan.shard_counts[self.rank]
                if local_n == 0:
                    continue
                step_lr = float(plan.group["lr"]) * lr_mult
                param_flat = plan.param.to_local().reshape(-1)
                update_shard = send_buf.narrow(0, read_cursor, local_n)
                param_flat.add_(update_shard, alpha=-step_lr)
                read_cursor += local_n


def _create_hybrid_optimizer_cls(base_adam_cls: type) -> type:
    """Dynamically subclass Megatron's base Adam class for FSDP hybrid Muon + Adam."""

    class FSDPHybridMuonOptimizer(base_adam_cls):
        def __init__(
            self,
            *args: Any,
            model_chunks: list[Any],
            dp_cp_group: dist.ProcessGroup,
            transformer_cfg: Any,
            muon_momentum: float = 0.95,
            muon_lr_mult: float = 1.0,
            muon_batch_max_per_rank_elems: int = 512 * 1024 * 1024,
            **kwargs: Any,
        ) -> None:
            super().__init__(*args, **kwargs)
            self._pg = dp_cp_group
            self._world_size = dist.get_world_size(dp_cp_group)
            self._rank = dist.get_rank(dp_cp_group)
            self._beta = float(muon_momentum)
            self._lr_mult = float(muon_lr_mult)
            self._transformer_cfg = transformer_cfg

            id_to_name: dict[int, str] = {}
            for chunk in model_chunks:
                for pname, param in chunk.named_parameters():
                    id_to_name[id(param)] = pname

            matrix_entries: list[tuple[str, torch.nn.Parameter, dict[str, Any]]] = []
            aux_param_count = 0
            for group in self.param_groups:
                for param in group["params"]:
                    pname = id_to_name.get(id(param))
                    if pname is None:
                        raise RuntimeError(
                            f"Unmapped optimizer parameter with shape={tuple(param.shape)}"
                        )
                    if is_spectral_matrix_param(pname, param):
                        matrix_entries.append((pname, param, group))
                    else:
                        aux_param_count += 1

            matrix_entries.sort(key=lambda item: item[0])
            if not matrix_entries or aux_param_count == 0:
                raise RuntimeError(
                    f"Hybrid optimizer expects both matrix and auxiliary params: "
                    f"matrix={len(matrix_entries)} aux={aux_param_count}"
                )

            # Collect FSDP shard extents across dp_cp_group once at construction time.
            local_layout = []
            for pname, param, _ in matrix_entries:
                if not isinstance(param, DTensor) or param.dtype != torch.float32:
                    raise RuntimeError(
                        f"Expected FP32 DTensor for {pname}, got {type(param)} ({param.dtype})"
                    )
                local_numel = int(param.to_local().numel())
                fsdp_sl = getattr(param, "megatron_fsdp_slice", None)
                local_layout.append(
                    (
                        local_numel,
                        (int(fsdp_sl.start), int(fsdp_sl.stop)) if fsdp_sl is not None else None,
                    )
                )

            gathered_layouts: list[Any] = [None] * self._world_size
            dist.all_gather_object(gathered_layouts, local_layout, group=self._pg)

            owners = _assign_owners_lpt(
                [int(p.numel()) for _, p, _ in matrix_entries], self._world_size
            )

            self._plans: list[ShardedMatrixPlan] = []
            total_logical = 0
            kind_hist: dict[str, int] = {}
            for idx, (pname, param, group) in enumerate(matrix_entries):
                counts = [gathered_layouts[r][idx][0] for r in range(self._world_size)]
                raw_slices = [gathered_layouts[r][idx][1] for r in range(self._world_size)]
                total_numel = int(param.numel())
                ranges = _verify_and_build_ranges(pname, total_numel, counts, raw_slices)
                spec = infer_projection_spec(pname, tuple(param.shape), transformer_cfg)
                total_logical += spec.logical_count
                kind_hist[spec.kind] = kind_hist.get(spec.kind, 0) + 1
                self._plans.append(
                    ShardedMatrixPlan(
                        name=pname,
                        param=param,
                        group=group,
                        owner_rank=owners[idx],
                        shard_counts=counts,
                        shard_ranges=ranges,
                        shape=(int(param.shape[0]), int(param.shape[1])),
                        numel=total_numel,
                        spec=spec,
                    )
                )

            self._total_logical = total_logical
            self._broker = AllToAllMatrixBroker(
                plans=self._plans,
                pg=self._pg,
                transformer_cfg=transformer_cfg,
                per_rank_wave_elems=muon_batch_max_per_rank_elems,
            )
            self._first_step_logged = False
            if self._rank == 0:
                LOG.info(
                    "FSDP_HYBRID_MUON_READY world=%d matrix_params=%d logical_matrices=%d "
                    "aux_params=%d waves=%d specs=%s momentum=%.3f lr_mult=%.3f",
                    self._world_size,
                    len(self._plans),
                    total_logical,
                    aux_param_count,
                    len(self._broker.waves),
                    kind_hist,
                    self._beta,
                    self._lr_mult,
                )

        def _ensure_momentum_state(self, param: torch.nn.Parameter) -> dict[str, Any]:
            st = self.state[param]
            if not st:
                st["exp_avg"] = torch.zeros_like(param.data)
                st["exp_avg_sq"] = torch.zeros_like(param.data)
            return st

        def _check_active_matrix_grads(
            self, saved_grads: list[torch.Tensor | None]
        ) -> list[int]:
            local_codes: list[int] = []
            for plan, grad in zip(self._plans, saved_grads):
                if grad is None:
                    local_codes.append(0)
                elif (
                    isinstance(grad, DTensor)
                    and grad.dtype == torch.float32
                    and grad.shape == plan.param.shape
                    and grad.to_local().numel() == plan.shard_counts[self._rank]
                ):
                    local_codes.append(1)
                else:
                    local_codes.append(2)

            codes_t = torch.tensor(local_codes, device=self._broker.device, dtype=torch.int32)
            min_t = codes_t.clone()
            max_t = codes_t.clone()
            if self._world_size > 1:
                dist.all_reduce(min_t, op=dist.ReduceOp.MIN, group=self._pg)
                dist.all_reduce(max_t, op=dist.ReduceOp.MAX, group=self._pg)

            if max_t.max().item() > 1:
                raise RuntimeError("FSDPHybridMuonOptimizer: gradient dtype/shape/layout mismatch")

            active = max_t.tolist()
            for idx, (mn, mx, plan) in enumerate(zip(min_t.tolist(), active, self._plans)):
                if mn != mx and local_codes[idx] == 0 and plan.shard_counts[self._rank] > 0:
                    raise RuntimeError(
                        f"FSDPHybridMuonOptimizer: missing grad on non-empty shard for {plan.name}"
                    )
            return active

        @torch.no_grad()
        def step(self, closure=None):
            if closure is not None:
                raise ValueError("FSDPHybridMuonOptimizer does not support closures")
            t0 = time.perf_counter()

            matrix_params = [plan.param for plan in self._plans]
            saved_grads = [p.grad for p in matrix_params]
            active_mask = self._check_active_matrix_grads(saved_grads)

            for wave in self._broker.waves:
                self._broker.execute_wave(
                    wave=wave,
                    active_mask=active_mask,
                    beta=self._beta,
                    lr_mult=self._lr_mult,
                    ensure_state_fn=self._ensure_momentum_state,
                )

            # Run native Adam / TE FusedAdam exclusively on auxiliary parameters.
            try:
                for p in matrix_params:
                    p.grad = None
                ret = super().step()
            finally:
                for p, g in zip(matrix_params, saved_grads):
                    p.grad = g

            dt = time.perf_counter() - t0
            _LAST_TELEMETRY.step_seconds = dt
            _LAST_TELEMETRY.active_params = sum(active_mask)
            _LAST_TELEMETRY.logical_matrices = self._total_logical

            if not self._first_step_logged and self._rank == 0:
                lrs = sorted({float(g["lr"]) for g in self.param_groups})
                LOG.info(
                    "FSDP_HYBRID_MUON_STEP active=%d/%d logical=%d lrs=%s lr_mult=%.3f step_s=%.3f",
                    sum(active_mask),
                    len(active_mask),
                    self._total_logical,
                    lrs,
                    self._lr_mult,
                    dt,
                )
                self._first_step_logged = True
            return ret

    return FSDPHybridMuonOptimizer


_HOOK_INSTALLED = False


def install(transformer_cfg: Any) -> None:
    """Install Megatron optimizer hook to enable FSDPHybridMuonOptimizer under MFSDP v1."""
    global _HOOK_INSTALLED
    if _HOOK_INSTALLED:
        return

    import megatron.core.optimizer as mopt

    orig_builder = mopt._get_megatron_optimizer_based_on_param_groups
    muon_momentum = float(os.environ.get("SFT_MUON_MOMENTUM", "0.95"))
    muon_lr_mult = float(os.environ.get("SFT_MUON_LR_MULT", "1.0"))
    per_rank_wave = int(
        os.environ.get("SFT_MUON_BATCH_MAX_PER_RANK_ELEMS", str(512 * 1024 * 1024))
    )

    def wrapped_builder(*args: Any, **kwargs: Any):
        opt_cfg = kwargs.get("config", args[0] if len(args) > 0 else None)
        model_chunks = kwargs.get("model_chunks", args[1] if len(args) > 1 else None)
        dp_group = kwargs.get("data_parallel_group", args[5] if len(args) > 5 else None)
        use_fsdp = bool(
            model_chunks and getattr(model_chunks[0].ddp_config, "use_megatron_fsdp", False)
        )
        if not use_fsdp or opt_cfg.optimizer != "adam":
            return orig_builder(*args, **kwargs)

        base_cls = (
            (torch.optim.AdamW if opt_cfg.decoupled_weight_decay else torch.optim.Adam)
            if mopt.USING_PYTORCH_OPTIMIZER
            else mopt.Adam
        )
        hybrid_cls = _create_hybrid_optimizer_cls(base_cls)

        def _ctor(*c_args: Any, **c_kwargs: Any):
            return hybrid_cls(
                *c_args,
                model_chunks=model_chunks,
                dp_cp_group=dp_group,
                transformer_cfg=transformer_cfg,
                muon_momentum=muon_momentum,
                muon_lr_mult=muon_lr_mult,
                muon_batch_max_per_rank_elems=per_rank_wave,
                **c_kwargs,
            )

        orig_adam = mopt.Adam
        orig_use_pt = mopt.USING_PYTORCH_OPTIMIZER
        try:
            mopt.Adam = _ctor
            mopt.USING_PYTORCH_OPTIMIZER = False
            if orig_use_pt:
                def _pt_ctor(*c_args: Any, **c_kwargs: Any):
                    c_kwargs.pop("adam_w_mode", None)
                    return _ctor(*c_args, **c_kwargs)

                mopt.Adam = _pt_ctor
            return orig_builder(*args, **kwargs)
        finally:
            mopt.Adam = orig_adam
            mopt.USING_PYTORCH_OPTIMIZER = orig_use_pt

    mopt._get_megatron_optimizer_based_on_param_groups = wrapped_builder
    _HOOK_INSTALLED = True
    LOG.info(
        "FSDP_HYBRID_MUON_HOOK_INSTALLED momentum=%.3f lr_mult=%.3f",
        muon_momentum,
        muon_lr_mult,
    )
