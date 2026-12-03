"""Cache Transformer Engine FA3 core outputs inside native activation recompute.

Zero-source-edit plugin for Megatron-LM + Transformer Engine + Ring-CP (`qkv_format='thd'`).
- Hooks `te_backends._flash_attn_fwd_v3` while preserving Ring-CP P2P and autograd context setup.
- Wraps `megatron.core.recompute.precision_aware_checkpoint` so each checkpoint chunk gets a
  private FIFO tape shared across Pass 1 (no-grad forward) and Pass 2 (grad-enabled replay).
- Uses a reusable 32 MiB-aligned pinned-host-memory slab pool + dedicated `_d2h_stream` +
  1-ahead LIFO async H2D prefetch on `_h2d_stream` overlapped with upstream backward layers.
"""
from __future__ import annotations

from collections import deque
from contextvars import ContextVar
from functools import wraps
from weakref import ref

import torch

_tape = ContextVar("sft_fa3_replay_tape", default=None)
_MIN_HOST_BYTES = 16 * 1024 * 1024
_SLAB_ALIGN_BYTES = 32 * 1024 * 1024

_STATE = {
    "installed": False,
    "enabled": False,
    "max_gpu_layers": 0,
    "prefetch_ahead": 1,
    "live_gpu_chunks": 0,
    "d2h_stream": None,
    "h2d_stream": None,
    "host_stack": [],
}

STATS = {
    "fa3_replay_hits": 0,
    "fa3_replay_gpu_hits": 0,
    "fa3_replay_host_hits": 0,
    "fa3_replay_prefetched_hits": 0,
    "fa3_replay_d2h_bytes": 0,
    "fa3_replay_h2d_bytes": 0,
}


class _PinnedSlabPool:
    """Reusable pinned host uint8 buffers keyed by 32 MiB-aligned capacity."""

    def __init__(self):
        self._free: dict[int, deque[tuple[torch.Tensor, torch.cuda.Event | None]]] = {}
        self.allocated_bytes = 0

    @staticmethod
    def _align(nbytes: int) -> int:
        return ((nbytes + _SLAB_ALIGN_BYTES - 1) // _SLAB_ALIGN_BYTES) * _SLAB_ALIGN_BYTES

    def acquire(self, nbytes: int) -> tuple[int, torch.Tensor, torch.cuda.Event | None]:
        best_cap = None
        for cap, bucket in self._free.items():
            if cap >= nbytes and bucket and (best_cap is None or cap < best_cap):
                best_cap = cap
        if best_cap is not None:
            buf, ready_event = self._free[best_cap].popleft()
            return best_cap, buf, ready_event
        cap = self._align(nbytes)
        buf = torch.empty(cap, dtype=torch.uint8, device="cpu", pin_memory=True)
        self.allocated_bytes += cap
        return cap, buf, None

    def release(self, cap: int, buf: torch.Tensor, ready_event: torch.cuda.Event | None) -> None:
        bucket = self._free.get(cap)
        if bucket is None:
            bucket = deque()
            self._free[cap] = bucket
        bucket.append((buf, ready_event))


_PINNED_POOL = _PinnedSlabPool()


def reset_step_stats() -> None:
    for k in STATS:
        STATS[k] = 0


def get_step_stats() -> dict:
    out = dict(STATS)
    out["fa3_pinned_pool_GiB"] = _PINNED_POOL.allocated_bytes / (2 ** 30)
    out["fa3_live_gpu_chunks"] = _STATE["live_gpu_chunks"]
    return out


def _argument_signature(args, kwargs):
    def signature(value):
        if torch.is_tensor(value):
            return (tuple(value.shape), value.stride(), value.dtype, value.device)
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, tuple):
            return tuple(signature(v) for v in value)
        return type(value)

    return tuple(map(signature, args)), tuple((k, signature(v)) for k, v in sorted(kwargs.items()))


def _get_stream(key: str, device: torch.device) -> torch.cuda.Stream:
    stream = _STATE[key]
    if stream is None or stream.device != device:
        stream = torch.cuda.Stream(device=device)
        _STATE[key] = stream
    return stream


def _prefetch_chunk_tape(tape: deque, chunk_ctx: dict) -> None:
    if chunk_ctx.get("prefetched") or not tape:
        return
    chunk_ctx["prefetched"] = True
    for entry in tape:
        offloaded = entry[4]
        if not offloaded:
            continue
        device = entry[6].device
        h2d_stream = _get_stream("h2d_stream", device)
        for index, info in list(offloaded.items()):
            cap, slab_buf, host_view, d2h_event, weak_source, source_version, prefetched = info
            if prefetched is not None:
                continue
            h2d_stream.wait_event(d2h_event)
            with torch.cuda.stream(h2d_stream):
                restored = torch.empty(host_view.shape, dtype=host_view.dtype, device=device)
                restored.copy_(host_view, non_blocking=True)
            h2d_done = torch.cuda.Event()
            h2d_done.record(h2d_stream)
            _PINNED_POOL.release(cap, slab_buf, h2d_done)
            STATS["fa3_replay_h2d_bytes"] += host_view.numel() * host_view.element_size()
            offloaded[index] = (
                cap,
                None,
                host_view,
                d2h_event,
                weak_source,
                source_version,
                (restored, h2d_done),
            )


def _trigger_next_prefetches(current_tape: deque) -> None:
    stack = _STATE["host_stack"]
    for i in range(len(stack) - 1, -1, -1):
        if stack[i][0] is current_tape:
            stack.pop(i)
            break
    ahead = _STATE["prefetch_ahead"]
    if ahead <= 0 or not stack:
        return
    for idx in range(len(stack) - 1, max(-1, len(stack) - 1 - ahead), -1):
        next_tape, next_ctx = stack[idx]
        if not next_ctx.get("prefetched"):
            _prefetch_chunk_tape(next_tape, next_ctx)


def _install_backend_hook() -> None:
    from transformer_engine.pytorch.attention.dot_product_attention import backends

    native = backends._flash_attn_fwd_v3
    if getattr(native, "_sft_fa3_replay_hook", False):
        return

    @wraps(native)
    def forward(*args, **kwargs):
        state = _tape.get()
        if state is None:
            return native(*args, **kwargs)
        tape, replay, chunk_ctx = state
        signature = _argument_signature(args, kwargs)

        if replay:
            if not tape:
                raise RuntimeError("Unexpected FA3 call during checkpoint replay (empty tape)")
            saved_signature, container, result, versions, offloaded, event, producer = tape.popleft()
            if signature != saved_signature:
                raise RuntimeError(
                    f"FA3 checkpoint replay changed the attention call: {signature} != {saved_signature}"
                )
            consumer = torch.cuda.current_stream(producer.device)
            if consumer != producer:
                consumer.wait_event(event)

            used_host = bool(offloaded)
            used_prefetch = False
            for index, (item, version) in enumerate(zip(result, versions, strict=True)):
                if index in offloaded:
                    cap, slab_buf, host_view, d2h_event, weak_source, source_version, prefetched = offloaded[index]
                    original = weak_source()
                    if original is not None and original._version != source_version:
                        raise RuntimeError("FA3 output was modified after its host snapshot")
                    if prefetched is not None:
                        restored, h2d_done = prefetched
                        consumer.wait_event(h2d_done)
                        restored.record_stream(consumer)
                        result[index] = restored
                        used_prefetch = True
                    else:
                        consumer.wait_event(d2h_event)
                        restored = torch.empty(host_view.shape, dtype=host_view.dtype, device=producer.device)
                        restored.copy_(host_view, non_blocking=True)
                        h2d_done = torch.cuda.Event()
                        h2d_done.record(consumer)
                        _PINNED_POOL.release(cap, slab_buf, h2d_done)
                        STATS["fa3_replay_h2d_bytes"] += host_view.numel() * host_view.element_size()
                        result[index] = restored
                    continue
                if torch.is_tensor(item):
                    if item._version != version:
                        raise RuntimeError("FA3 output was modified before checkpoint replay")
                    if consumer != producer:
                        item.record_stream(consumer)

            STATS["fa3_replay_hits"] += 1
            if used_host:
                STATS["fa3_replay_host_hits"] += 1
                if used_prefetch:
                    STATS["fa3_replay_prefetched_hits"] += 1
            else:
                STATS["fa3_replay_gpu_hits"] += 1
            return container(result)

        if chunk_ctx["use_host"] is None:
            if _STATE["live_gpu_chunks"] < _STATE["max_gpu_layers"]:
                chunk_ctx["use_host"] = False
                _STATE["live_gpu_chunks"] += 1
                chunk_ctx["counted_gpu"] = True
            else:
                chunk_ctx["use_host"] = True
        use_host = chunk_ctx["use_host"]

        output = native(*args, **kwargs)
        if type(output) not in (tuple, list):
            raise RuntimeError(f"Unexpected Transformer Engine FA3 output container: {type(output)}")

        saved = [item.detach() if torch.is_tensor(item) else item for item in output]
        versions = tuple(item._version if torch.is_tensor(item) else None for item in saved)
        first_tensor = next(item for item in saved if torch.is_tensor(item))
        device = first_tensor.device
        producer = torch.cuda.current_stream(device)

        offloaded = {}
        if use_host:
            d2h_stream = _get_stream("d2h_stream", device)
            d2h_stream.wait_stream(producer)
            for index, item in enumerate(output):
                if (
                    torch.is_tensor(item)
                    and item.device.type == "cuda"
                    and item.is_contiguous()
                    and item.numel() * item.element_size() >= _MIN_HOST_BYTES
                ):
                    nbytes = item.numel() * item.element_size()
                    cap, slab_buf, prev_h2d_done = _PINNED_POOL.acquire(nbytes)
                    if prev_h2d_done is not None:
                        d2h_stream.wait_event(prev_h2d_done)
                    host_view = slab_buf[:nbytes].view(item.dtype).view(item.shape)
                    with torch.cuda.stream(d2h_stream):
                        host_view.copy_(item.detach(), non_blocking=True)
                    item.record_stream(d2h_stream)
                    d2h_event = torch.cuda.Event()
                    d2h_event.record(d2h_stream)
                    saved[index] = None
                    offloaded[index] = (
                        cap,
                        slab_buf,
                        host_view,
                        d2h_event,
                        ref(item),
                        versions[index],
                        None,
                    )
                    STATS["fa3_replay_d2h_bytes"] += nbytes

        event = torch.cuda.Event()
        event.record(producer)
        tape.append((signature, type(output), saved, versions, offloaded, event, producer))
        return output

    forward._sft_fa3_replay_hook = True
    backends._flash_attn_fwd_v3 = forward


def _release_unconsumed_tape(tape: deque, chunk_ctx: dict) -> None:
    stack = _STATE["host_stack"]
    for i in range(len(stack) - 1, -1, -1):
        if stack[i][0] is tape:
            stack.pop(i)
            break
    while tape:
        _, _, _, _, offloaded, _, _ = tape.popleft()
        for cap, slab_buf, _, d2h_event, _, _, _ in offloaded.values():
            if slab_buf is not None:
                _PINNED_POOL.release(cap, slab_buf, d2h_event)
    if chunk_ctx.get("counted_gpu"):
        _STATE["live_gpu_chunks"] = max(0, _STATE["live_gpu_chunks"] - 1)
        chunk_ctx["counted_gpu"] = False


def retain_fa3_core(function, *, force_use_host: bool | None = None):
    """Wrap one checkpointed chunk callable with a private Pass-1 -> Pass-2 FA3 tape."""
    _install_backend_hook()
    tape = deque()
    chunk_ctx = {
        "use_host": force_use_host,
        "counted_gpu": False,
        "recorded": False,
        "prefetched": False,
    }

    @wraps(function)
    def wrapped(*args, **kwargs):
        replay = torch.is_grad_enabled()
        if replay and chunk_ctx["recorded"]:
            if chunk_ctx["use_host"] and not chunk_ctx["prefetched"]:
                _prefetch_chunk_tape(tape, chunk_ctx)
            _trigger_next_prefetches(tape)

        token = _tape.set((tape, replay, chunk_ctx))
        try:
            value = function(*args, **kwargs)
            if replay:
                if tape:
                    raise RuntimeError(
                        f"FA3 checkpoint replay did not consume all saved outputs (remaining={len(tape)})"
                    )
            else:
                if len(tape) > 0:
                    chunk_ctx["recorded"] = True
                    if chunk_ctx["use_host"]:
                        _STATE["host_stack"].append((tape, chunk_ctx))
            return value
        finally:
            _tape.reset(token)
            if replay:
                _release_unconsumed_tape(tape, chunk_ctx)

    return wrapped


def install(*, max_gpu_layers: int = 0, prefetch_ahead: int = 1) -> None:
    """Install FA3 replay cache into TE backends and Megatron recompute."""
    _STATE["max_gpu_layers"] = int(max_gpu_layers)
    _STATE["prefetch_ahead"] = int(prefetch_ahead)
    _STATE["enabled"] = True
    _install_backend_hook()
    if _STATE["installed"]:
        return

    import megatron.core.recompute as recompute_mod

    orig_pac = recompute_mod.precision_aware_checkpoint

    @wraps(orig_pac)
    def wrapped_pac(function, config, tp_group, *args, **kwargs):
        if _STATE["enabled"] and not getattr(config, "fp8_dot_product_attention", False) and not config.fp4:
            function = retain_fa3_core(function)
        return orig_pac(function, config, tp_group, *args, **kwargs)

    recompute_mod.precision_aware_checkpoint = wrapped_pac
    _STATE["installed"] = True
