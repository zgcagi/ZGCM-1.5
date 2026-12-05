"""Document-isolated 262K THD packed data loader with exact-multiset DP L^2 balancing and async prefetch."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import itertools
import json
import os
from pathlib import Path
import queue
import threading
import time

import torch
from megatron.core import parallel_state as ps
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.training.global_vars import get_run_config, get_train_state


def get_data_root() -> Path:
    raw = os.environ.get("SFT_DATA_ROOT")
    if not raw:
        raise RuntimeError("SFT_DATA_ROOT must be set to the <dataset>/runtime directory")
    return Path(raw)


def pack_l2_cost(pack_entry: dict) -> int:
    """Quadratic attention proxy `sum(L^2)` for one packed window."""
    return sum(int(s["aligned_tokens"]) * int(s["aligned_tokens"]) for s in pack_entry["segments"])


def balance_batch_packs(batch_pack_ids: list[int | None], pack_costs: list[int], dp: int):
    """Partition `batch_pack_ids` into `dp` equal-sized buckets minimizing max bucket `sum(L^2)`."""
    n = len(batch_pack_ids)
    assert n % dp == 0, f"Batch size {n} not divisible by dp={dp}"
    m = n // dp
    costs = [0 if pid is None else pack_costs[pid] for pid in batch_pack_ids]

    if dp == 1:
        order = sorted(range(n), key=lambda i: (-costs[i], -1 if batch_pack_ids[i] is None else batch_pack_ids[i], i))
        return ([batch_pack_ids[i] for i in order],)

    if m == 1:
        return tuple([batch_pack_ids[r]] for r in range(dp))

    if dp == 2 and n == 8:
        total = sum(costs)
        best_key = None
        best_g0 = None
        for g0 in itertools.combinations(range(8), 4):
            s0 = costs[g0[0]] + costs[g0[1]] + costs[g0[2]] + costs[g0[3]]
            s1 = total - s0
            key = (abs(s0 - s1), max(s0, s1), g0)
            if best_key is None or key < best_key:
                best_key = key
                best_g0 = g0
        g0_set = set(best_g0)
        g1 = [i for i in range(8) if i not in g0_set]
        sort_key = lambda idx: (-costs[idx], -1 if batch_pack_ids[idx] is None else batch_pack_ids[idx], idx)
        return (
            [batch_pack_ids[i] for i in sorted(best_g0, key=sort_key)],
            [batch_pack_ids[i] for i in sorted(g1, key=sort_key)],
        )

    sorted_idx = sorted(range(n), key=lambda i: (-costs[i], -1 if batch_pack_ids[i] is None else batch_pack_ids[i], i))
    if m == 2:
        bins = [[batch_pack_ids[sorted_idx[r]], batch_pack_ids[sorted_idx[n - 1 - r]]] for r in range(dp)]
        return tuple(bins)

    bin_sums = [0] * dp
    bins = [[] for _ in range(dp)]
    for idx in sorted_idx:
        target = min((r for r in range(dp) if len(bins[r]) < m), key=lambda r: (bin_sums[r], len(bins[r]), r))
        bins[target].append(batch_pack_ids[idx])
        bin_sums[target] += costs[idx]
    return tuple(bins)


def collate_cpu(segments, capacity: int, cp: int, cp_rank: int, *, need_inputs=True, need_labels=True, pin=False):
    """Assemble Ring-CP symmetric-sharded CPU tensors for one packed sequence."""
    positions = torch.zeros((3, capacity), dtype=torch.long)
    ids = torch.zeros(capacity, dtype=torch.long) if need_inputs else None
    labels = torch.zeros(capacity, dtype=torch.long) if need_labels else None
    mask = torch.zeros(capacity, dtype=torch.bool) if need_labels else None
    boundaries, selects = [0], []
    feature_positions, features = [], []

    for record, reserved, dummy in segments:
        start = boundaries[-1]
        n = record["num_tokens"] - 1
        assert 0 < n <= reserved and start + reserved <= capacity
        assert reserved % (2 * cp) == 0, (reserved, cp)
        if need_inputs:
            ids[start : start + n] = record["input_ids"][:-1]
            for ref, feature in record.get("resolved_features", []):
                end = min(ref["end"], n)
                assert len(feature) == ref["end"] - ref["start"]
                if end > ref["start"]:
                    feature_positions.append(torch.arange(start + ref["start"], start + end))
                    features.append(feature[: end - ref["start"]])
        if need_labels:
            labels[start : start + n] = record["input_ids"][1:]
            if not dummy:
                mask[start : start + n] = record["loss_mask"][1:].bool()
        pos = record.get("position_ids")
        positions[:, start : start + n] = pos[1:, :-1] if pos is not None else torch.arange(n).expand(3, -1)
        boundaries.append(start + reserved)

    if boundaries[-1] < capacity:
        boundaries.append(capacity)

    for start, end in zip(boundaries, boundaries[1:]):
        assert (end - start) % (2 * cp) == 0, (start, end, cp)
        block = (end - start) // (2 * cp)
        selects.extend(
            (
                torch.arange(start + cp_rank * block, start + (cp_rank + 1) * block),
                torch.arange(end - (cp_rank + 1) * block, end - cp_rank * block),
            )
        )
    select = torch.cat(selects)
    assert len(select) == capacity // cp

    local_features = None
    where = None
    if need_inputs:
        lookup = torch.full((capacity,), -1, dtype=torch.long)
        if features:
            fs = torch.cat(features)
            lookup[torch.cat(feature_positions)] = torch.arange(len(fs))
            local_lookup = lookup[select]
            where = torch.where(local_lookup >= 0)[0]
            local_features = fs[local_lookup[where]].contiguous()
        else:
            where = torch.empty(0, dtype=torch.long)

    cu = torch.tensor(boundaries, dtype=torch.int32)
    maximum = max(b - a for a, b in zip(boundaries, boundaries[1:]))
    out_ids = ids[select][None].contiguous() if need_inputs else None
    out_labels = labels[select][None].contiguous() if need_labels else None
    out_positions = positions[:, select][:, None].contiguous()
    out_mask = mask[select][None].contiguous() if need_labels else None

    if pin:
        out_positions = out_positions.pin_memory()
        cu = cu.pin_memory()
        if out_ids is not None:
            out_ids = out_ids.pin_memory()
        if where is not None:
            where = where.pin_memory()
        if local_features is not None:
            local_features = local_features.pin_memory()
        if out_labels is not None:
            out_labels = out_labels.pin_memory()
        if out_mask is not None:
            out_mask = out_mask.pin_memory()

    return {
        "ids": out_ids,
        "labels": out_labels,
        "positions": out_positions,
        "feature_indices": where,
        "features": local_features,
        "cu": cu,
        "maximum": maximum,
        "mask": out_mask,
    }


def _to_device(cpu_item: dict, device: str = "cuda"):
    non_blocking = device != "cpu"
    cu = cpu_item["cu"].to(device, non_blocking=non_blocking)
    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        max_seqlen_q=cpu_item["maximum"],
        max_seqlen_kv=cpu_item["maximum"],
    )
    batch = {
        "ids": cpu_item["ids"].to(device, non_blocking=non_blocking) if cpu_item["ids"] is not None else None,
        "labels": cpu_item["labels"].to(device, non_blocking=non_blocking) if cpu_item["labels"] is not None else None,
        "positions": cpu_item["positions"].to(device, non_blocking=non_blocking),
        "feature_indices": (
            cpu_item["feature_indices"].to(device, non_blocking=non_blocking)
            if cpu_item["feature_indices"] is not None
            else None
        ),
        "features": (
            cpu_item["features"].to(device, non_blocking=non_blocking) if cpu_item["features"] is not None else None
        ),
        "packed": packed,
    }
    mask = cpu_item["mask"].to(device, non_blocking=non_blocking) if cpu_item["mask"] is not None else None
    return batch, mask


class SharedPackPrefetcher:
    """Single-rank bounded CPU prefetcher shared across all VPP chunks on that rank."""

    def __init__(self, counters: dict, vp_size: int = 1, *, device: str = "cuda"):
        self.counters = counters
        self.vp_size = max(1, int(vp_size))
        self.device = device
        self.data_root = get_data_root()
        self.directory = Path(os.environ["SFT_PACK_DIR"])
        report = json.loads((self.directory / "packing_report.json").read_text())
        assert hashlib.sha256((self.directory / "packs.jsonl").read_bytes()).hexdigest() == report["packs_sha256"]

        self.packs = [json.loads(x) for x in (self.directory / "packs.jsonl").read_text().splitlines() if x.strip()]
        self.rows = [json.loads(x) for x in (self.directory / "source_rows.jsonl").read_text().splitlines() if x.strip()]
        n_epochs = int(report.get("epochs", len(report.get("epoch_files", [])) or 3))
        self.raw_orders = [
            json.loads((self.directory / f"epoch_{i}.json").read_text())["batches"] for i in range(1, n_epochs + 1)
        ]

        self.capacity = int(os.environ.get("SFT_PACK_CAPACITY", str(report.get("pack_capacity", 262144))))
        self.align = int(report.get("segment_alignment", 16))
        self.dp = ps.get_data_parallel_world_size()
        self.dp_rank = ps.get_data_parallel_rank()
        self.cp = ps.get_context_parallel_world_size()
        self.cp_rank = ps.get_context_parallel_rank()
        self.pp_size = ps.get_pipeline_model_parallel_world_size()
        self.pp_rank = ps.get_pipeline_model_parallel_rank()
        self.gbs = get_run_config().train.global_batch_size
        assert self.gbs % self.dp == 0, f"GBS={self.gbs} must be divisible by DP={self.dp}"
        self.microbatches_per_step = self.gbs // self.dp
        self.need_inputs = self.pp_rank == 0
        self.need_labels = self.pp_rank == self.pp_size - 1
        self.start_step = get_train_state().iteration

        contract_path = self.data_root / "vision_contract.json"
        self.contract = json.loads(contract_path.read_text()) if contract_path.exists() else None
        text_rows = [r for r in self.rows if not r.get("multimodal")]
        self.dummy = min(text_rows or self.rows, key=lambda r: r["tokens"])

        self.pack_costs = [pack_l2_cost(p) for p in self.packs]
        self.enable_dp_balance = os.environ.get("SFT_DP_BALANCE", "1") == "1"
        self.balanced_schedule = []
        multiset_hasher = hashlib.sha256()
        expected_packs = int(report["padded_packs_per_epoch"])
        assert expected_packs % self.gbs == 0, f"{expected_packs} packs/epoch not divisible by GBS={self.gbs}"

        for ep in range(n_epochs):
            flat_ep = [pid for batch in self.raw_orders[ep] for pid in batch]
            assert len(flat_ep) == expected_packs, (len(flat_ep), expected_packs)
            n_ep_steps = len(flat_ep) // self.gbs
            for st in range(n_ep_steps):
                raw_batch = flat_ep[st * self.gbs : (st + 1) * self.gbs]
                if self.enable_dp_balance:
                    per_dp = balance_batch_packs(raw_batch, self.pack_costs, self.dp)
                else:
                    per_dp = tuple(
                        [raw_batch[m * self.dp + r] for m in range(self.microbatches_per_step)]
                        for r in range(self.dp)
                    )
                flat_orig = sorted(-1 if x is None else x for x in raw_batch)
                flat_new = sorted(-1 if x is None else x for g in per_dp for x in g)
                assert flat_orig == flat_new
                multiset_hasher.update(json.dumps(flat_new).encode())
                self.balanced_schedule.append(per_dp)

        self.steps = expected_packs // self.gbs
        self.total_steps = n_epochs * self.steps
        self.multiset_sha256 = multiset_hasher.hexdigest()

        self.prefetch_depth = int(os.environ.get("SFT_PREFETCH_DEPTH", "4"))
        self.pin_memory = (
            (device != "cpu") and torch.cuda.is_available() and (os.environ.get("SFT_PIN_MEMORY", "1") == "1")
        )
        self._stop = threading.Event()
        self._queue = queue.Queue(maxsize=max(1, self.prefetch_depth)) if self.prefetch_depth > 0 else None
        self._thread = None
        self._gpu_cache: dict = {}
        self._lock = threading.Lock()
        self._prod_step = self.start_step
        self._prod_micro = 0
        if self._queue is not None:
            self._thread = threading.Thread(target=self._worker, name=f"sft-prefetch-r{self.dp_rank}", daemon=True)
            self._thread.start()

    @lru_cache(maxsize=256)
    def feature(self, key: str) -> torch.Tensor:
        f = torch.load(self.data_root / "vision_features" / f"{key}.pt", map_location="cpu", weights_only=True)
        if self.contract is not None:
            assert f["weights_sha256"] == self.contract["weights_sha256"]
        assert f["pixel_key"] == key
        return f["image_embeds"]

    def load_row(self, row: dict) -> dict:
        if (not self.need_inputs) and (not self.need_labels) and (not row.get("multimodal")):
            return {"num_tokens": row["tokens"], "position_ids": None}
        x = torch.load(self.data_root / row["file"], map_location="cpu", weights_only=True)
        assert len(x["input_ids"]) == row["tokens"]
        x["num_tokens"] = row["tokens"]
        if self.need_inputs and x.get("vision_refs"):
            x["resolved_features"] = [(r, self.feature(r["key"])) for r in x["vision_refs"]]
        else:
            x["resolved_features"] = []
        return x

    def _build_cpu_item(self, step: int, micro: int):
        assert step < self.total_steps, (step, self.total_steps)
        pack_id = self.balanced_schedule[step][self.dp_rank][micro]
        if pack_id is None:
            aligned = ((self.dummy["tokens"] + self.align - 1) // self.align) * self.align
            segments = [(self.load_row(self.dummy), aligned, True)]
        else:
            segments = [
                (self.load_row(self.rows[s["row_index"]]), s["aligned_tokens"], False)
                for s in self.packs[pack_id]["segments"]
            ]
        cpu_item = collate_cpu(
            segments,
            self.capacity,
            self.cp,
            self.cp_rank,
            need_inputs=self.need_inputs,
            need_labels=self.need_labels,
            pin=self.pin_memory,
        )
        tokens = sum(rec["num_tokens"] for rec, _, dummy in segments if not dummy)
        samples = sum(not dummy for _, _, dummy in segments)
        return (step, micro, cpu_item, tokens, samples)

    def _worker(self) -> None:
        try:
            while not self._stop.is_set():
                if self._prod_step >= self.total_steps:
                    self._queue.put(None)
                    return
                item = self._build_cpu_item(self._prod_step, self._prod_micro)
                self._prod_micro += 1
                if self._prod_micro == self.microbatches_per_step:
                    self._prod_micro = 0
                    self._prod_step += 1
                while not self._stop.is_set():
                    try:
                        self._queue.put(item, timeout=0.5)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            self._queue.put(exc)

    def _pop_next_cpu(self, expect_step: int, expect_micro: int):
        if self._queue is None:
            return self._build_cpu_item(expect_step, expect_micro)
        item = self._queue.get()
        if isinstance(item, BaseException):
            raise item
        if item is None:
            raise StopIteration
        step, micro, cpu_item, tokens, samples = item
        assert (step, micro) == (expect_step, expect_micro), ((step, micro), (expect_step, expect_micro))
        return item

    def next_for_stage(self, vp_stage: int, step: int, micro: int):
        t0 = time.perf_counter()
        key = (step, micro)
        with self._lock:
            entry = self._gpu_cache.get(key)
            if entry is None:
                _, _, cpu_item, tokens, samples = self._pop_next_cpu(step, micro)
                batch, mask = _to_device(cpu_item, self.device)
                entry = {
                    "batch": batch,
                    "mask": mask,
                    "tokens": tokens,
                    "samples": samples,
                    "remaining": self.vp_size,
                    "counted": False,
                }
                if self.vp_size > 1:
                    self._gpu_cache[key] = entry
            if not entry["counted"]:
                self.counters["tokens"] += entry["tokens"]
                self.counters["samples"] += entry["samples"]
                entry["counted"] = True
            entry["remaining"] -= 1
            if entry["remaining"] <= 0 and key in self._gpu_cache:
                del self._gpu_cache[key]
        self.counters["wait"] += time.perf_counter() - t0
        return entry["batch"], entry["mask"]

    def close(self) -> None:
        self._stop.set()
        if self._queue is not None:
            try:
                while True:
                    self._queue.get_nowait()
            except queue.Empty:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)


_ACTIVE_PREFETCHER: SharedPackPrefetcher | None = None


def get_active_prefetcher() -> SharedPackPrefetcher | None:
    return _ACTIVE_PREFETCHER


def get_vpp_chunk_iterator(counters: dict, vp_stage: int = 0, vp_size: int = 1):
    global _ACTIVE_PREFETCHER
    if _ACTIVE_PREFETCHER is None:
        _ACTIVE_PREFETCHER = SharedPackPrefetcher(counters, vp_size=vp_size)
    pref = _ACTIVE_PREFETCHER

    def gen():
        step = pref.start_step
        while step < pref.total_steps:
            for micro in range(pref.microbatches_per_step):
                yield pref.next_for_stage(vp_stage, step, micro)
            step += 1

    return gen()
