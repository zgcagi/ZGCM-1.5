#!/usr/bin/env python3
"""Offline L^2-balanced 262K window packing (`l2_balanced_lpt_best_fit`).

Reads `<data-dir>/MANIFEST.json` and `<data-dir>/all_train/train.parquet`, pads each segment slot
to `16` tokens (`2 * CP` for Ring-CP8), balances quadratic attention cost `sum(L^2)` across packs
with in-pack source deduplication, and writes `source_rows.jsonl`, `packs.jsonl`, `epoch_1..N.json`,
and `packing_report.json` into `<out-dir>`.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
from pathlib import Path
import random
import statistics

import pyarrow.parquet as pq


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build L^2-balanced 262K packs for Megatron SFT")
    parser.add_argument("--data-dir", type=Path, required=True, help="Dataset directory produced by encode_sft_data.py")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for pack schedules")
    parser.add_argument("--capacity", type=int, default=262144, help="Token capacity per packed sequence")
    parser.add_argument("--align", type=int, default=16, help="Per-segment alignment (2 * CP for Ring-CP)")
    parser.add_argument("--gbs", type=int, default=8, help="Global batch size in packs")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs to schedule")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic packing & shuffle seed")
    parser.add_argument("--dataset-name", type=str, default="zgcm_sft", help="Dataset tag recorded in report")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.data_dir / "MANIFEST.json"
    repeats_cfg = json.loads(manifest_path.read_text()).get("repeats", {}) if manifest_path.exists() else {}

    pq_path = args.data_dir / "all_train/train.parquet"
    if not pq_path.exists():
        pq_path = args.data_dir / "train.parquet"
    pq_sha = sha256_file(pq_path)
    raw_rows = pq.read_table(pq_path).to_pylist()

    capacity = int(args.capacity)
    align = int(args.align)
    gbs = int(args.gbs)
    epochs = int(args.epochs)
    seed = int(args.seed)

    source_rows = [
        {
            "row_index": idx,
            "id": r["id"],
            "file": r["file"],
            "tokens": int(r["tokens"]),
            "supervised_tokens": int(r["supervised_tokens"]),
            "benchmark": r.get("benchmark", "general"),
            "multimodal": bool(r.get("multimodal", False)),
        }
        for idx, r in enumerate(raw_rows)
    ]

    occurrences = []
    occ_id = 0
    for r in source_rows:
        if not (0 < r["tokens"] <= capacity):
            raise ValueError(f"Row {r['row_index']} ({r['id']}) has {r['tokens']} tokens outside (0, {capacity}]")
        aligned = ((r["tokens"] + align - 1) // align) * align
        if aligned > capacity:
            raise ValueError(
                f"Row {r['row_index']} ({r['tokens']} tokens) aligns to {aligned} > capacity {capacity}; "
                f"re-run encode_sft_data.py with --max-length {capacity - align}"
            )
        rep = int(repeats_cfg.get(r["benchmark"], 1))
        for k in range(rep):
            occurrences.append(
                {
                    "occurrence_id": occ_id,
                    "row_index": r["row_index"],
                    "repeat_index": k,
                    "tokens": r["tokens"],
                    "supervised_tokens": r["supervised_tokens"],
                    "aligned_tokens": aligned,
                    "benchmark": r["benchmark"],
                }
            )
            occ_id += 1

    rng = random.Random(seed)
    shuffled = list(occurrences)
    rng.shuffle(shuffled)
    shuffled.sort(key=lambda o: -o["aligned_tokens"])

    n_init = max(1, math.ceil(sum(o["aligned_tokens"] for o in shuffled) / capacity))
    packs_state = [{"used": 0, "l2": 0, "segments": [], "row_set": set()} for _ in range(n_init)]
    heap = [(0, 0, i) for i in range(n_init)]
    heapq.heapify(heap)

    for o in shuffled:
        need = o["aligned_tokens"]
        ridx = o["row_index"]
        l2_add = o["tokens"] ** 2
        skipped = []
        chosen = -1
        while heap:
            l2_cur, used_cur, idx = heapq.heappop(heap)
            pk = packs_state[idx]
            if capacity - pk["used"] >= need and ridx not in pk["row_set"]:
                chosen = idx
                break
            skipped.append((l2_cur, used_cur, idx))
        for item in skipped:
            heapq.heappush(heap, item)
        if chosen == -1:
            chosen = len(packs_state)
            packs_state.append({"used": 0, "l2": 0, "segments": [], "row_set": set()})
        pk = packs_state[chosen]
        pk["segments"].append(
            {
                "occurrence_id": o["occurrence_id"],
                "row_index": ridx,
                "repeat_index": o["repeat_index"],
                "offset": pk["used"],
                "tokens": o["tokens"],
                "aligned_tokens": need,
            }
        )
        pk["used"] += need
        pk["l2"] += l2_add
        pk["row_set"].add(ridx)
        if capacity - pk["used"] >= align:
            heapq.heappush(heap, (pk["l2"], pk["used"], chosen))

    packs_state = [pk for pk in packs_state if pk["segments"]]
    rng2 = random.Random(seed + 1)
    rng2.shuffle(packs_state)
    packs = []
    for pid, pk in enumerate(packs_state):
        segs = list(pk["segments"])
        rng2.shuffle(segs)
        off = 0
        for s in segs:
            s["offset"] = off
            off += s["aligned_tokens"]
        assert off == pk["used"] <= capacity
        packs.append({"pack_id": pid, "used": pk["used"], "segments": segs})

    pack_count = len(packs)
    pad_multiple = max(gbs, 16) if gbs <= 16 and 16 % gbs == 0 else gbs
    padded_packs_per_epoch = math.ceil(pack_count / pad_multiple) * pad_multiple
    zero_slots = padded_packs_per_epoch - pack_count
    l2_costs = [sum(s["tokens"] ** 2 for s in p["segments"]) for p in packs]
    tot_real_toks = sum(o["tokens"] for o in occurrences)
    tot_sup_toks = sum(o["supervised_tokens"] for o in occurrences)
    raw_util = tot_real_toks / (pack_count * capacity)
    aln_util = sum(p["used"] for p in packs) / (pack_count * capacity)

    (args.out_dir / "source_rows.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in source_rows) + "\n"
    )
    (args.out_dir / "packs.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in packs) + "\n"
    )
    epoch_files_meta = []
    for ep in range(1, epochs + 1):
        ep_rng = random.Random(seed + ep * 10007)
        ids = list(range(pack_count)) + [None] * zero_slots
        ep_rng.shuffle(ids)
        batches = [ids[i : i + gbs] for i in range(0, len(ids), gbs)]
        ep_path = args.out_dir / f"epoch_{ep}.json"
        ep_path.write_text(json.dumps({"epoch": ep, "global_batch_size_packs": gbs, "batches": batches}) + "\n")
        epoch_files_meta.append({"file": ep_path.name, "sha256": sha256_file(ep_path)})

    steps_per_epoch = padded_packs_per_epoch // gbs
    report = {
        "dataset": args.dataset_name,
        "packing_mode": "l2_balanced_lpt_best_fit",
        "source_parquet_sha256": pq_sha,
        "source_raw_windows": len(source_rows),
        "repeated_windows_per_epoch": len(occurrences),
        "repeats": repeats_cfg,
        "real_tokens_per_epoch": tot_real_toks,
        "supervised_tokens_per_epoch": tot_sup_toks,
        "max_source_tokens": max(r["tokens"] for r in source_rows),
        "pack_capacity": capacity,
        "segment_alignment": align,
        "seed": seed,
        "epochs": epochs,
        "pack_count": pack_count,
        "padded_packs_per_epoch": padded_packs_per_epoch,
        "zero_loss_pack_slots_per_epoch": zero_slots,
        "raw_capacity_utilization": raw_util,
        "aligned_capacity_utilization": aln_util,
        "global_batch_size_packs": gbs,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": epochs * steps_per_epoch,
        "epoch_files": epoch_files_meta,
        "packs_sha256": sha256_file(args.out_dir / "packs.jsonl"),
        "source_rows_sha256": sha256_file(args.out_dir / "source_rows.jsonl"),
    }
    (args.out_dir / "packing_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"Packed {len(occurrences)} windows -> {pack_count} packs "
        f"(padded={padded_packs_per_epoch}, steps/epoch={steps_per_epoch}, total_steps={epochs * steps_per_epoch}, "
        f"raw_util={raw_util:.4%}, mean_L2={statistics.mean(l2_costs)/1e9:.2f}G)"
    )


if __name__ == "__main__":
    main()
