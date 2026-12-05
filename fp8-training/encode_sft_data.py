#!/usr/bin/env python3
"""Encode multi-turn tool-use & multimodal SFT JSONL(.gz) trajectories into offline `.pt` windows.

Produces the standardized runtime directory consumed by `build_packs.py` and `packed_data.py`:
  <out-dir>/
    ├── MANIFEST.json                 # Dataset metadata & optional per-benchmark epoch repeats
    ├── all_train/train.parquet       # Window index (id, file, tokens, supervised_tokens, benchmark, multimodal)
    └── runtime/
        ├── records/*.pt              # {input_ids, loss_mask, position_ids (optional mRoPE), vision_refs}
        ├── vision_features/*.pt      # Deduplicated frozen BF16 image embeddings (when images exist)
        └── vision_contract.json      # SHA256 digest of base visual weights (when images exist)

Supported input JSONL / `.jsonl.gz` schemas per line:
1. Chat trajectory format:
   {
     "id": "optional_id",
     "benchmark": "optional_source_name",
     "messages": [{"role": "system"|"user"|"assistant"|"tool", "content": ..., "tool_calls": ..., "loss": true|false}, ...],
     "tools": [...],                       # optional list or JSON string
     "message_loss_weights": [0.0, 1.0],   # optional per-message supervision mask
     "chat_template_kwargs": {...}         # optional kwargs forwarded to apply_chat_template
   }
2. Pre-tokenized window format:
   {
     "id": "optional_id",
     "benchmark": "optional_source_name",
     "input_ids": [int, ...],
     "loss_ranges": [[start, end], ...]    # half-open token intervals [start, end) with loss_mask = 1
   }
"""
from __future__ import annotations

import argparse
import bisect
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import types
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

DEFAULT_MIN_PIXELS = 65536
DEFAULT_MAX_PIXELS = 1048576


def iter_jsonl(path: Path):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if line:
                yield idx, json.loads(line)


def compute_visual_sha256_from_module(visual_mod: torch.nn.Module) -> str:
    digest = sha256()
    sd = visual_mod.state_dict()
    for name in sorted(sd.keys()):
        val = sd[name].detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        digest.update(name.encode())
        digest.update(str(val.dtype).encode())
        digest.update(str(list(val.shape)).encode())
        digest.update(val.view(torch.uint8).numpy())
    return digest.hexdigest()


def normalize_messages(raw_messages: Any) -> list[dict[str, Any]]:
    messages = json.loads(raw_messages) if isinstance(raw_messages, str) else list(raw_messages)
    normed = []
    for msg in messages:
        m = dict(msg)
        if m.get("role") == "developer":
            m["role"] = "system"
        tcalls = m.get("tool_calls")
        if tcalls:
            fixed_calls = []
            for tc in tcalls:
                tc_copy = dict(tc)
                fn = tc_copy.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    fn_copy = dict(fn)
                    try:
                        parsed = json.loads(fn_copy["arguments"])
                        if isinstance(parsed, dict):
                            fn_copy["arguments"] = parsed
                    except json.JSONDecodeError:
                        pass
                    tc_copy["function"] = fn_copy
                fixed_calls.append(tc_copy)
            m["tool_calls"] = fixed_calls
        normed.append(m)
    return normed


def is_supervised_assistant_turn(msg: dict[str, Any], idx: int, weights: list[float] | None) -> bool:
    if msg.get("role") != "assistant":
        return False
    if weights is not None and idx < len(weights):
        return float(weights[idx]) > 0.0
    if "loss" in msg and msg["loss"] is not None:
        return bool(msg["loss"])
    return True


def extract_image_paths(messages: list[dict[str, Any]], asset_root: Path) -> list[Path]:
    paths: list[Path] = []
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            img_val = None
            if block.get("type") == "image":
                img_val = block.get("image")
            elif block.get("type") == "image_url":
                u = block.get("image_url")
                img_val = u.get("url") if isinstance(u, dict) else u
            if isinstance(img_val, str) and not img_val.startswith(("http://", "https://", "data:")):
                p = Path(img_val)
                paths.append(p if p.is_absolute() else (asset_root / p))
    return paths


def resolve_message_images(messages: list[dict[str, Any]], asset_root: Path) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        mc = dict(m)
        content = mc.get("content")
        if isinstance(content, list):
            blocks = []
            for b in content:
                if not isinstance(b, dict):
                    blocks.append({"type": "text", "text": str(b)})
                    continue
                bc = dict(b)
                if bc.get("type") == "image_url":
                    u = bc.pop("image_url")
                    bc["type"] = "image"
                    bc["image"] = u.get("url") if isinstance(u, dict) else u
                if bc.get("type") == "image" and isinstance(bc.get("image"), str):
                    iv = bc["image"]
                    if not iv.startswith(("http://", "https://", "data:")):
                        p = Path(iv)
                        bc["image"] = str(p if p.is_absolute() else (asset_root / p))
                blocks.append(bc)
            mc["content"] = blocks
        out.append(mc)
    return out


def encode_incremental_chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    template_kwargs: dict[str, Any],
    tokenizer: Any,
    weights: list[float] | None,
) -> tuple[list[int], list[int]]:
    """Tokenize full conversation and mark supervised assistant response spans via prefix lengths."""
    full_text = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
        **template_kwargs,
    )
    enc = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
    input_ids: list[int] = list(enc["input_ids"])
    offsets: list[tuple[int, int]] = list(enc["offset_mapping"])
    mask = [0] * len(input_ids)

    char_spans: list[tuple[int, int]] = []
    for i, msg in enumerate(messages):
        if not is_supervised_assistant_turn(msg, i, weights):
            continue
        prefix_with_prompt = tokenizer.apply_chat_template(
            messages[:i],
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            **template_kwargs,
        )
        prefix_after_turn = tokenizer.apply_chat_template(
            messages[: i + 1],
            tools=tools,
            tokenize=False,
            add_generation_prompt=False,
            **template_kwargs,
        )
        if full_text.startswith(prefix_after_turn) and prefix_after_turn.startswith(prefix_with_prompt):
            char_spans.append((len(prefix_with_prompt), len(prefix_after_turn)))

    for tok_idx, (c_start, c_end) in enumerate(offsets):
        if c_end <= c_start:
            continue
        for s_lo, s_hi in char_spans:
            if c_start >= s_lo and c_end <= s_hi:
                mask[tok_idx] = 1
                break
    return input_ids, mask


def split_into_windows(
    ids: torch.Tensor,
    mask: torch.Tensor,
    refs: list[dict[str, Any]],
    max_length: int,
    overlap: int,
    im_start_id: int | None,
) -> list[tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]]:
    n = len(ids)
    if n <= max_length:
        return [(ids, mask, refs)]

    points = torch.nonzero(ids.eq(im_start_id)).flatten().tolist() if im_start_id is not None else []
    first_sup = int(torch.nonzero(mask).flatten()[0])
    prefix_cap = min(first_sup, 32768)

    def safe_left(pos: int) -> int:
        for r in refs:
            if r["block_start"] < pos < r["block_end"]:
                return r["block_start"]
        return pos

    prefix_cap = safe_left(prefix_cap)
    covered = 0
    windows = []
    while covered < n:
        if covered == 0:
            start, prefix = 0, 0
        else:
            lower = max(prefix_cap, covered - overlap)
            k = bisect.bisect_left(points, lower)
            start = points[k] if k < len(points) and points[k] < covered else lower
            start = safe_left(start)
            prefix = prefix_cap
        limit = safe_left(min(n, start + max_length - prefix))
        if limit == n:
            end = n
        else:
            k = bisect.bisect_right(points, limit) - 1
            end = points[k] if k >= 0 and points[k] > covered else limit
        assert end > covered, (start, covered, end, n)

        submask = mask[start:end].clone()
        submask[: max(0, covered - start)] = 0
        win_ids = torch.cat([ids[:prefix], ids[start:end]]) if prefix else ids[start:end]
        win_mask = torch.cat([torch.zeros(prefix, dtype=mask.dtype), submask]) if prefix else submask
        if win_mask.any():
            win_refs = []
            ranges = ([(0, prefix, 0)] if prefix else []) + [(start, end, prefix)]
            for lo, hi, off in ranges:
                for ref in refs:
                    if lo <= ref["block_start"] and ref["block_end"] <= hi:
                        win_refs.append(
                            {
                                "key": ref["key"],
                                "grid": ref["grid"],
                                "start": off + ref["start"] - lo,
                                "end": off + ref["end"] - lo,
                            }
                        )
            windows.append((win_ids, win_mask, win_refs))
        covered = end
    return windows


class VisionFeatureExtractor:
    """Lazy loader for base model's frozen visual tower to cache deduplicated BF16 image embeddings."""

    def __init__(self, hf_model: str, device: str, out_runtime: Path):
        self.hf_model = hf_model
        self.device = device
        self.feat_dir = out_runtime / "vision_features"
        self.contract_path = out_runtime / "vision_contract.json"
        self._visual = None
        self.weights_sha256: str | None = None

    def _ensure_loaded(self) -> None:
        if self._visual is not None:
            return
        self.feat_dir.mkdir(parents=True, exist_ok=True)
        full_model = AutoModelForImageTextToText.from_pretrained(
            self.hf_model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
        )
        visual = full_model.model.visual.eval().to(self.device)
        del full_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.weights_sha256 = compute_visual_sha256_from_module(visual)
        self.contract_path.write_text(
            json.dumps(
                {
                    "base_model": str(self.hf_model),
                    "weights_sha256": self.weights_sha256,
                    "dtype": "bfloat16",
                },
                indent=2,
            )
            + "\n"
        )
        self._visual = visual

    @torch.no_grad()
    def get_or_create(self, pixels: torch.Tensor, grid: torch.Tensor) -> str:
        self._ensure_loaded()
        pixels_bf16 = pixels.to(torch.bfloat16).contiguous()
        grid_i64 = grid.to(torch.int64).reshape(3).contiguous()
        h = sha256()
        h.update(b"qwen35-bf16-pixels-v1")
        h.update(grid_i64.cpu().numpy().tobytes())
        h.update(pixels_bf16.cpu().view(torch.uint8).numpy().tobytes())
        key = h.hexdigest()
        dst = self.feat_dir / f"{key}.pt"
        if not dst.exists():
            inp_pix = pixels_bf16.to(self.device)
            inp_grid = grid_i64.unsqueeze(0).to(self.device)
            vis_out = self._visual(inp_pix, grid_thw=inp_grid)
            embeds = vis_out.pooler_output if hasattr(vis_out, "pooler_output") else vis_out
            if isinstance(embeds, (tuple, list)):
                embeds = embeds[0]
            embeds = embeds.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            tmp = dst.with_suffix(f".tmp.{os.getpid()}")
            torch.save(
                {
                    "pixel_key": key,
                    "weights_sha256": self.weights_sha256,
                    "image_embeds": embeds,
                },
                tmp,
            )
            os.replace(tmp, dst)
        return key


def build_rope_helper(config: Any):
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

        helper = types.SimpleNamespace(config=config)
        helper.get_vision_position_ids = types.MethodType(Qwen3_5Model.get_vision_position_ids, helper)
        helper.get_rope_index = types.MethodType(Qwen3_5Model.get_rope_index, helper)
        return helper
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode SFT JSONL(.gz) records into offline .pt windows")
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Input .jsonl or .jsonl.gz files")
    parser.add_argument("--hf-model", type=str, required=True, help="Path or HF hub ID of base model / tokenizer")
    parser.add_argument("--out-dir", type=Path, required=True, help="Target dataset root directory")
    parser.add_argument("--asset-root", type=Path, default=None, help="Base directory for relative image paths")
    parser.add_argument("--benchmark", type=str, default="general", help="Default benchmark label when absent in row")
    parser.add_argument("--max-length", type=int, default=262144, help="Maximum tokens per training window")
    parser.add_argument("--overlap", type=int, default=32768, help="Masked context overlap when splitting >max-length")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--text-only", action="store_true", help="Skip processor/vision loading for pure-text corpora")
    parser.add_argument("--repeats-json", type=str, default="{}", help="Optional JSON dict of per-benchmark repeats")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    runtime_dir = out_dir / "runtime"
    records_dir = runtime_dir / "records"
    parquet_dir = out_dir / "all_train"
    records_dir.mkdir(parents=True, exist_ok=True)
    parquet_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.hf_model, trust_remote_code=True)
    processor = None
    config = None
    rope_helper = None
    if not args.text_only:
        try:
            config = AutoConfig.from_pretrained(args.hf_model, trust_remote_code=True)
            processor = AutoProcessor.from_pretrained(
                args.hf_model,
                min_pixels=DEFAULT_MIN_PIXELS,
                max_pixels=DEFAULT_MAX_PIXELS,
                trust_remote_code=True,
            )
            rope_helper = build_rope_helper(config)
        except Exception:
            processor = None

    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    if not isinstance(im_start_id, int) or im_start_id < 0:
        im_start_id = None

    vision_extractor = VisionFeatureExtractor(args.hf_model, args.device, runtime_dir)
    parquet_rows: list[dict[str, Any]] = []

    for in_path in args.input:
        asset_root = (args.asset_root or in_path.parent).resolve()
        for line_idx, row in iter_jsonl(in_path):
            rec_id = str(row.get("id", f"{in_path.stem}:{line_idx}"))
            bench = str(row.get("benchmark", args.benchmark))

            if "input_ids" in row and "loss_ranges" in row:
                ids = torch.tensor(row["input_ids"], dtype=torch.long)
                mask = torch.zeros(len(ids), dtype=torch.uint8)
                for lo, hi in row["loss_ranges"]:
                    mask[int(lo) : int(hi)] = 1
                refs: list[dict[str, Any]] = []
            else:
                messages = normalize_messages(row["messages"])
                tools = row.get("tools")
                if isinstance(tools, str) and tools.strip():
                    tools = json.loads(tools)
                tpl_kwargs = dict(row.get("chat_template_kwargs") or {})
                weights = row.get("message_loss_weights")

                orig_ids, orig_mask = encode_incremental_chat(messages, tools, tpl_kwargs, tokenizer, weights)
                img_paths = [] if args.text_only else extract_image_paths(messages, asset_root)

                if img_paths:
                    if processor is None or config is None:
                        raise RuntimeError(f"Record {rec_id} contains images, but AutoProcessor is unavailable")
                    resolved_msgs = resolve_message_images(messages, asset_root)
                    proc_out = processor.apply_chat_template(
                        resolved_msgs,
                        tools=tools,
                        add_generation_prompt=False,
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                        **tpl_kwargs,
                    )
                    ids = proc_out["input_ids"].reshape(-1).long()
                    expanded = ids.tolist()
                    image_tok = config.image_token_id
                    vs_tok = getattr(config, "vision_start_token_id", None)
                    ve_tok = getattr(config, "vision_end_token_id", None)

                    new_mask = []
                    j = 0
                    for tok, active in zip(orig_ids, orig_mask):
                        if tok == image_tok:
                            while j < len(expanded) and expanded[j] == image_tok:
                                new_mask.append(0)
                                j += 1
                        else:
                            if j < len(expanded) and expanded[j] == tok:
                                new_mask.append(active)
                                j += 1
                    if len(new_mask) != len(ids):
                        raise RuntimeError(f"Image token alignment mismatch on {rec_id}")
                    mask = torch.tensor(new_mask, dtype=torch.uint8)

                    grid = proc_out["image_grid_thw"]
                    pixels = proc_out["pixel_values"]
                    mm = proc_out["mm_token_type_ids"].reshape(-1)
                    img_mask = mm.eq(1).numpy().astype(np.int8)
                    edges = np.diff(np.r_[0, img_mask, 0])
                    starts = np.where(edges == 1)[0]
                    ends = np.where(edges == -1)[0]
                    offset = 0
                    refs = []
                    for g, a, b in zip(grid, starts, ends):
                        patches = int(g.prod())
                        key = vision_extractor.get_or_create(pixels[offset : offset + patches], g)
                        offset += patches
                        refs.append(
                            {
                                "key": key,
                                "grid": g.tolist(),
                                "start": int(a),
                                "end": int(b),
                                "block_start": int(a - 1) if a > 0 and ids[a - 1] == vs_tok else int(a),
                                "block_end": int(b + 1) if b < len(ids) and ids[b] == ve_tok else int(b),
                            }
                        )
                else:
                    ids = torch.tensor(orig_ids, dtype=torch.long)
                    mask = torch.tensor(orig_mask, dtype=torch.uint8)
                    refs = []

            if int(mask.sum()) == 0:
                continue

            windows = split_into_windows(ids, mask, refs, args.max_length, args.overlap, im_start_id)
            key_hash = sha256(rec_id.encode()).hexdigest()
            for w_idx, (w_ids, w_mask, w_refs) in enumerate(windows):
                rel_file = f"records/{key_hash}_{w_idx:03d}.pt"
                dst_pt = runtime_dir / rel_file
                payload: dict[str, Any] = {
                    "input_ids": w_ids.to(torch.int32).contiguous(),
                    "loss_mask": w_mask.to(torch.uint8).contiguous(),
                    "position_rows": 4,
                    "vision_refs": [
                        {"key": r["key"], "grid": r["grid"], "start": r["start"], "end": r["end"]} for r in w_refs
                    ],
                }
                if w_refs and rope_helper is not None:
                    mm_ids = torch.zeros_like(w_ids)
                    for r in w_refs:
                        mm_ids[r["start"] : r["end"]] = 1
                    grid_t = torch.tensor([r["grid"] for r in w_refs])
                    vis_pos, _ = rope_helper.get_rope_index(
                        w_ids.unsqueeze(0),
                        mm_ids.unsqueeze(0),
                        image_grid_thw=grid_t,
                        attention_mask=torch.ones((1, len(w_ids)), dtype=torch.long),
                    )
                    payload["position_ids"] = torch.cat(
                        [torch.arange(len(w_ids)).reshape(1, -1), vis_pos[:, 0, :]], dim=0
                    ).to(torch.int32)

                torch.save(payload, dst_pt)
                parquet_rows.append(
                    {
                        "id": f"{rec_id}::win{w_idx}",
                        "parent_id": rec_id,
                        "benchmark": bench,
                        "file": rel_file,
                        "tokens": int(len(w_ids)),
                        "supervised_tokens": int(w_mask.sum()),
                        "multimodal": bool(w_refs),
                    }
                )

    if not parquet_rows:
        raise RuntimeError("No valid supervised windows produced from input files")

    pq_path = parquet_dir / "train.parquet"
    pq.write_table(pa.Table.from_pylist(parquet_rows), pq_path, compression="zstd")

    repeats = json.loads(args.repeats_json)
    manifest = {
        "windows": len(parquet_rows),
        "total_tokens": sum(r["tokens"] for r in parquet_rows),
        "supervised_tokens": sum(r["supervised_tokens"] for r in parquet_rows),
        "multimodal_windows": sum(1 for r in parquet_rows if r["multimodal"]),
        "max_length": args.max_length,
        "repeats": repeats,
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Encoded {len(parquet_rows)} windows -> {pq_path}")


if __name__ == "__main__":
    main()
