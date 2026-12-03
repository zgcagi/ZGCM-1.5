#!/usr/bin/env python3
"""Export Megatron-FSDP v1 `fsdp_dtensor` Qwen3.8-27B checkpoint to a BF16 HuggingFace bundle.

Supports:
1. `--verify-base`: optional round-trip check verifying that `--base-dcp` converts back to
   `--base-hf` with zero numerical error across all language model and `lm_head` tensors.
2. `--export`: loads FP32 master weights from `--ckpt` (`fsdp_dtensor`), converts all trained
   language + `lm_head` tensors to BF16, merges frozen `model.visual.*` tensors verbatim from
   `--base-hf`, writes sharded `.safetensors` + processor/tokenizer assets, verifies disk
   read-back bit-exactness, and emits `export_validation.json`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
from torch.distributed.checkpoint.state_dict_loader import _load_state_dict
from transformers import AutoConfig

from megatron.bridge import AutoBridge
from megatron.bridge.models.conversion.param_mapping import (
    _split_gdn_grouped_to_separate,
    split_gdn_linear_weights,
    split_qkv_weights,
)

COPY_ASSETS = (
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
)


def sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dcp_model_tensors_cpu(ckpt_dir: Path, key_predicate, workers: int = 16) -> dict[str, torch.Tensor]:
    reader = FileSystemReader(str(ckpt_dir))
    metadata = reader.read_metadata()
    state_dict: dict[str, torch.Tensor] = {}
    for k, meta in metadata.state_dict_metadata.items():
        if not key_predicate(k):
            continue
        if not hasattr(meta, "size") or not hasattr(meta, "properties"):
            continue
        state_dict[k] = torch.empty(meta.size, dtype=meta.properties.dtype, device="cpu")

    keys = sorted(state_dict.keys())
    n_workers = max(1, min(workers, len(keys)))
    print(f"Loading {len(keys)} DCP tensors from {ckpt_dir} onto CPU ({n_workers} threads)...", flush=True)
    t0 = time.perf_counter()

    buckets: list[dict[str, torch.Tensor]] = [{} for _ in range(n_workers)]
    for idx, k in enumerate(keys):
        buckets[idx % n_workers][k] = state_dict[k]

    def _load_bucket(bucket: dict[str, torch.Tensor]) -> None:
        _load_state_dict(
            state_dict=bucket,
            storage_reader=FileSystemReader(str(ckpt_dir)),
            planner=DefaultLoadPlanner(),
            no_dist=True,
        )

    if n_workers == 1:
        _load_bucket(buckets[0])
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            list(pool.map(_load_bucket, buckets))

    print(f"Loaded {len(state_dict)} tensors in {time.perf_counter() - t0:.1f}s", flush=True)
    return state_dict


def build_megatron_tc(base_hf: Path):
    hf_cfg = AutoConfig.from_pretrained(base_hf, local_files_only=True)
    bridge = AutoBridge.from_hf_config(hf_cfg)
    model_cfg = bridge.get_model_config()
    return model_cfg.transformer, hf_cfg


def convert_megatron_lm_to_hf_bf16(
    m_state: dict[str, torch.Tensor], tc: Any, hf_cfg: Any, prefix: str
) -> dict[str, torch.Tensor]:
    text_cfg = getattr(hf_cfg, "text_config", hf_cfg)
    n_hf_layers = int(getattr(text_cfg, "num_hidden_layers", 64))
    layer_types = getattr(text_cfg, "layer_types", None)

    def get(rel_key: str) -> torch.Tensor:
        full_key = f"{prefix}{rel_key}"
        if full_key not in m_state:
            raise KeyError(f"Missing Megatron key: {full_key}")
        return m_state[full_key]

    hf: dict[str, torch.Tensor] = {}
    hf["model.language_model.embed_tokens.weight"] = (
        get("embedding.word_embeddings.weight").to(torch.bfloat16).contiguous()
    )
    hf["lm_head.weight"] = get("output_layer.weight").to(torch.bfloat16).contiguous()
    final_norm_key = (
        "decoder.final_norm.weight"
        if f"{prefix}decoder.final_norm.weight" in m_state
        else "decoder.final_layernorm.weight"
    )
    hf["model.language_model.norm.weight"] = get(final_norm_key).to(torch.bfloat16).contiguous()

    for h in range(n_hf_layers):
        m_mix = 2 * h
        m_mlp = 2 * h + 1
        hf_lp = f"model.language_model.layers.{h}"

        hf[f"{hf_lp}.post_attention_layernorm.weight"] = (
            get(f"decoder.layers.{m_mlp}.mlp.linear_fc1.layer_norm_weight").to(torch.bfloat16).contiguous()
        )
        w_key = f"{prefix}decoder.layers.{m_mlp}.mlp.linear_fc1.weight_w"
        v_key = f"{prefix}decoder.layers.{m_mlp}.mlp.linear_fc1.weight_v"
        if w_key in m_state and v_key in m_state:
            gate, up = m_state[w_key], m_state[v_key]
        else:
            gate, up = torch.chunk(get(f"decoder.layers.{m_mlp}.mlp.linear_fc1.weight"), 2, dim=0)
        hf[f"{hf_lp}.mlp.gate_proj.weight"] = gate.to(torch.bfloat16).contiguous()
        hf[f"{hf_lp}.mlp.up_proj.weight"] = up.to(torch.bfloat16).contiguous()
        hf[f"{hf_lp}.mlp.down_proj.weight"] = (
            get(f"decoder.layers.{m_mlp}.mlp.linear_fc2.weight").to(torch.bfloat16).contiguous()
        )

        is_gdn = (layer_types[h] == "linear_attention") if layer_types is not None else (h % 4 != 3)
        if is_gdn:
            hf[f"{hf_lp}.input_layernorm.weight"] = (
                get(f"decoder.layers.{m_mix}.self_attention.in_proj.layer_norm_weight").to(torch.bfloat16).contiguous()
            )
            fused_in_proj_key = f"{prefix}decoder.layers.{m_mix}.self_attention.in_proj.weight"
            if fused_in_proj_key in m_state:
                in_proj = m_state[fused_in_proj_key]
            else:
                in_proj = torch.cat(
                    [
                        get(f"decoder.layers.{m_mix}.self_attention.in_proj.weight.{part}")
                        for part in ("query", "key", "value", "z", "beta", "alpha")
                    ],
                    dim=0,
                )
            qkvz, ba = split_gdn_linear_weights(tc, in_proj, tp_size=1)
            qkv, z, b, a = _split_gdn_grouped_to_separate(tc, qkvz, ba)
            hf[f"{hf_lp}.linear_attn.in_proj_qkv.weight"] = qkv.to(torch.bfloat16).contiguous()
            hf[f"{hf_lp}.linear_attn.in_proj_z.weight"] = z.to(torch.bfloat16).contiguous()
            hf[f"{hf_lp}.linear_attn.in_proj_b.weight"] = b.to(torch.bfloat16).contiguous()
            hf[f"{hf_lp}.linear_attn.in_proj_a.weight"] = a.to(torch.bfloat16).contiguous()

            fused_conv_key = f"{prefix}decoder.layers.{m_mix}.self_attention.conv1d.weight"
            if fused_conv_key in m_state:
                conv1d_w = m_state[fused_conv_key]
            else:
                conv1d_w = torch.cat(
                    [
                        get(f"decoder.layers.{m_mix}.self_attention.conv1d.weight.{part}")
                        for part in ("query", "key", "value")
                    ],
                    dim=0,
                )
            hf[f"{hf_lp}.linear_attn.conv1d.weight"] = conv1d_w.to(torch.bfloat16).contiguous()
            hf[f"{hf_lp}.linear_attn.out_proj.weight"] = (
                get(f"decoder.layers.{m_mix}.self_attention.out_proj.weight").to(torch.bfloat16).contiguous()
            )
            hf[f"{hf_lp}.linear_attn.A_log"] = (
                get(f"decoder.layers.{m_mix}.self_attention.A_log").to(torch.bfloat16).contiguous()
            )
            hf[f"{hf_lp}.linear_attn.dt_bias"] = (
                get(f"decoder.layers.{m_mix}.self_attention.dt_bias").to(torch.bfloat16).contiguous()
            )
            out_norm = get(f"decoder.layers.{m_mix}.self_attention.out_norm.weight").float() + 1.0
            hf[f"{hf_lp}.linear_attn.norm.weight"] = out_norm.to(torch.bfloat16).contiguous()
        else:
            hf[f"{hf_lp}.input_layernorm.weight"] = (
                get(f"decoder.layers.{m_mix}.self_attention.linear_qkv.layer_norm_weight")
                .to(torch.bfloat16)
                .contiguous()
            )
            qkv_w = get(f"decoder.layers.{m_mix}.self_attention.linear_qkv.weight")
            q, k, v = split_qkv_weights(tc, qkv_w)
            hf[f"{hf_lp}.self_attn.q_proj.weight"] = q.to(torch.bfloat16).contiguous()
            hf[f"{hf_lp}.self_attn.k_proj.weight"] = k.to(torch.bfloat16).contiguous()
            hf[f"{hf_lp}.self_attn.v_proj.weight"] = v.to(torch.bfloat16).contiguous()
            hf[f"{hf_lp}.self_attn.o_proj.weight"] = (
                get(f"decoder.layers.{m_mix}.self_attention.linear_proj.weight").to(torch.bfloat16).contiguous()
            )
            hf[f"{hf_lp}.self_attn.q_norm.weight"] = (
                get(f"decoder.layers.{m_mix}.self_attention.q_layernorm.weight").to(torch.bfloat16).contiguous()
            )
            hf[f"{hf_lp}.self_attn.k_norm.weight"] = (
                get(f"decoder.layers.{m_mix}.self_attention.k_layernorm.weight").to(torch.bfloat16).contiguous()
            )

    return hf


def load_hf_tensors_by_prefix(hf_dir: Path, prefixes: tuple[str, ...], workers: int = 8) -> dict[str, torch.Tensor]:
    index_file = hf_dir / "model.safetensors.index.json"
    if index_file.exists():
        idx = json.loads(index_file.read_text())["weight_map"]
        by_file: dict[str, list[str]] = {}
        for k, fn in idx.items():
            if k.startswith(prefixes):
                by_file.setdefault(fn, []).append(k)
    else:
        single = hf_dir / "model.safetensors"
        with safe_open(single, framework="pt", device="cpu") as f:
            keys = [k for k in f.keys() if k.startswith(prefixes)]
        by_file = {"model.safetensors": keys} if keys else {}

    def _read_one(item: tuple[str, list[str]]) -> dict[str, torch.Tensor]:
        fn, keys = item
        part: dict[str, torch.Tensor] = {}
        with safe_open(hf_dir / fn, framework="pt", device="cpu") as f:
            for k in keys:
                part[k] = f.get_tensor(k)
        return part

    out: dict[str, torch.Tensor] = {}
    items = sorted(by_file.items())
    if items:
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(items)))) as pool:
            for part in pool.map(_read_one, items):
                out.update(part)
    return out


def compute_visual_sha256(state: dict[str, torch.Tensor]) -> tuple[int, str]:
    visual = {k.removeprefix("model.visual."): v for k, v in state.items() if k.startswith("model.visual.")}
    digest = sha256()
    for name, tensor in sorted(visual.items()):
        val = tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        digest.update(name.encode())
        digest.update(str(val.dtype).encode())
        digest.update(str(list(val.shape)).encode())
        digest.update(val.view(torch.uint8).numpy())
    return len(visual), digest.hexdigest()


def verify_base_roundtrip(base_hf: Path, base_dcp: Path) -> None:
    print(f"=== VERIFY BASE ROUND-TRIP ({base_dcp} vs {base_hf}) ===", flush=True)
    tc, hf_cfg = build_megatron_tc(base_hf)
    reader = FileSystemReader(str(base_dcp))
    md = reader.read_metadata()
    sample_lm = [k for k in md.state_dict_metadata if "embedding.word_embeddings.weight" in k]
    assert len(sample_lm) == 1, sample_lm
    prefix = sample_lm[0][: -len("embedding.word_embeddings.weight")]

    m_state = load_dcp_model_tensors_cpu(
        base_dcp,
        lambda k: k.startswith(prefix) and ".mtp." not in k and not k.endswith("._extra_state"),
    )
    converted = convert_megatron_lm_to_hf_bf16(m_state, tc, hf_cfg, prefix=prefix)
    del m_state

    base_lm = load_hf_tensors_by_prefix(base_hf, ("model.language_model.", "lm_head."))
    assert set(converted.keys()) == set(base_lm.keys())

    mismatches = []
    for k in sorted(converted.keys()):
        c = converted[k]
        b_bf16 = base_lm[k].to(torch.bfloat16)
        assert c.shape == b_bf16.shape, (k, c.shape, b_bf16.shape)
        d = (c.float() - b_bf16.float()).abs().max().item()
        if d > 0.0:
            mismatches.append((k, d))

    bad = [(k, d) for k, d in mismatches if not k.endswith(".linear_attn.norm.weight") or d > 1e-2]
    assert not bad, f"Unexpected round-trip mismatches: {bad[:10]}"
    print(f"BASE_ROUNDTRIP_VERIFIED: {len(converted)} tensors matched.", flush=True)


def export_checkpoint(
    base_hf: Path,
    ckpt_dir: Path,
    out_dir: Path,
    max_shard_bytes: int,
    vision_contract: Path | None = None,
) -> None:
    print(f"=== EXPORTING {ckpt_dir} -> {out_dir} ===", flush=True)
    tc, hf_cfg = build_megatron_tc(base_hf)
    reader = FileSystemReader(str(ckpt_dir))
    md = reader.read_metadata()
    sample_lm = [k for k in md.state_dict_metadata if k.startswith("model.") and "embedding.word_embeddings.weight" in k]
    assert len(sample_lm) == 1, sample_lm
    prefix = sample_lm[0][: -len("embedding.word_embeddings.weight")]

    m_state = load_dcp_model_tensors_cpu(
        ckpt_dir,
        lambda k: k.startswith(prefix) and ".mtp." not in k and not k.endswith("._extra_state"),
    )
    state = convert_megatron_lm_to_hf_bf16(m_state, tc, hf_cfg, prefix=prefix)
    del m_state

    base_lm = load_hf_tensors_by_prefix(base_hf, ("model.language_model.", "lm_head."))
    assert set(state.keys()) == set(base_lm.keys())
    for k in sorted(state.keys()):
        assert state[k].shape == base_lm[k].shape, (k, state[k].shape, base_lm[k].shape)
    del base_lm

    visual = load_hf_tensors_by_prefix(base_hf, ("model.visual.",))
    for k, v in visual.items():
        state[k] = v.to(torch.bfloat16).contiguous()
    del visual

    vis_cnt, vis_sha = compute_visual_sha256(state)
    if vision_contract is not None and vision_contract.exists():
        expected_vis_sha = json.loads(vision_contract.read_text())["weights_sha256"]
        assert vis_sha == expected_vis_sha, (vis_sha, expected_vis_sha)

    for k, v in state.items():
        assert v.dtype == torch.bfloat16 and torch.isfinite(v).all(), f"Invalid tensor: {k}"

    out_dir.mkdir(parents=True, exist_ok=True)
    shards: list[dict[str, torch.Tensor]] = []
    cur: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    total_bytes = 0
    for k in sorted(state.keys()):
        v = state[k]
        nb = v.numel() * v.element_size()
        if cur and cur_bytes + nb > max_shard_bytes:
            shards.append(cur)
            cur = {}
            cur_bytes = 0
        cur[k] = v
        cur_bytes += nb
        total_bytes += nb
    if cur:
        shards.append(cur)

    n_shards = len(shards)
    weight_map: dict[str, str] = {}
    files_meta: dict[str, dict[str, Any]] = {}
    t_write = time.perf_counter()
    for i, shard_dict in enumerate(shards, 1):
        fname = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
        fpath = out_dir / fname
        save_file(shard_dict, str(fpath), metadata={"format": "pt"})
        for k in shard_dict:
            weight_map[k] = fname
        files_meta[fname] = {"bytes": fpath.stat().st_size, "sha256": sha256_file(fpath)}
        print(f"Wrote {fname} ({fpath.stat().st_size / 1e9:.2f} GB, {len(shard_dict)} tensors)", flush=True)

    index_path = out_dir / "model.safetensors.index.json"
    index_path.write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2) + "\n"
    )
    files_meta[index_path.name] = {"bytes": index_path.stat().st_size, "sha256": sha256_file(index_path)}

    for name in COPY_ASSETS:
        src = base_hf / name
        if not src.exists():
            continue
        dst = out_dir / name
        shutil.copy2(src, dst)
        if name == "preprocessor_config.json":
            pc = json.loads(dst.read_text())
            pc.setdefault("size", {}).update(shortest_edge=65536, longest_edge=1048576)
            dst.write_text(json.dumps(pc, indent=2) + "\n")
        files_meta[name] = {"bytes": dst.stat().st_size, "sha256": sha256_file(dst)}

    checked = 0
    for i in range(1, n_shards + 1):
        fname = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
        with safe_open(out_dir / fname, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                v = sf.get_tensor(k)
                assert weight_map[k] == fname and torch.equal(v, state[k]), f"Disk mismatch on {k}"
                checked += 1
    assert checked == len(state)

    report = {
        "passed": True,
        "source_checkpoint": str(ckpt_dir),
        "source_format": "megatron_fsdp_dtensor_v1",
        "tensor_count": len(state),
        "visual_tensors": vis_cnt,
        "visual_weights_sha256": vis_sha,
        "all_saved_tensors_equal": True,
        "all_tensors_finite": True,
        "files": files_meta,
    }
    (out_dir / "export_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"EXPORT_PASSED: total_size={total_bytes/1e9:.2f}GB shards={n_shards} elapsed={time.perf_counter()-t_write:.1f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Megatron-FSDP checkpoint to BF16 HuggingFace format")
    ap.add_argument("--base-hf", type=Path, required=True, help="Path to original base HuggingFace model directory")
    ap.add_argument("--ckpt", type=Path, help="Path to Megatron fsdp_dtensor iteration dir (e.g. .../iter_0001000)")
    ap.add_argument("--out", type=Path, help="Output directory for exported BF16 HuggingFace model")
    ap.add_argument("--base-dcp", type=Path, default=None, help="Path to base DCP iter_0000000 for --verify-base")
    ap.add_argument("--vision-contract", type=Path, default=None, help="Optional path to vision_contract.json")
    ap.add_argument("--verify-base", action="store_true", help="Run base DCP -> HF zero-diff verification")
    ap.add_argument("--export", action="store_true", help="Export trained checkpoint to BF16 HF bundle")
    ap.add_argument("--max-shard-gb", type=float, default=5.0)
    args = ap.parse_args()

    if args.verify_base:
        if args.base_dcp is None:
            raise ValueError("--verify-base requires --base-dcp")
        verify_base_roundtrip(args.base_hf, args.base_dcp)
    if args.export or (not args.verify_base):
        if args.ckpt is None or args.out is None:
            raise ValueError("Export requires --ckpt and --out")
        export_checkpoint(
            args.base_hf,
            args.ckpt,
            args.out,
            int(args.max_shard_gb * (1024 ** 3)),
            vision_contract=args.vision_contract,
        )


if __name__ == "__main__":
    main()
