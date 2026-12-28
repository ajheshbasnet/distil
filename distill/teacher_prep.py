"""Shrink the teacher checkpoint on disk before anything else touches it.

`farbodtavakkoli/OTel-LLM-14B-IT` is published as 13 fp32 `.bin` shards, 59 GB.
A plain `from_pretrained` downloads all 59 GB into the HF cache first. This
module instead downloads ONE shard, casts it to bf16, writes it as safetensors,
and deletes the fp32 file before taking the next one:

    peak disk  ~ 29.5 GB (bf16 copy) + 1 shard (~5 GB)
    result     ~ 29.5 GB bf16 safetensors, loadable with any quantization

The step is resumable: shards already converted are skipped.
"""
from __future__ import annotations

import gc
import json
import os
import shutil
from pathlib import Path
from typing import Optional

import torch

from .utils import disk_free_gb, log

_WEIGHT_SUFFIXES = (".bin", ".safetensors", ".pt", ".pth", ".h5", ".msgpack", ".gguf")


def shrink_teacher(repo_id: str, out_dir: str, dtype: str = "bf16",
                   revision: Optional[str] = None, token: Optional[str] = None) -> str:
    from huggingface_hub import HfApi, hf_hub_download
    from safetensors.torch import save_file

    target_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[dtype]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_download_tmp"
    tmp.mkdir(exist_ok=True)

    if (out / "model.safetensors.index.json").exists() and (out / ".shrink_done").exists():
        log.info("teacher already shrunk at %s", out)
        return str(out)

    api = HfApi(token=token)
    files = api.list_repo_files(repo_id, revision=revision)

    # 1) small files: config, tokenizer, chat template ...
    for f in files:
        if f.endswith(_WEIGHT_SUFFIXES) or f.endswith(".index.json") or f.startswith("."):
            continue
        if not (out / f).exists():
            hf_hub_download(repo_id, f, revision=revision, local_dir=str(out), token=token)

    # 2) weight shards
    index_name = next((f for f in files if f.endswith(".bin.index.json")), None) \
        or next((f for f in files if f.endswith(".safetensors.index.json")), None)
    if index_name is None:
        single = [f for f in files if f.endswith((".bin", ".safetensors"))]
        weight_map = None
        shards = single
    else:
        idx_path = hf_hub_download(repo_id, index_name, revision=revision, local_dir=str(tmp), token=token)
        weight_map = json.loads(Path(idx_path).read_text())["weight_map"]
        shards = sorted(set(weight_map.values()))

    new_map, total_bytes = {}, 0
    for i, shard in enumerate(shards, 1):
        new_name = _st_name(shard)
        dst = out / new_name
        if dst.exists():
            log.info("[%d/%d] %s already converted, skipping", i, len(shards), new_name)
            from safetensors import safe_open
            with safe_open(str(dst), framework="pt") as fh:
                for k in fh.keys():
                    new_map[k] = new_name
                    t = fh.get_slice(k)
                    total_bytes += _numel(t.get_shape()) * torch.tensor([], dtype=target_dtype).element_size()
            continue

        log.info("[%d/%d] downloading %s  (free disk %.1f GB)", i, len(shards), shard, disk_free_gb(out))
        src = hf_hub_download(repo_id, shard, revision=revision, local_dir=str(tmp), token=token)
        sd = _load_shard(src)
        conv = {}
        for k, v in sd.items():
            # .to() already makes a new tensor, so no extra copy for float weights (saves ~1 bf16
            # shard of RAM on 12 GB Colab). Non-float tensors are cloned out of the mmapped file.
            conv[k] = v.to(target_dtype).contiguous() if v.is_floating_point() else v.contiguous().clone()
            new_map[k] = new_name
            total_bytes += conv[k].numel() * conv[k].element_size()
        del sd
        gc.collect()
        part = dst.with_suffix(".safetensors.part")
        save_file(conv, str(part), metadata={"format": "pt"})
        os.replace(part, dst)
        del conv
        os.remove(src)
        log.info("[%d/%d] wrote %s (%.2f GB)", i, len(shards), new_name, dst.stat().st_size / 2**30)

    index = {"metadata": {"total_size": total_bytes}, "weight_map": new_map}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))

    cfg_path = out / "config.json"
    c = json.loads(cfg_path.read_text())
    c["torch_dtype"] = "bfloat16" if dtype == "bf16" else "float16"
    cfg_path.write_text(json.dumps(c, indent=2))

    shutil.rmtree(tmp, ignore_errors=True)
    (out / ".shrink_done").write_text("ok")
    log.info("teacher shrunk -> %s (%.1f GB)", out, total_bytes / 2**30)
    return str(out)


def _st_name(shard: str) -> str:
    name = Path(shard).name
    if name.endswith(".safetensors"):
        return name
    return name.replace("pytorch_model", "model").replace(".bin", ".safetensors")


def _load_shard(path: str):
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(path)
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=True)


def _numel(shape) -> int:
    n = 1
    for s in shape:
        n *= s
    return n
