"""Run the frozen teacher once over the packed data and cache its top-k.

Per split, in `cfg.cache_dir`:
    {split}_topk_ids.npy   int32   [N, L, K]
    {split}_topk_logp.npy  float16 [N, L, K]   log-probs over the full vocab (T=1)
    {split}_progress.json  sequences done (resume point) + running teacher NLL
    manifest.json          what produced the cache

Disk: L*K*6 bytes per sequence, e.g. 1024 x 64 x 6 = 384 KB -> 500k tokens ~ 190 MB.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .config import Config
from .utils import free_memory, gpu_mem, load_json, log, save_json


@torch.no_grad()
def teacher_topk(model, input_ids: torch.Tensor, k: int, chunk: int,
                 return_nll: bool = False,
                 target_mask: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
    """Top-k ids and full-vocab log-probs for every position.

    The lm_head is applied `chunk` positions at a time so the full
    [B, L, 151936] logits tensor never has to exist.
    """
    from .models import body_and_head

    body, head = body_and_head(model)
    h = body(input_ids=input_ids).last_hidden_state              # [B, L, H]
    B, L, _ = h.shape
    chunk = chunk or L
    ids_out = torch.empty(B, L, k, dtype=torch.int32, device=h.device)
    lp_out = torch.empty(B, L, k, dtype=torch.float16, device=h.device)
    nll_sum, n_tok, bad = 0.0, 0, 0
    for s in range(0, L, chunk):
        e = min(L, s + chunk)
        logits = head(h[:, s:e]).float()
        if not torch.isfinite(logits).all():
            bad += int((~torch.isfinite(logits)).any(-1).sum())
            logits = torch.nan_to_num(logits, nan=0.0, posinf=1e4, neginf=-1e4)
        logp = F.log_softmax(logits, dim=-1)
        v, i = logp.topk(k, dim=-1)
        ids_out[:, s:e] = i.to(device=h.device, dtype=torch.int32)
        lp_out[:, s:e] = v.to(device=h.device, dtype=torch.float16)
        if return_nll:
            ee = min(e, L - 1)                                    # position t predicts t+1
            if ee > s:
                tgt = input_ids[:, s + 1:ee + 1].to(logp.device)
                nll = -logp[:, : ee - s].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                if target_mask is not None:
                    m = target_mask[:, s + 1:ee + 1].to(nll.device, nll.dtype)
                    nll_sum += float((nll * m).sum())
                    n_tok += int(m.sum())
                else:
                    nll_sum += float(nll.sum())
                    n_tok += tgt.numel()
        del logits, logp
    stats = {"nll_sum": nll_sum, "n_tok": n_tok, "nonfinite_positions": bad}
    return ids_out, lp_out, stats


def _manifest(cfg: Config) -> Dict:
    from .models import teacher_source
    return {
        "teacher_id": cfg.model.teacher_id,
        "teacher_revision": cfg.model.teacher_revision,
        "teacher_path": teacher_source(cfg)[0],      # informational only; not compared
        "teacher_quant": cfg.to_dict()["model"]["teacher_quant"],
        "top_k": cfg.cache.top_k,
        "data_fingerprint": cfg.data_fingerprint(),
    }


_MANIFEST_KEYS = ("teacher_id", "teacher_revision", "teacher_quant", "top_k", "data_fingerprint")


def _same_settings(old: Dict, new: Dict) -> bool:
    """Compare what produced the cache, not where the teacher weights sit on disk
    (Hub, bf16 copy or quantized copy). Keys missing from an older manifest are skipped."""
    return all(old[k] == new[k] for k in _MANIFEST_KEYS if k in old and k in new)


def build_cache(cfg: Config, tracker=None, teacher=None) -> Path:
    from .data import load_meta
    from .models import load_teacher

    meta = load_meta(cfg)
    out = cfg.cache_dir
    out.mkdir(parents=True, exist_ok=True)
    man_path = out / "manifest.json"
    man = _manifest(cfg)
    old = load_json(man_path)
    if old is not None and not _same_settings(old, man) and not cfg.overwrite:
        raise RuntimeError(f"cache at {out} was made with different settings:\n{old}\nvs\n{man}\n"
                           "set overwrite=True to rebuild")
    save_json(man, man_path)

    pending = [s for s in cfg.cache.splits if not _split_done(out, s, meta) or cfg.overwrite]
    if not pending:
        log.info("teacher cache complete at %s", out)
        return out

    own_teacher = teacher is None
    if own_teacher:
        teacher = load_teacher(cfg)
    dev = next(teacher.parameters()).device
    K, L, bs = cfg.cache.top_k, meta["seq_len"], cfg.cache.batch_size

    for split in pending:
        ids = np.load(cfg.data_dir / f"{split}_ids.npy", mmap_mode="r")
        mpath = cfg.data_dir / f"{split}_mask.npy"
        tmask = np.load(mpath, mmap_mode="r") if mpath.exists() else None
        N = len(ids)
        ids_path, lp_path = out / f"{split}_topk_ids.npy", out / f"{split}_topk_logp.npy"
        prog_path = out / f"{split}_progress.json"
        prog = load_json(prog_path, default=None)
        fresh = cfg.overwrite or prog is None or not ids_path.exists()
        mode = "w+" if fresh else "r+"
        mm_ids = np.lib.format.open_memmap(ids_path, mode=mode, dtype=np.int32, shape=(N, L, K))
        mm_lp = np.lib.format.open_memmap(lp_path, mode=mode, dtype=np.float16, shape=(N, L, K))
        if fresh:
            prog = {"done": 0, "nll_sum": 0.0, "n_tok": 0, "nonfinite": 0, "complete": False}
        start = prog["done"]
        log.info("teacher pass on %s: %d/%d sequences done, batch %d", split, start, N, bs)

        t0, tok_done = time.time(), 0
        for b in range(start, N, bs):
            e = min(N, b + bs)
            x = torch.from_numpy(ids[b:e].astype(np.int64)).to(dev)
            tm = torch.from_numpy(np.array(tmask[b:e])) if tmask is not None else None
            ti, tl, st = teacher_topk(teacher, x, K, cfg.cache.logits_chunk, return_nll=True, target_mask=tm)
            mm_ids[b:e] = ti.cpu().numpy()
            mm_lp[b:e] = tl.cpu().numpy()
            prog["done"] = e
            prog["nll_sum"] += st["nll_sum"]
            prog["n_tok"] += st["n_tok"]
            prog["nonfinite"] += st["nonfinite_positions"]
            tok_done += x.numel()
            if st["nonfinite_positions"]:
                log.warning("teacher produced non-finite logits at %d positions (batch %d). "
                            "On T4/fp16 this is overflow: use a bf16 GPU (L4/A100) or "
                            "teacher_quant.compute_dtype='fp32'.", st["nonfinite_positions"], b)
            if (b // bs) % 10 == 0 or e == N:
                mm_ids.flush(); mm_lp.flush()
                save_json(prog, prog_path)
                tps = tok_done / max(time.time() - t0, 1e-6)
                nll = prog["nll_sum"] / max(prog["n_tok"], 1)
                log.info("  %s %d/%d | %.0f tok/s | teacher nll %.4f ppl %.2f",
                         split, e, N, tps, nll, float(np.exp(nll)))
                if tracker is not None:
                    tracker.log({"cache/step": e, f"cache/{split}_tok_per_s": tps,
                                 f"cache/{split}_teacher_nll": nll, **gpu_mem()})
        prog["complete"] = True
        mm_ids.flush(); mm_lp.flush()
        del mm_ids, mm_lp
        save_json(prog, prog_path)
        nll = prog["nll_sum"] / max(prog["n_tok"], 1)
        log.info("%s cache done | teacher ppl %.3f", split, float(np.exp(nll)))
        if tracker is not None:
            tracker.summary({f"teacher/{split}_nll": nll, f"teacher/{split}_ppl": float(np.exp(nll))})

    if own_teacher:
        del teacher
        free_memory()
    verify_cache(cfg)
    return out


def _split_done(out: Path, split: str, meta: Dict) -> bool:
    p = load_json(out / f"{split}_progress.json")
    return bool(p and p.get("complete") and p.get("done") == meta[f"n_{split}"])


def verify_cache(cfg: Config, n_check: int = 4) -> Dict:
    """Shapes line up with the token data and ids are inside the vocabulary."""
    from .data import load_meta
    meta = load_meta(cfg)
    report = {}
    for split in cfg.cache.splits:
        ids = np.load(cfg.data_dir / f"{split}_ids.npy", mmap_mode="r")
        ti = np.load(cfg.cache_dir / f"{split}_topk_ids.npy", mmap_mode="r")
        tl = np.load(cfg.cache_dir / f"{split}_topk_logp.npy", mmap_mode="r")
        assert ti.shape[:2] == ids.shape == tl.shape[:2], (ti.shape, ids.shape, tl.shape)
        assert ti.shape[2] == cfg.cache.top_k
        if len(ti) == 0:
            report[split] = {"shape": list(ti.shape)}
            continue
        sl = slice(0, min(n_check, len(ti)))
        assert int(ti[sl].max()) < 151_936 and int(ti[sl].min()) >= 0
        lp = tl[sl].astype(np.float32)
        assert np.all(lp <= 1e-3), "log-probs must be <= 0"
        mass = np.exp(lp).sum(-1)
        report[split] = {"shape": list(ti.shape), "topk_mass_mean": float(mass.mean()),
                         "topk_mass_min": float(mass.min())}
    log.info("cache verified: %s", report)
    return report


# --------------------------------------------------------------------------- #
class PackedDataset(torch.utils.data.Dataset):
    """Token sequences, optionally with the cached teacher top-k."""

    def __init__(self, cfg: Config, split: str, with_teacher: bool):
        d = cfg.data_dir
        self.ids = np.load(d / f"{split}_ids.npy", mmap_mode="r")
        self.slice = np.load(d / f"{split}_slice.npy", mmap_mode="r")
        mp = d / f"{split}_mask.npy"
        self.mask = np.load(mp, mmap_mode="r") if mp.exists() else None
        self.with_teacher = with_teacher
        if with_teacher:
            c = cfg.cache_dir
            self.t_ids = np.load(c / f"{split}_topk_ids.npy", mmap_mode="r")
            self.t_lp = np.load(c / f"{split}_topk_logp.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        item = {"input_ids": torch.from_numpy(self.ids[i].astype(np.int64)),
                "slice": torch.tensor(int(self.slice[i]))}
        if self.mask is not None:
            item["mask"] = torch.from_numpy(np.array(self.mask[i], dtype=np.float32))
        if self.with_teacher:
            item["t_ids"] = torch.from_numpy(self.t_ids[i].astype(np.int64))
            item["t_logp"] = torch.from_numpy(np.array(self.t_lp[i]))
        return item
