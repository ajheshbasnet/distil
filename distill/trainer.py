"""Student training with top-k KD loss + CE loss.

loss = alpha * KD(teacher || student) + (1 - alpha) * CE(next token)

alpha = 0 gives plain continued pre-training on the same data (a baseline that
needs no teacher at all).
"""
from __future__ import annotations

import math
import shutil
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from .config import TELECOM_GROUP_PREFIX, Config
from .losses import kd_chunk
from .models import body_and_head, load_student, load_teacher, load_tokenizer
from .teacher_cache import PackedDataset, _split_done, teacher_answer_prefix, teacher_topk_aligned
from .utils import (add_file_log, describe_env, free_memory, gpu_mem, load_json, log,
                    resolve_dtype, save_json, set_seed)


# --------------------------------------------------------------------------- #
# forward + loss
# --------------------------------------------------------------------------- #
def _chunk_losses(h_c, t_ids, t_lp, labels, mask, head, loss_type, T, use_kd):
    logits = head(h_c)
    dev = logits.device                      # lm_head may sit on another GPU (device_map="auto")
    labels, mask = labels.to(dev), mask.to(dev)
    if use_kd:
        t_ids, t_lp = t_ids.to(dev), t_lp.to(dev)
    if use_kd:
        o = kd_chunk(logits, t_ids, t_lp, labels, mask, loss_type, T)
        return o["kd_sum"], o["ce_sum"], o["agree_sum"], o["acc_sum"], o["n"]
    from .losses import ce_chunk
    o = ce_chunk(logits, labels, mask)
    z = o["ce_sum"].new_zeros(())
    return z, o["ce_sum"], z, o["acc_sum"], o["n"]


def forward_losses(student, batch: Dict[str, torch.Tensor], cfg: Config,
                   teacher=None, grad: bool = True) -> Dict[str, torch.Tensor]:
    tc = cfg.train
    x = batch["input_ids"]
    use_kd = tc.alpha > 0 and ("t_ids" in batch or teacher is not None)

    if use_kd and "t_ids" not in batch:                      # online KD, on the teacher's own chat format
        m = batch["mask"].cpu().numpy() if "mask" in batch else None
        t_ids, t_lp, _ = teacher_topk_aligned(teacher, x.cpu().numpy(), m, getattr(teacher, "_kd_prefix", []),
                                              cfg.cache.top_k, cfg.cache.logits_chunk,
                                              getattr(teacher, "_kd_pad_id", 0))
        t_ids, t_lp = t_ids.long().to(x.device), t_lp.to(x.device)
    elif use_kd:
        t_ids, t_lp = batch["t_ids"], batch["t_logp"]
    else:
        t_ids = t_lp = None

    body, head = body_and_head(student)
    h = body(input_ids=x).last_hidden_state[:, :-1]          # position t predicts t+1
    labels = x[:, 1:]
    if "mask" in batch:                                       # chat mode: answer tokens only
        mask = batch["mask"][:, 1:].float()
    else:
        mask = torch.ones_like(labels, dtype=torch.float32)
    if use_kd:
        t_ids, t_lp = t_ids[:, :-1], t_lp[:, :-1]

    Lm1 = labels.shape[1]
    C = tc.loss_chunk_size or Lm1
    tot = [0.0] * 5
    for s in range(0, Lm1, C):
        e = min(Lm1, s + C)
        args = (h[:, s:e],
                t_ids[:, s:e] if use_kd else None,
                t_lp[:, s:e] if use_kd else None,
                labels[:, s:e], mask[:, s:e])
        if grad and C < Lm1:
            out = checkpoint(_chunk_losses, *args, head, tc.loss_type, tc.temperature, use_kd,
                             use_reentrant=False)
        else:
            out = _chunk_losses(*args, head, tc.loss_type, tc.temperature, use_kd)
        tot = [a + b for a, b in zip(tot, out)]

    kd_sum, ce_sum, agree_sum, acc_sum, n = tot
    n = n.clamp(min=1.0)
    kd, ce = kd_sum / n, ce_sum / n
    alpha = tc.alpha if use_kd else 0.0
    loss = alpha * kd + (1 - alpha) * ce
    return {"loss": loss, "kd": kd.detach(), "ce": ce.detach(),
            "agree": (agree_sum / n).detach(), "acc": (acc_sum / n).detach(), "n": n.detach()}


def _collate(items: List[Dict[str, torch.Tensor]], dev) -> Dict[str, torch.Tensor]:
    out = {k: torch.stack([it[k] for it in items]) for k in items[0]}
    return {k: v.to(dev, non_blocking=True) for k, v in out.items()}


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model, ds: PackedDataset, cfg: Config, slices: List[str], max_batches: int,
             teacher=None, prefix: str = "eval") -> Dict[str, float]:
    """Per-slice and overall CE / perplexity, plus KD and teacher agreement when
    teacher data is available."""
    was_training = model.training
    model.eval()
    dev = _device(model)
    amp = _autocast(cfg)
    bs = max(1, cfg.train.micro_batch_size)
    agg = defaultdict(lambda: defaultdict(float))
    slice_arr = np.asarray(ds.slice)
    per_slice_batches = max(1, max_batches // max(1, len(slices)))
    for si, name in enumerate(slices):
        idx = np.where(slice_arr == si)[0][: per_slice_batches * bs]
        for b in range(0, len(idx), bs):
            batch = _collate([ds[int(i)] for i in idx[b:b + bs]], dev)
            with amp:
                o = forward_losses(model, batch, cfg, teacher=teacher, grad=False)
            n = float(o["n"])
            for k in ("kd", "ce", "agree", "acc"):
                agg[name][k] += float(o[k]) * n
            agg[name]["n"] += n
    metrics: Dict[str, float] = {}
    tot = defaultdict(float)
    for name, d in agg.items():
        n = max(d["n"], 1.0)
        for k in ("kd", "ce", "agree", "acc"):
            metrics[f"{prefix}/{name}_{k}"] = d[k] / n
            tot[k] += d[k]
        metrics[f"{prefix}/{name}_ppl"] = math.exp(min(d["ce"] / n, 50))
        tot["n"] += d["n"]
    # all TCC slices together (tcc_3gpp, tcc_ietf, ...) as one "telecom" score
    group = [d for name, d in agg.items() if name.startswith(TELECOM_GROUP_PREFIX)]
    if group and "telecom" not in agg:
        gn = sum(d["n"] for d in group)
        if gn:
            for k in ("kd", "ce", "agree", "acc"):
                metrics[f"{prefix}/telecom_{k}"] = sum(d[k] for d in group) / gn
            metrics[f"{prefix}/telecom_ppl"] = math.exp(min(metrics[f"{prefix}/telecom_ce"], 50))
    if tot["n"]:
        for k in ("kd", "ce", "agree", "acc"):
            metrics[f"{prefix}/all_{k}"] = tot[k] / tot["n"]
        metrics[f"{prefix}/all_ppl"] = math.exp(min(tot["ce"] / tot["n"], 50))
    if was_training:
        model.train()
    return metrics


def _device(model) -> torch.device:
    return next(p for p in model.parameters()).device


def _autocast(cfg: Config):
    dt = resolve_dtype(cfg.model.student_quant.compute_dtype)
    if not torch.cuda.is_available() or dt == torch.float32:
        return nullcontext()
    return torch.autocast("cuda", dtype=dt)


# --------------------------------------------------------------------------- #
# trainer
# --------------------------------------------------------------------------- #
class Trainer:
    def __init__(self, cfg: Config, tracker=None):
        self.cfg = cfg.validate()
        self.tracker = tracker
        self.run_dir = cfg.run_dir
        self.ckpt_root = self.run_dir / "checkpoints"
        self.step = 0
        self.epoch = 0
        self.micro = 0

    # ------------------------------------------------------------------ #
    def _setup(self):
        cfg, tc = self.cfg, self.cfg.train
        from .data import load_meta
        self.meta = load_meta(cfg)
        self.slices = self.meta["slices"]
        need_teacher = tc.alpha > 0
        self.offline = need_teacher and tc.kd_mode == "offline"
        if self.offline and not _split_done(cfg.cache_dir, "train", self.meta):
            raise RuntimeError(f"no complete teacher cache at {cfg.cache_dir}; "
                               "run the teacher_cache stage first, or use kd_mode='online'")
        eval_cached = self.offline and _split_done(cfg.cache_dir, "eval", self.meta)
        self.train_ds = PackedDataset(cfg, "train", with_teacher=self.offline)
        self.eval_ds = (PackedDataset(cfg, "eval", with_teacher=eval_cached)
                        if self.meta["n_eval"] > 0 else None)

        self.teacher = None
        if need_teacher and tc.kd_mode == "online":
            self.teacher = load_teacher(cfg)
            self.teacher._kd_prefix = teacher_answer_prefix(cfg)
            self.teacher._kd_pad_id = int(self.meta.get("pad_id", self.meta.get("doc_sep_id", 0)))
        self.model = load_student(cfg, for_training=True)
        self.dev = _device(self.model)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = self._optimizer()

        mbs, ga = tc.micro_batch_size, tc.grad_accum
        self.micro_per_epoch = len(self.train_ds) // mbs
        steps_per_epoch = max(1, self.micro_per_epoch // ga)
        if self.micro_per_epoch < ga:
            log.warning("only %d micro-batches per epoch < grad_accum %d; one step per epoch "
                        "will reuse data", self.micro_per_epoch, ga)
        self.total_steps = tc.max_steps if tc.max_steps > 0 else steps_per_epoch * tc.epochs
        from transformers import get_scheduler
        self.sched = get_scheduler(tc.scheduler, self.opt,
                                   num_warmup_steps=int(tc.warmup_ratio * self.total_steps),
                                   num_training_steps=self.total_steps)
        dt = resolve_dtype(cfg.model.student_quant.compute_dtype)
        self.scaler = torch.amp.GradScaler("cuda") if (dt == torch.float16 and torch.cuda.is_available()) else None
        self.amp = _autocast(cfg)
        log.info("training: %d steps | %d seq/step | %d tokens/step | kd=%s loss=%s alpha=%.2f T=%.2f",
                 self.total_steps, mbs * ga, mbs * ga * self.meta["seq_len"],
                 "offline" if self.offline else ("online" if self.teacher else "off"),
                 tc.loss_type, tc.alpha, tc.temperature)

    def _optimizer(self):
        tc = self.cfg.train
        betas = tuple(tc.adam_betas)
        if tc.optimizer in {"adamw_8bit", "paged_adamw_8bit"}:
            import bitsandbytes as bnb
            cls = bnb.optim.PagedAdamW8bit if tc.optimizer == "paged_adamw_8bit" else bnb.optim.AdamW8bit
            return cls(self.params, lr=tc.lr, betas=betas, weight_decay=tc.weight_decay)
        return torch.optim.AdamW(self.params, lr=tc.lr, betas=betas, weight_decay=tc.weight_decay,
                                 fused=torch.cuda.is_available())

    # ------------------------------------------------------------------ #
    def _batches(self) -> Iterator[Tuple[int, int, Dict[str, torch.Tensor]]]:
        mbs = self.cfg.train.micro_batch_size
        ep, m0 = self.epoch, self.micro
        while True:
            perm = np.random.RandomState(self.cfg.seed + ep).permutation(len(self.train_ds))
            for m in range(m0, self.micro_per_epoch):
                idx = perm[m * mbs:(m + 1) * mbs]
                yield ep, m + 1, _collate([self.train_ds[int(i)] for i in idx], self.dev)
            ep, m0 = ep + 1, 0

    # ------------------------------------------------------------------ #
    def train(self) -> Path:
        cfg, tc = self.cfg, self.cfg.train
        set_seed(cfg.seed)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        add_file_log(self.run_dir / "train.log")
        cfg.save()
        save_json(describe_env(), self.run_dir / "env.json")
        self._setup()
        if tc.resume:
            self._maybe_resume()
        if self.step >= self.total_steps:
            log.info("already at step %d/%d", self.step, self.total_steps)
            return self._finish()

        if self.step == 0 and self.eval_ds is not None:
            self._eval_and_log(tag="start")

        it = self._batches()
        tok_per_step = tc.micro_batch_size * tc.grad_accum * self.meta["seq_len"]
        t_last, skipped = time.time(), 0
        run = defaultdict(float)
        self.model.train()
        while self.step < self.total_steps:
            acc = defaultdict(float)
            for _ in range(tc.grad_accum):
                self.epoch, self.micro, batch = next(it)
                with self.amp:
                    o = forward_losses(self.model, batch, cfg, teacher=self.teacher, grad=True)
                loss = o["loss"] / tc.grad_accum
                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()
                for k in ("loss", "kd", "ce", "agree", "acc"):
                    v = o[k]
                    acc[k] += float(v.detach() if torch.is_tensor(v) else v) / tc.grad_accum

            if not math.isfinite(acc["loss"]):
                skipped += 1
                log.warning("non-finite loss at step %d, skipping update (%d skipped)", self.step, skipped)
                self.opt.zero_grad(set_to_none=True)
                if self.scaler is not None:
                    # no scaler.step() ran, so update() without new_scale would assert
                    self.scaler.update(self.scaler.get_scale() / 2)
                if skipped > 20:
                    raise RuntimeError("too many non-finite losses; lower lr or use bf16")
                continue

            if self.scaler is not None:
                self.scaler.unscale_(self.opt)
            gn = torch.nn.utils.clip_grad_norm_(self.params, tc.max_grad_norm)
            if self.scaler is not None:
                self.scaler.step(self.opt)
                self.scaler.update()
            else:
                self.opt.step()
            self.sched.step()
            self.opt.zero_grad(set_to_none=True)
            self.step += 1
            for k, v in acc.items():
                run[k] += v
            run["gn"] += float(gn)
            run["n"] += 1

            if self.step % tc.log_every == 0 or self.step == self.total_steps:
                dt = time.time() - t_last
                n = run["n"]
                m = {"train/step": self.step,
                     "train/epoch": self.epoch + self.micro / max(self.micro_per_epoch, 1),
                     "train/loss": run["loss"] / n, "train/kd": run["kd"] / n, "train/ce": run["ce"] / n,
                     "train/ppl": math.exp(min(run["ce"] / n, 50)),
                     "train/teacher_agree": run["agree"] / n, "train/acc": run["acc"] / n,
                     "train/grad_norm": run["gn"] / n, "train/lr": self.sched.get_last_lr()[0],
                     "train/tok_per_s": tok_per_step * n / max(dt, 1e-6),
                     "train/tokens_seen": self.step * tok_per_step, **gpu_mem()}
                log.info("step %d/%d | loss %.4f kd %.4f ce %.4f | agree %.3f | gn %.2f | lr %.2e | %.0f tok/s",
                         self.step, self.total_steps, m["train/loss"], m["train/kd"], m["train/ce"],
                         m["train/teacher_agree"], m["train/grad_norm"], m["train/lr"], m["train/tok_per_s"])
                if self.tracker is not None:
                    self.tracker.log(m)
                run, t_last = defaultdict(float), time.time()

            if self.eval_ds is not None and tc.eval_every and self.step % tc.eval_every == 0:
                self._eval_and_log()
            if tc.save_every and self.step % tc.save_every == 0:
                self._save_checkpoint()

        if self.eval_ds is not None:
            self._eval_and_log(tag="end")
        return self._finish()

    # ------------------------------------------------------------------ #
    def _eval_and_log(self, tag: Optional[str] = None):
        m = evaluate(self.model, self.eval_ds, self.cfg, self.slices,
                     self.cfg.train.eval_max_batches, teacher=self.teacher)
        m["train/step"] = self.step
        log.info("eval%s @ %d: %s", f" ({tag})" if tag else "", self.step,
                 {k.split("/", 1)[1]: round(v, 4) for k, v in m.items()
                  if k.startswith(("eval/all", "eval/telecom_"))})
        if self.tracker is not None:
            self.tracker.log(m)
        return m

    def _save_checkpoint(self) -> Path:
        d = self.ckpt_root / f"step_{self.step:06d}"
        d.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(d, safe_serialization=True)
        torch.save(self.opt.state_dict(), d / "optimizer.pt")
        torch.save(self.sched.state_dict(), d / "scheduler.pt")
        if self.scaler is not None:
            torch.save(self.scaler.state_dict(), d / "scaler.pt")
        save_json({"step": self.step, "epoch": self.epoch, "micro": self.micro,
                   "total_steps": self.total_steps}, d / "trainer_state.json")
        log.info("checkpoint -> %s", d)
        ckpts = sorted(self.ckpt_root.glob("step_*"))
        for old in ckpts[: max(0, len(ckpts) - self.cfg.train.save_total_limit)]:
            shutil.rmtree(old, ignore_errors=True)
        return d

    def _maybe_resume(self):
        ckpts = sorted(p for p in self.ckpt_root.glob("step_*") if (p / "trainer_state.json").exists())
        if not ckpts:
            return
        d = ckpts[-1]
        st = load_json(d / "trainer_state.json")
        log.info("resuming from %s", d)
        if self.cfg.model.lora.enabled:
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            set_peft_model_state_dict(self.model, load_file(str(d / "adapter_model.safetensors")))
        else:
            from transformers.modeling_utils import load_sharded_checkpoint
            if (d / "model.safetensors").exists():
                from safetensors.torch import load_file
                self.model.load_state_dict(load_file(str(d / "model.safetensors")), strict=False)
            else:
                load_sharded_checkpoint(self.model, str(d), strict=False)
        self.opt.load_state_dict(torch.load(d / "optimizer.pt", map_location="cpu", weights_only=False))
        self.sched.load_state_dict(torch.load(d / "scheduler.pt", weights_only=False))
        if self.scaler is not None and (d / "scaler.pt").exists():
            self.scaler.load_state_dict(torch.load(d / "scaler.pt", weights_only=False))
        self.step, self.epoch, self.micro = st["step"], st["epoch"], st["micro"]

    def _finish(self) -> Path:
        final = self.run_dir / "final"
        final.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(final, safe_serialization=True)
        load_tokenizer(self.cfg.model.student_id, self.cfg.model.student_revision).save_pretrained(final)
        save_json({"step": self.step, "lora": self.cfg.model.lora.enabled,
                   "student_id": self.cfg.model.student_id,
                   "student_quant": self.cfg.to_dict()["model"]["student_quant"]},
                  final / "distill_info.json")
        log.info("final %s saved -> %s", "adapter" if self.cfg.model.lora.enabled else "model", final)
        if self.tracker is not None:
            self.tracker.artifact(final, name=f"{self.cfg.run_name}-final")
        return final

    def close(self):
        self.model = self.teacher = self.opt = self.sched = None
        free_memory()


def train(cfg: Config, tracker=None) -> Path:
    t = Trainer(cfg, tracker)
    try:
        return t.train()
    finally:
        t.close()
