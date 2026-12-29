"""Experiment tracking. wandb is optional; metrics always go to a local jsonl too.

Each stage logs under its own prefix and step key, so stages can share one run:
    cache/*  -> step key cache/step
    train/*  -> step key train/step
    eval/*   -> step key train/step (evaluations happen at training steps)
    final/*  -> no step (summary-like)
"""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import Config
from .utils import log


class Tracker:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.wcfg = cfg.wandb
        self.run = None
        self.run_dir = cfg.run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._jsonl = open(self.run_dir / "metrics.jsonl", "a", encoding="utf-8")

        if self.wcfg.enabled and self.wcfg.mode != "disabled":
            self._init_wandb()
        else:
            log.info("wandb disabled; metrics -> %s", self.run_dir / "metrics.jsonl")

    # ------------------------------------------------------------------ #
    def _init_wandb(self) -> None:
        try:
            import wandb
        except ImportError:
            log.warning("wandb not installed; continuing without it (pip install wandb)")
            return
        id_file = self.run_dir / "wandb_run_id.txt"
        run_id = id_file.read_text().strip() if id_file.exists() else None
        if run_id is None:
            run_id = uuid.uuid4().hex[:8]
            id_file.write_text(run_id)
        self.run = wandb.init(
            project=self.wcfg.project,
            entity=self.wcfg.entity,
            name=self.wcfg.run_name or self.cfg.run_name,
            group=self.wcfg.group,
            tags=self.wcfg.tags or None,
            notes=self.wcfg.notes,
            mode=self.wcfg.mode,
            config=self.cfg.to_dict(),
            dir=str(self.run_dir),
            id=run_id,
            resume="allow",
        )
        for prefix, step_key in (("cache", "cache/step"), ("train", "train/step"),
                                 ("eval", "train/step"), ("gpu", "train/step")):
            wandb.define_metric(step_key)
            wandb.define_metric(f"{prefix}/*", step_metric=step_key)
        log.info("wandb run: %s", self.run.url if hasattr(self.run, "url") else run_id)

    # ------------------------------------------------------------------ #
    @property
    def active(self) -> bool:
        return self.run is not None

    def log(self, metrics: Dict[str, Any]) -> None:
        rec = {"time": time.time(), **{k: _plain(v) for k, v in metrics.items()}}
        self._jsonl.write(json.dumps(rec) + "\n")
        self._jsonl.flush()
        if self.run is not None:
            self.run.log(metrics)

    def summary(self, metrics: Dict[str, Any]) -> None:
        self.log(metrics)
        if self.run is not None:
            for k, v in metrics.items():
                self.run.summary[k] = v

    def table(self, name: str, columns: List[str], rows: List[List[Any]]) -> None:
        path = self.run_dir / f"{name.replace('/', '_')}.json"
        path.write_text(json.dumps({"columns": columns, "rows": rows}, indent=2))
        if self.run is not None:
            import wandb
            self.run.log({name: wandb.Table(columns=columns, data=rows)})

    def artifact(self, path: Path, name: str, type_: str = "model") -> None:
        if self.run is None or not self.wcfg.log_artifacts:
            return
        import wandb
        art = wandb.Artifact(name=name, type=type_)
        if Path(path).is_dir():
            art.add_dir(str(path))
        else:
            art.add_file(str(path))
        self.run.log_artifact(art)

    def finish(self) -> None:
        try:
            self._jsonl.close()
        except Exception:
            pass
        if self.run is not None:
            self.run.finish()
            self.run = None


def _plain(v: Any) -> Any:
    try:
        import torch
        if isinstance(v, torch.Tensor):
            return v.item() if v.numel() == 1 else v.tolist()
    except ImportError:
        pass
    if hasattr(v, "item"):
        try:
            return v.item()
        except Exception:
            return str(v)
    return v


def wandb_login(key: Optional[str] = None) -> bool:
    """Log in from an explicit key, WANDB_API_KEY env var, or Colab / Kaggle secrets."""
    try:
        import wandb
    except ImportError:
        log.warning("wandb not installed")
        return False
    from .env import get_secret
    key = key or get_secret("WANDB_API_KEY")
    if key:
        return bool(wandb.login(key=key, relogin=False))
    log.warning("no WANDB_API_KEY found (env var, Colab secret or Kaggle secret); "
                "not prompting, so batch runs (Kaggle 'Save & Run All') do not hang")
    return False
