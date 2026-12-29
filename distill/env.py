"""Runtime detection (Colab / Kaggle / local) and per-platform defaults.

Nothing here is Colab-specific: every platform gets the same three paths
    work_dir     small outputs: data sample, teacher cache, adapters, logs
    teacher_dir  big teacher weights (fast local disk)
    persist_dir  where results survive the session (Drive / /kaggle/working / work_dir)
and secrets are read from whatever the platform offers.
"""
from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional

from .utils import disk_free_gb, log


def detect_platform() -> str:
    if "google.colab" in sys.modules or os.environ.get("COLAB_RELEASE_TAG"):
        return "colab"
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists():
        return "kaggle"
    return "local"


@dataclass
class RuntimePaths:
    platform: str
    work_dir: str
    teacher_dir: str
    persist_dir: str

    def as_dict(self) -> Dict[str, str]:
        return asdict(self)


def default_paths(platform: Optional[str] = None, project_dir: Optional[str] = None,
                  use_drive: bool = False) -> RuntimePaths:
    """Sensible defaults per platform. Override any of them in the notebook.

    colab  : local disk /content (~80-110 GB, wiped on disconnect); Drive optional
    kaggle : /kaggle/working is saved but capped at ~20 GB, so the big teacher
             goes to /kaggle/temp (scratch, not saved); small outputs to /kaggle/working
    local  : ./work next to the project
    """
    p = platform or detect_platform()
    if p == "colab":
        persist = "/content/drive/MyDrive/otel_distill" if use_drive else "/content/work"
        return RuntimePaths(p, work_dir=persist, teacher_dir="/content/teacher_bf16", persist_dir=persist)
    if p == "kaggle":
        # Only probe the disk when really on Kaggle (never create /kaggle/... elsewhere).
        scratch = "/kaggle/temp" if detect_platform() == "kaggle" and _writable("/kaggle/temp") else "/tmp"
        return RuntimePaths(p, work_dir="/kaggle/working/work",
                            teacher_dir=f"{scratch}/teacher_bf16", persist_dir="/kaggle/working/work")
    root = Path(project_dir or Path.cwd())
    return RuntimePaths(p, work_dir=str(root / "work"), teacher_dir=str(root / "work" / "teacher_bf16"),
                        persist_dir=str(root / "work"))


def _writable(path: str) -> bool:
    try:
        Path(path).mkdir(parents=True, exist_ok=True)
        probe = Path(path) / ".probe"
        probe.write_text("x")
        probe.unlink()
        return True
    except OSError:
        return False


def mount_drive() -> bool:
    if detect_platform() != "colab":
        return False
    from google.colab import drive  # type: ignore
    drive.mount("/content/drive")
    return True


# --------------------------------------------------------------------------- #
def get_secret(name: str) -> Optional[str]:
    """Env var first, then Colab secrets, then Kaggle secrets, then distill/keys.py."""
    v = os.environ.get(name)
    if v:
        return v
    try:
        from google.colab import userdata  # type: ignore
        v = userdata.get(name)
        if v:
            return v
    except Exception:
        pass
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore
        v = UserSecretsClient().get_secret(name)
        if v:
            return v
    except Exception:
        pass
    try:
        from . import keys
        return getattr(keys, name, None) or None
    except ImportError:
        return None


def load_secrets(names=("HF_TOKEN", "WANDB_API_KEY")) -> Dict[str, bool]:
    """Copy secrets into env vars so huggingface_hub / wandb pick them up."""
    found = {}
    for n in names:
        v = get_secret(n)
        if v:
            os.environ[n] = v
        found[n] = bool(v)
    log.info("secrets found: %s", found)
    return found


# --------------------------------------------------------------------------- #
def gpu_summary() -> Dict[str, object]:
    import torch
    if not torch.cuda.is_available():
        return {"n_gpus": 0}
    gpus = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    return {
        "n_gpus": len(gpus),
        "gpus": [f"{g.name} {g.total_memory / 2**30:.0f}GB" for g in gpus],
        "bf16": torch.cuda.is_bf16_supported(),
        "capability": f"{gpus[0].major}.{gpus[0].minor}",
    }


def suggest_device_map() -> str:
    """'auto' spreads a model over several GPUs (Kaggle 2xT4); 'single' keeps it on cuda:0."""
    import torch
    return "auto" if torch.cuda.is_available() and torch.cuda.device_count() > 1 else "single"


def check_disk(path: str, need_gb: float, what: str) -> bool:
    free = disk_free_gb(path)
    ok = free >= need_gb
    (log.info if ok else log.warning)("%s: %.1f GB free at %s, need ~%.0f GB%s", what, free, path, need_gb,
                                      "" if ok else "  <-- NOT ENOUGH")
    return ok
