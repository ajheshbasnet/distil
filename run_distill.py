#!/usr/bin/env python
"""CLI for the distillation pipeline (same code the notebook calls).

Examples
--------
    # write a default config to edit
    python run_distill.py --dump-config configs/pilot.json

    # pilot, all stages
    python run_distill.py --config configs/pilot.json \
        --stages check_tokenizers,build_data,teacher_cache,train,evaluate,generate

    # change knobs without editing the file
    python run_distill.py --config configs/pilot.json --stages train \
        --set train.lr=1e-4 train.alpha=0.7 model.teacher_quant.method=hqq model.teacher_quant.bits=2 \
        wandb.enabled=true
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from distill import Config, Tracker  # noqa: E402
from distill.pipeline import STAGES, run_stages  # noqa: E402
from distill.utils import add_file_log, describe_env, log  # noqa: E402


def _parse_value(v: str):
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        low = v.lower()
        if low in {"true", "false"}:
            return low == "true"
        if low in {"none", "null"}:
            return None
        return v


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=str, help="JSON config file")
    ap.add_argument("--stages", type=str, default="check_tokenizers,build_data,teacher_cache,train,evaluate",
                    help=f"comma list from {STAGES}")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="dotted overrides, values parsed as JSON")
    ap.add_argument("--dump-config", type=str, help="write the (default or loaded) config and exit")
    args = ap.parse_args()

    cfg = Config.load(args.config) if args.config else Config()
    overrides = {}
    for kv in args.set:
        k, _, v = kv.partition("=")
        overrides[k] = _parse_value(v)
    cfg.override(overrides).validate()

    if args.dump_config:
        p = cfg.save(Path(args.dump_config))
        print(f"wrote {p}")
        return

    add_file_log(cfg.run_dir / "pipeline.log")
    log.info("env: %s", describe_env())
    log.info("data dir:  %s", cfg.data_dir)
    log.info("cache dir: %s", cfg.cache_dir)
    log.info("run dir:   %s", cfg.run_dir)

    tracker = Tracker(cfg)
    try:
        run_stages(cfg, [s.strip() for s in args.stages.split(",") if s.strip()], tracker)
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
