"""The stages, as plain functions the notebook and CLI both call.

    shrink_teacher  -> fp32 59 GB teacher -> bf16 safetensors, one shard at a time
    quantize_teacher-> optional: save the quantized teacher (~9-10 GB for 4 bit)
    check_tokenizers-> teacher and student tokenize identically
    build_data      -> stream a sample of the mix, pack, hold out eval docs
                       (phase 2: the teacher first writes telecom Q&A from TCC passages)
    teacher_cache   -> teacher top-k log-probs for every position, on disk
    train           -> KD + CE on the student (QLoRA in the pilot)
    evaluate        -> base student vs distilled student (and teacher ppl from the cache)
    benchmark       -> telecom multiple-choice accuracy (GSMA ot-lite): base, distilled, teacher
    generate        -> side-by-side text samples
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import torch

from .config import Config
from .utils import free_memory, load_json, log, save_json, set_seed

STAGES = ["shrink_teacher", "quantize_teacher", "check_tokenizers", "build_data",
          "teacher_cache", "train", "evaluate", "benchmark", "generate"]


def stage_shrink_teacher(cfg: Config, out_dir: Optional[str] = None, dtype: str = "bf16") -> str:
    from .teacher_prep import shrink_teacher
    out_dir = out_dir or cfg.model.teacher_local_dir or str(cfg.root / "teacher_bf16")
    path = shrink_teacher(cfg.model.teacher_id, out_dir, dtype=dtype, revision=cfg.model.teacher_revision)
    cfg.model.teacher_local_dir = path
    return path


def stage_quantize_teacher(cfg: Config, out_dir: Optional[str] = None) -> str:
    from .models import save_quantized_teacher
    out_dir = out_dir or str(cfg.root / f"teacher_{cfg.model.teacher_quant.tag()}")
    if (Path(out_dir) / "config.json").exists():
        log.info("quantized teacher already at %s", out_dir)
    else:
        save_quantized_teacher(cfg, out_dir)
        free_memory()
    cfg.model.teacher_local_dir = out_dir
    return out_dir


def stage_check_tokenizers(cfg: Config, strict: bool = True) -> Dict:
    from .data import check_tokenizers
    return check_tokenizers(cfg, strict=strict)


def stage_build_data(cfg: Config, tracker=None) -> Path:
    from .data import build_dataset
    set_seed(cfg.seed)
    return build_dataset(cfg, tracker)


def stage_teacher_cache(cfg: Config, tracker=None) -> Path:
    from .teacher_cache import build_cache
    out = build_cache(cfg, tracker)
    free_memory()
    return out


def stage_train(cfg: Config, tracker=None) -> Path:
    from .trainer import train
    out = train(cfg, tracker)
    free_memory()
    return out


# --------------------------------------------------------------------------- #
def stage_evaluate(cfg: Config, tracker=None, final_dir: Optional[str] = None,
                   max_batches: Optional[int] = None) -> Dict[str, float]:
    """Same eval set, same metrics, for the untouched student and the distilled one."""
    from .data import load_meta
    from .models import load_student
    from .teacher_cache import PackedDataset, _split_done
    from .trainer import evaluate

    meta = load_meta(cfg)
    if meta["n_eval"] == 0:
        raise RuntimeError("eval split is empty; raise data.eval_tokens")
    final = Path(final_dir) if final_dir else cfg.run_dir / "final"
    if not final.exists():
        raise FileNotFoundError(f"no trained student at {final}")
    with_t = _split_done(cfg.cache_dir, "eval", meta)
    ds = PackedDataset(cfg, "eval", with_teacher=with_t)
    mb = max_batches or cfg.train.eval_max_batches
    ecfg = cfg.copy()
    # alpha only switches KD metrics on/off here; it does not change CE / ppl.
    ecfg.train.alpha = 0.5 if with_t else 0.0

    results: Dict[str, float] = {}
    if cfg.model.lora.enabled:
        model = load_student(ecfg, for_training=False, adapter_dir=str(final))
        with model.disable_adapter():
            results.update(evaluate(model, ds, ecfg, meta["slices"], mb, prefix="final/base"))
        results.update(evaluate(model, ds, ecfg, meta["slices"], mb, prefix="final/distilled"))
    else:
        model = load_student(ecfg, for_training=False)
        results.update(evaluate(model, ds, ecfg, meta["slices"], mb, prefix="final/base"))
        del model
        free_memory()
        model = load_student(ecfg, for_training=False, weights_dir=str(final))
        results.update(evaluate(model, ds, ecfg, meta["slices"], mb, prefix="final/distilled"))
    del model
    free_memory()

    tprog = load_json(cfg.cache_dir / "eval_progress.json")
    if tprog and tprog.get("n_tok"):
        import math
        nll = tprog["nll_sum"] / tprog["n_tok"]
        results["final/teacher/all_ce"] = nll
        results["final/teacher/all_ppl"] = math.exp(nll)

    rows = []
    names = meta["slices"] + ([] if "telecom" in meta["slices"] else ["telecom"]) + ["all"]
    for name in names:
        b = results.get(f"final/base/{name}_ppl")
        d = results.get(f"final/distilled/{name}_ppl")
        if b is not None and d is not None:
            rows.append([name, round(b, 3), round(d, 3), round(100 * (b - d) / b, 2),
                         round(results.get(f"final/base/{name}_agree", 0.0), 4),
                         round(results.get(f"final/distilled/{name}_agree", 0.0), 4)])
    log.info("%-12s %10s %10s %8s %8s %8s", "slice", "base_ppl", "dist_ppl", "gain_%", "base_agr", "dist_agr")
    for r in rows:
        log.info("%-12s %10.3f %10.3f %8.2f %8.4f %8.4f", *r)
    if "final/teacher/all_ppl" in results:
        log.info("teacher ppl (all, eval) %.3f", results["final/teacher/all_ppl"])

    save_json(results, cfg.run_dir / "eval_results.json")
    if tracker is not None:
        tracker.summary(results)
        tracker.table("final/ppl_table",
                      ["slice", "base_ppl", "distilled_ppl", "gain_pct", "base_agree", "distilled_agree"], rows)
    return results


def stage_benchmark(cfg: Config, tracker=None, models: Optional[Dict[str, Optional[str]]] = None,
                    with_teacher: Optional[bool] = None) -> Dict[str, float]:
    from .benchmark import run_benchmark
    return run_benchmark(cfg, tracker, models, with_teacher)


# --------------------------------------------------------------------------- #
DEFAULT_PROMPTS = [                      # raw mode: text continuation
    "In 5G NR, the purpose of the RRC Setup procedure is",
    "The main difference between LTE and 5G NR numerology is",
    "In O-RAN, the near-real-time RIC",
    "A network slice in 5G core is",
]
DEFAULT_CHAT_PROMPTS = [                 # chat mode: questions, rendered with the chat template
    "What is the purpose of the RRC Setup procedure in 5G NR?",
    "Explain the difference between LTE and 5G NR numerology.",
    "What does the near-real-time RIC do in O-RAN?",
    "What is the role of the AMF in the 5G core network?",
]


@torch.no_grad()
def stage_generate(cfg: Config, tracker=None, prompts: Optional[List[str]] = None,
                   max_new_tokens: int = 80, final_dir: Optional[str] = None) -> List[List[str]]:
    from .models import load_student, load_tokenizer

    chat = cfg.data.mode == "chat"
    thinking = chat and cfg.data.chat.thinking == "on"
    prompts = prompts or (DEFAULT_CHAT_PROMPTS if chat else DEFAULT_PROMPTS)
    final = Path(final_dir) if final_dir else cfg.run_dir / "final"
    tok = load_tokenizer(cfg.model.student_id, cfg.model.student_revision)
    if chat:
        from .chat_data import IM_END, render_prompt
        stop = [tok.convert_tokens_to_ids(IM_END), tok.convert_tokens_to_ids("<|endoftext|>")]
    else:
        stop = None
    lora = cfg.model.lora.enabled
    model = load_student(cfg, for_training=False,
                         adapter_dir=str(final) if lora else None,
                         weights_dir=None if lora else str(final))
    model.config.use_cache = True
    dev = next(model.parameters()).device

    def gen(p: str) -> str:
        text = render_prompt(tok, [{"role": "user", "content": p}], thinking) if chat else p
        x = tok(text, return_tensors="pt", add_special_tokens=False).to(dev)
        y = model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False,
                           pad_token_id=tok.pad_token_id, eos_token_id=stop)
        return tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()  # <think> is not a special token, so it stays visible

    rows = []
    for p in prompts:
        if lora:
            with model.disable_adapter():
                base = gen(p)
        else:
            base = "(full-weight run: base not loaded)"
        rows.append([p, base, gen(p)])
        log.info("PROMPT: %s\n  base     : %s\n  distilled: %s", p, rows[-1][1], rows[-1][2])
    del model
    free_memory()
    if tracker is not None and cfg.wandb.log_samples:
        tracker.table("final/samples", ["prompt", "base", "distilled"], rows)
    return rows


# --------------------------------------------------------------------------- #
def run_stages(cfg: Config, stages: List[str], tracker=None) -> Dict[str, object]:
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise ValueError(f"unknown stages {unknown}; choose from {STAGES}")
    fns = {
        "shrink_teacher": lambda: stage_shrink_teacher(cfg),
        "quantize_teacher": lambda: stage_quantize_teacher(cfg),
        "check_tokenizers": lambda: stage_check_tokenizers(cfg),
        "build_data": lambda: stage_build_data(cfg, tracker),
        "teacher_cache": lambda: stage_teacher_cache(cfg, tracker),
        "train": lambda: stage_train(cfg, tracker),
        "evaluate": lambda: stage_evaluate(cfg, tracker),
        "benchmark": lambda: stage_benchmark(cfg, tracker),
        "generate": lambda: stage_generate(cfg, tracker),
    }
    out = {}
    for s in STAGES:                       # always run in pipeline order
        if s in stages:
            log.info("=" * 20 + f" stage: {s} " + "=" * 20)
            out[s] = fns[s]()
    return out
