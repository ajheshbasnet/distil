"""Telecom multiple-choice benchmark: GSMA Open-Telco ot-lite (TeleQnA, ORAN-Bench,
srsRAN-Bench, 6G-Bench).

Each question is asked in the model's chat format with numbered options and
"Answer with the number of the correct option only." The prediction is the option
number with the highest next-token probability, so no generation and no parsing.
Options are shuffled with a fixed seed (srsRAN-Bench has 83% of its answers at
option 1), the same order for every model.
"""
from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Dict, List, Optional

import torch

from .config import Config
from .utils import free_memory, log, save_json

_NUMBERED = re.compile(r"^\s*\d+\s*[.)]\s*")
INSTRUCTION = "Answer with the number of the correct option only."


def load_tasks(cfg: Config) -> Dict[str, List[Dict]]:
    from datasets import load_dataset
    bc = cfg.bench
    tasks = {}
    for name in bc.tasks:
        ds = load_dataset(bc.path, name, split="test")
        rng = random.Random(f"{cfg.seed}-{name}")
        items = []
        for ex in ds:
            choices = [_NUMBERED.sub("", str(c)).strip() for c in ex["choices"]]
            if not 2 <= len(choices) <= 9 or not 0 <= int(ex["answer"]) < len(choices):
                continue
            order = list(range(len(choices)))
            rng.shuffle(order)
            opts = "\n".join(f"{i + 1}. {choices[j]}" for i, j in enumerate(order))
            items.append({"prompt": f"{ex['question'].strip()}\n\n{opts}\n\n{INSTRUCTION}",
                          "n": len(choices), "gold": order.index(int(ex["answer"]))})
        if bc.limit:
            items = items[: bc.limit]
        tasks[name] = items
        log.info("benchmark %-12s %d questions", name, len(items))
    return tasks


@torch.no_grad()
def score_model(model, tok, tasks: Dict[str, List[Dict]], cfg: Config, label: str) -> Dict[str, float]:
    from .chat_data import render_prompt
    from .models import body_and_head
    from .trainer import _autocast

    tok.padding_side = "left"
    digit_ids = [tok(str(i), add_special_tokens=False)["input_ids"][0] for i in range(1, 10)]
    body, head = body_and_head(model)
    dev = next(model.parameters()).device
    amp = _autocast(cfg)
    bs = cfg.bench.batch_size
    out: Dict[str, float] = {}
    for name, items in tasks.items():
        texts = [render_prompt(tok, [{"role": "user", "content": it["prompt"]}], thinking=False) for it in items]
        correct = 0
        for b in range(0, len(items), bs):
            enc = tok(texts[b:b + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            with amp:
                h = body(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state[:, -1]
                logits = head(h).float()
            for row, it in zip(logits, items[b:b + bs]):
                pred = int(row[digit_ids[: it["n"]]].argmax())
                correct += int(pred == it["gold"])
        out[f"bench/{label}/{name}_acc"] = correct / max(len(items), 1)
        log.info("  %-10s %-12s acc %.3f (%d)", label, name, out[f"bench/{label}/{name}_acc"], len(items))
    accs = [v for k, v in out.items() if k.endswith("_acc")]
    out[f"bench/{label}/avg_acc"] = sum(accs) / max(len(accs), 1)
    return out


def run_benchmark(cfg: Config, tracker=None, models: Optional[Dict[str, Optional[str]]] = None,
                  with_teacher: Optional[bool] = None) -> Dict[str, float]:
    """models: label -> trained run's final dir (None = the untouched student).
    Default: {"base": None, "distilled": run_dir/final}."""
    from .models import load_student, load_teacher, load_tokenizer, teacher_source

    if models is None:
        models = {"base": None, "distilled": str(cfg.run_dir / "final")}
    with_teacher = cfg.bench.teacher if with_teacher is None else with_teacher
    tasks = load_tasks(cfg)
    lcfg = cfg.copy()
    lcfg.model.init_from = None
    s_tok = load_tokenizer(cfg.model.student_id, cfg.model.student_revision)
    results: Dict[str, float] = {}
    for label, final in models.items():
        if final is not None and not Path(final).exists():
            log.warning("benchmark: %s has no trained model at %s, skipped", label, final)
            continue
        lora = final is not None and (Path(final) / "adapter_config.json").exists()
        model = load_student(lcfg, for_training=False, adapter_dir=final if lora else None,
                             weights_dir=final if (final and not lora) else None)
        results.update(score_model(model, s_tok, tasks, cfg, label))
        del model
        free_memory()
    if with_teacher:
        teacher = load_teacher(cfg)
        results.update(score_model(teacher, load_tokenizer(*teacher_source(cfg)), tasks, cfg, "teacher"))
        del teacher
        free_memory()

    labels = list(models) + (["teacher"] if with_teacher else [])
    labels = [l for l in labels if f"bench/{l}/avg_acc" in results]
    cols = list(tasks) + ["avg"]
    rows = [[l] + [round(results[f"bench/{l}/{c}_acc"], 4) for c in cols] for l in labels]
    log.info("%-10s " + " ".join("%12s" for _ in cols), "model", *cols)
    for r in rows:
        log.info("%-10s " + " ".join("%12.3f" for _ in cols), *r)
    save_json(results, cfg.run_dir / "bench_results.json")
    if tracker is not None:
        tracker.summary(results)
        tracker.table("final/telecom_benchmark", ["model"] + cols, rows)
    return results
