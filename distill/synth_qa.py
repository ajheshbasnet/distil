"""Q&A training data: telecom Q&A written by the teacher from TCC passages (kind="synth").

Steps (resumable, files in cfg.data_dir):
    1. passages   stream documents, cut one window per document     -> synth_passages.jsonl
    2. generate   the teacher reads each passage, writes N Q&A pairs (default 1) -> synth_raw.jsonl
    3. parse      split into pairs, drop pairs that lean on the passage ("the text says ...")

The student never sees the passage: each pair becomes a plain conversation
(user: question, assistant: answer), so the knowledge has to come from its weights.
Eval pairs come from passages that are never used for training.
"""
from __future__ import annotations

import json
import math
import random
import re
import time
from typing import Dict, List

from .config import Config, DataSource, synth_prompt_parts
from .utils import free_memory, log

_PAIR_RE = re.compile(r"Q(\d+)\s*[:.]\s*(.*?)\s*A\1\s*[:.]\s*(.*?)(?=\s*Q\d+\s*[:.]|\Z)", re.S)
_LEANS_ON_PASSAGE = re.compile(
    r"\b(the|this|above|given|provided) (excerpt|text|passage|document|snippet|section)\b"
    r"|\baccording to the (excerpt|text|passage|document)\b|\bthe author\b", re.I)


def parse_pairs(text: str, truncated: bool = False, limit: int = 0) -> List[Dict[str, str]]:
    text = text.replace("**", "").rstrip()
    if text.strip().upper().startswith("NONE"):
        return []
    matches = list(_PAIR_RE.finditer(text))
    if truncated and matches and matches[-1].end() >= len(text):
        matches = matches[:-1]
    out, seen = [], set()
    for m in matches:
        q, a = " ".join(m.group(2).split()), m.group(3).strip()
        if len(q) < 15 or len(a) < 20 or not q.endswith("?"):
            continue
        if _LEANS_ON_PASSAGE.search(q) or _LEANS_ON_PASSAGE.search(a):
            continue
        if q.lower() in seen:
            continue
        seen.add(q.lower())
        out.append({"question": q, "answer": a})
        if limit and len(out) >= limit:
            break
    return out


def _counts(cfg: Config, src: DataSource):
    cc = cfg.data.chat
    w = cfg.data.normalized_weights()[src.name]
    return max(1, round(cc.train_examples * w)), round(cc.eval_examples * w)


def _passages(cfg: Config, s_tok) -> List[Dict]:
    from .data import stream_rows

    path = cfg.data_dir / "synth_passages.jsonl"
    if path.exists() and not cfg.overwrite:
        rows = [json.loads(l) for l in path.open(encoding="utf-8")]
        log.info("reusing %d synth passages from %s", len(rows), path)
        return rows
    sc = cfg.data.chat.synth
    rng = random.Random(cfg.seed)
    rows: List[Dict] = []
    for src in cfg.data.active_sources():
        if src.kind != "synth":
            continue
        n_tr, n_ev = _counts(cfg, src)
        want_ev = math.ceil(n_ev * sc.oversample / sc.qa_per_passage)
        want = want_ev + math.ceil(n_tr * sc.oversample / sc.qa_per_passage)
        cap = src.max_doc_tokens or cfg.data.max_doc_tokens
        log.info("synth %-14s weight %.2f -> train %d / eval %d Q&A pairs from %d passages",
                 src.name, cfg.data.normalized_weights()[src.name], n_tr, n_ev, want)
        got = seen = 0
        for ex in stream_rows(src, cfg, seed=cfg.seed + 1):
            seen += 1
            text = ex.get(src.text_field) or ""
            ids = s_tok(text[: cap * 8], add_special_tokens=False)["input_ids"][:cap]
            if len(ids) < sc.min_passage_tokens:
                continue
            start = rng.randint(0, max(0, len(ids) - sc.passage_tokens))
            rows.append({"pid": f"{src.name}-{got}", "source": src.name,
                         "split": "eval" if got < want_ev else "train",
                         "collection": ex.get("collection") or src.path,
                         "identifier": ex.get("identifier") or ex.get("title") or "unknown",
                         "passage": s_tok.decode(ids[start:start + sc.passage_tokens]).strip()})
            got += 1
            if got >= want or seen >= cfg.data.max_docs_per_source:
                break
        log.info("  %s: %d passages from %d documents", src.name, got, seen)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


def _generate(cfg: Config, passages: List[Dict], tracker=None) -> Dict[str, Dict]:
    from .chat_data import _THINK_RE, render_prompt, teacher_generate
    from .models import load_teacher, load_tokenizer, teacher_source

    sc = cfg.data.chat.synth
    path = cfg.data_dir / "synth_raw.jsonl"
    done: Dict[str, Dict] = {}
    if path.exists() and not cfg.overwrite:
        for l in path.open(encoding="utf-8"):
            d = json.loads(l)
            done[d["pid"]] = d
    pending = [p for p in passages if p["pid"] not in done]
    log.info("synth Q&A: %d passages, %d already done, %d to go", len(passages), len(done), len(pending))
    if not pending:
        return done

    t_tok = load_tokenizer(*teacher_source(cfg))
    t_tok.padding_side = "left"
    teacher = load_teacher(cfg)
    parts = synth_prompt_parts(sc.qa_per_passage)
    prompts = {p["pid"]: render_prompt(t_tok, [{"role": "user", "content": sc.prompt.format(
        collection=p["collection"], identifier=p["identifier"], passage=p["passage"], **parts)}],
        thinking=False) for p in pending}
    pending.sort(key=lambda p: len(prompts[p["pid"]]))
    t0, n_new, n_pairs = time.time(), 0, 0
    with path.open("a", encoding="utf-8") as f:
        for b in range(0, len(pending), sc.batch_size):
            batch = pending[b:b + sc.batch_size]
            new = teacher_generate(teacher, t_tok, [prompts[p["pid"]] for p in batch], sc.max_new_tokens,
                                   True, sc.temperature, sc.top_p, sc.top_k)
            for p, (ids, truncated) in zip(batch, new):
                text = _THINK_RE.sub("", t_tok.decode(ids, skip_special_tokens=False)).strip()
                pairs = parse_pairs(text, truncated, sc.qa_per_passage)
                rec = {"pid": p["pid"], "text": text, "pairs": pairs, "truncated": truncated}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done[p["pid"]] = rec
                n_new += len(ids)
                n_pairs += len(pairs)
            f.flush()
            tps = n_new / max(time.time() - t0, 1e-6)
            log.info("  synth %d/%d passages | %d pairs | %.1f new tok/s",
                     min(b + sc.batch_size, len(pending)), len(pending), n_pairs, tps)
            if tracker is not None:
                tracker.log({"cache/step": b, "cache/synth_tok_per_s": tps, "cache/synth_pairs": n_pairs})
    del teacher
    free_memory()
    return done


def build_synth_examples(cfg: Config, s_tok, tracker=None) -> List[Dict]:
    """Rows in the same format as chat_data.collect_examples, answers already filled in."""
    passages = _passages(cfg, s_tok)
    done = _generate(cfg, passages, tracker)
    srcs = {s.name: s for s in cfg.data.active_sources() if s.kind == "synth"}
    cc = cfg.data.chat
    rows: List[Dict] = []
    for name, src in srcs.items():
        n_tr, n_ev = _counts(cfg, src)
        kept = {"train": 0, "eval": 0}
        rejected = 0
        for p in (p for p in passages if p["source"] == name):
            for j, qa in enumerate(done.get(p["pid"], {}).get("pairs", [])):
                msgs = [{"role": "user", "content": qa["question"]}]
                if src.system_prompt:
                    msgs = [{"role": "system", "content": src.system_prompt}] + msgs
                a_len = len(s_tok(qa["answer"], add_special_tokens=False)["input_ids"])
                if a_len > cc.max_answer_tokens:
                    rejected += 1
                    continue
                split = p["split"]
                if kept[split] >= (n_ev if split == "eval" else n_tr):
                    continue
                kept[split] += 1
                rows.append({"id": f"{p['pid']}-{j}", "source": name, "split": split,
                             "need": n_ev if split == "eval" else n_tr, "messages": msgs, "answer": qa["answer"]})
        log.info("  %s: Q&A pairs kept train %d/%d eval %d/%d (too long %d)",
                 name, kept["train"], n_tr, kept["eval"], n_ev, rejected)
    return rows
