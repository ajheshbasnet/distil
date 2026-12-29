"""Chat-format data for instruct and hybrid-thinking students.

Steps (all resumable, files in cfg.data_dir):
    1. collect   prompts (+ dataset answers) from each source  -> examples.jsonl
    2. generate  teacher answers where answer_source="teacher" -> answers.jsonl
    3. render    with the STUDENT's chat template; loss mask = assistant answer only
    4. pack      several conversations per sequence, never split one; pad the rest

Thinking:
    off: the student prompt ends with the template's generation prompt. For a hybrid
         Qwen3 template that already contains an empty "<think>\\n\\n</think>\\n\\n",
         so the student learns the non-thinking format. Instruct-2507 has no think block.
    on : (hybrid only) the teacher writes "<think>...</think>\\n\\nanswer" and the student
         is trained on the reasoning and the answer.

Output arrays are the same as raw mode plus {split}_mask.npy (1 = token is a
training target), so the teacher cache, trainer and eval need no special casing.
"""
from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from .config import Config, DataSource
from .utils import free_memory, load_json, log, save_json

_THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.S)
IM_END = "<|im_end|>"


# --------------------------------------------------------------------------- #
# templates
# --------------------------------------------------------------------------- #
def supports_thinking(tok) -> bool:
    return "enable_thinking" in (getattr(tok, "chat_template", None) or "")


def think_kwargs(tok, thinking: bool) -> Dict:
    return {"enable_thinking": thinking} if supports_thinking(tok) else {}


def render_prompt(tok, messages: List[Dict], thinking: bool) -> str:
    if not getattr(tok, "chat_template", None):
        raise ValueError(f"tokenizer {tok.name_or_path} has no chat template")
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   **think_kwargs(tok, thinking))


def check_student_template(tok, thinking: bool) -> None:
    if not getattr(tok, "chat_template", None):
        raise ValueError(f"student tokenizer {tok.name_or_path} has no chat template; "
                         "use data.mode='raw' or an instruct / hybrid student")
    if thinking and not supports_thinking(tok):
        raise ValueError(f"student {tok.name_or_path} has no thinking mode "
                         "(e.g. Qwen3-4B-Instruct-2507); set data.chat.thinking='off' "
                         "or use the hybrid Qwen/Qwen3-4B")


# --------------------------------------------------------------------------- #
# 1. collect
# --------------------------------------------------------------------------- #
def iter_examples(src: DataSource, cfg: Config) -> Iterator[Dict]:
    from datasets import load_dataset

    ds = load_dataset(src.path, src.config, split=src.split, streaming=cfg.data.streaming,
                      data_files=src.data_files)
    if cfg.data.streaming and cfg.data.shuffle_buffer:
        ds = ds.shuffle(seed=cfg.seed, buffer_size=cfg.data.shuffle_buffer)
    from .data import keep_row
    rng = random.Random(cfg.seed)
    cc = cfg.data.chat
    for ex in ds:
        if not keep_row(src, ex):
            continue
        answer: Optional[str] = None
        if src.kind == "messages":
            msgs = ex.get(src.messages_field) or []
            idx = next((i for i, m in enumerate(msgs) if m.get("role") == "assistant"), None)
            if idx is None or not any(m.get("role") == "user" for m in msgs[:idx]):
                continue
            prompt = [{"role": m["role"], "content": m["content"]} for m in msgs[:idx]
                      if m.get("role") in {"system", "user"}]
            answer = msgs[idx].get("content")
        elif src.kind == "qa":
            q, a = ex.get(src.prompt_field), ex.get(src.answer_field)
            if not q:
                continue
            prompt, answer = [{"role": "user", "content": q}], a
        elif src.kind == "passage":
            text = ex.get(src.text_field) or ""
            if len(text) < cfg.data.min_doc_chars:
                continue
            passage = text[: cc.max_prompt_tokens * 3]
            prompt = [{"role": "user", "content": rng.choice(cc.passage_prompts).format(passage=passage)}]
        else:
            raise ValueError(src.kind)
        if src.system_prompt and prompt[0]["role"] != "system":
            prompt = [{"role": "system", "content": src.system_prompt}] + prompt
        if src.answer_source == "teacher":
            answer = None
        elif not answer:
            continue
        yield {"messages": prompt, "answer": answer}


def collect_examples(cfg: Config, s_tok) -> List[Dict]:
    """Prompts (and dataset answers) per source, with the train/eval split fixed here."""
    path = cfg.data_dir / "examples.jsonl"
    if path.exists() and not cfg.overwrite:
        rows = [json.loads(l) for l in path.open(encoding="utf-8")]
        log.info("reusing %d collected examples from %s", len(rows), path)
        return rows
    cc = cfg.data.chat
    thinking = cc.thinking == "on"
    weights = cfg.data.normalized_weights()
    rows: List[Dict] = []
    for src in cfg.data.active_sources():
        if src.kind in {"text", "synth"}:
            continue
        w = weights[src.name]
        n_tr = max(1, round(cc.train_examples * w))
        n_ev = round(cc.eval_examples * w)
        os_ = cc.oversample if src.answer_source == "teacher" else 1.05
        want_ev, want_tr = int(np.ceil(n_ev * os_)), int(np.ceil(n_tr * os_))
        got_ev = got_tr = seen = skipped = 0
        log.info("collect %-12s %-32s weight %.2f -> train %d / eval %d examples (%s answers)",
                 src.name, src.path, w, n_tr, n_ev, src.answer_source)
        for ex in iter_examples(src, cfg):
            seen += 1
            p_len = len(s_tok(render_prompt(s_tok, ex["messages"], thinking),
                              add_special_tokens=False)["input_ids"])
            a_len = len(s_tok(ex["answer"], add_special_tokens=False)["input_ids"]) if ex["answer"] else 0
            if p_len > cc.max_prompt_tokens or a_len > cc.max_answer_tokens \
                    or p_len + max(a_len, 1) + 1 > cfg.data.seq_len:
                skipped += 1
            else:
                split = "eval" if got_ev < want_ev else "train"
                rows.append({"id": f"{src.name}-{len(rows)}", "source": src.name, "split": split,
                             "need": n_ev if split == "eval" else n_tr, **ex})
                if split == "eval":
                    got_ev += 1
                else:
                    got_tr += 1
            if got_tr >= want_tr and got_ev >= want_ev:
                break
            if seen >= cfg.data.max_docs_per_source:
                log.warning("%s: hit max_docs_per_source=%d (%d kept)", src.name, seen, got_tr + got_ev)
                break
        log.info("  %s: seen %d, kept train %d eval %d, skipped (too long) %d",
                 src.name, seen, got_tr, got_ev, skipped)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


# --------------------------------------------------------------------------- #
# 2. teacher answers
# --------------------------------------------------------------------------- #
def stop_token_ids(tok) -> List[int]:
    return [i for i in {tok.convert_tokens_to_ids(IM_END), tok.convert_tokens_to_ids("<|endoftext|>"),
                        tok.eos_token_id} if i is not None]


def teacher_generate(teacher, t_tok, prompts: List[str], max_new_tokens: int, do_sample: bool,
                     temperature: float, top_p: float, top_k: int) -> List[Tuple[List[int], bool]]:
    """One batch of rendered prompts -> (new token ids up to the stop token, truncated)."""
    import torch
    dev = next(teacher.parameters()).device
    stop_ids = stop_token_ids(t_tok)
    enc = t_tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    with torch.no_grad():
        gen = teacher.generate(**enc, max_new_tokens=max_new_tokens, do_sample=do_sample,
                               temperature=temperature, top_p=top_p, top_k=top_k,
                               eos_token_id=stop_ids, pad_token_id=t_tok.pad_token_id, use_cache=True)
    out = []
    for ids in gen[:, enc["input_ids"].shape[1]:].cpu().tolist():
        stop = next((j for j, t in enumerate(ids) if t in stop_ids), None)
        out.append((ids[:stop] if stop is not None else ids, stop is None))
    return out


def generate_answers(cfg: Config, rows: List[Dict], tracker=None, teacher=None) -> List[Dict]:
    from .models import load_teacher, load_tokenizer, teacher_source

    todo = [r for r in rows if r["answer"] is None]
    out_path = cfg.data_dir / "answers.jsonl"
    done: Dict[str, Dict] = {}
    if out_path.exists() and not cfg.overwrite:
        for l in out_path.open(encoding="utf-8"):
            d = json.loads(l)
            done[d["id"]] = d
    pending = [r for r in todo if r["id"] not in done]
    log.info("teacher answers: %d needed, %d already generated, %d to go", len(todo), len(done), len(pending))

    if pending:
        g = cfg.data.chat.generation
        thinking = cfg.data.chat.thinking == "on"
        t_tok = load_tokenizer(*teacher_source(cfg))
        t_tok.padding_side = "left"
        own = teacher is None
        if own:
            teacher = load_teacher(cfg)
        prompts = {r["id"]: render_prompt(t_tok, r["messages"], thinking) for r in pending}
        pending.sort(key=lambda r: len(prompts[r["id"]]))            # similar lengths per batch
        t0, n_new = time.time(), 0
        with out_path.open("a", encoding="utf-8") as f:
            for b in range(0, len(pending), g.batch_size):
                batch = pending[b:b + g.batch_size]
                new = teacher_generate(teacher, t_tok, [prompts[r["id"]] for r in batch], g.max_new_tokens,
                                       g.do_sample, g.temperature, g.top_p, g.top_k)
                for r, (ids, truncated) in zip(batch, new):
                    text = t_tok.decode(ids, skip_special_tokens=False)
                    if thinking:
                        truncated = truncated or "</think>" not in text
                    else:
                        text = _THINK_RE.sub("", text)
                    rec = {"id": r["id"], "answer": text.strip() if not thinking else text,
                           "truncated": truncated, "n_tokens": len(ids)}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done[r["id"]] = rec
                    n_new += len(ids)
                f.flush()
                tps = n_new / max(time.time() - t0, 1e-6)
                log.info("  generated %d/%d | %.1f new tok/s", min(b + g.batch_size, len(pending)), len(pending), tps)
                if tracker is not None:
                    tracker.log({"cache/step": b, "cache/gen_tok_per_s": tps})
        if own:
            del teacher
            free_memory()

    drop = cfg.data.chat.generation.drop_truncated
    out, n_trunc, n_empty = [], 0, 0
    for r in rows:
        if r["answer"] is None:
            d = done.get(r["id"])
            if d is None:
                continue
            content = _THINK_RE.sub("", d["answer"]).strip()
            if not content:                      # never train the student to reply with nothing
                n_empty += 1
                continue
            if d["truncated"]:
                n_trunc += 1
                if drop:
                    continue
            r = {**r, "answer": d["answer"]}
        out.append(r)
    if n_trunc:
        log.info("teacher answers truncated: %d (%s)", n_trunc, "dropped" if drop else "kept")
    if n_empty:
        log.warning("teacher answers empty after stripping: %d (dropped)", n_empty)
    return out


# --------------------------------------------------------------------------- #
# 3-4. render + pack
# --------------------------------------------------------------------------- #
def render_example(s_tok, ex: Dict, thinking: bool) -> Tuple[List[int], List[int]]:
    prompt_text = render_prompt(s_tok, ex["messages"], thinking)
    answer = ex["answer"]
    p_ids = s_tok(prompt_text, add_special_tokens=False)["input_ids"]
    a_ids = s_tok(answer, add_special_tokens=False)["input_ids"] + [s_tok.convert_tokens_to_ids(IM_END)]
    nl = s_tok("\n", add_special_tokens=False)["input_ids"]       # template puts "\n" after <|im_end|>
    ids = p_ids + a_ids + nl
    mask = [0] * len(p_ids) + [1] * len(a_ids) + [0] * len(nl)
    return ids, mask


def pack(items: List[Tuple[List[int], List[int]]], L: int, pad_id: int, do_pack: bool):
    seqs, masks, cur_i, cur_m, dropped = [], [], [], [], 0

    def flush():
        if cur_i:
            n = L - len(cur_i)
            seqs.append(np.asarray(cur_i + [pad_id] * n, np.uint32))
            masks.append(np.asarray(cur_m + [0] * n, np.uint8))

    for ids, m in items:
        if len(ids) > L:
            dropped += 1
            continue
        if cur_i and (not do_pack or len(cur_i) + len(ids) > L):
            flush()
            cur_i, cur_m = [], []
        cur_i, cur_m = cur_i + ids, cur_m + m
    flush()
    return seqs, masks, dropped


def build_chat_dataset(cfg: Config, tracker=None) -> Path:
    from .models import load_tokenizer

    out = cfg.data_dir
    meta_path = out / "meta.json"
    if meta_path.exists() and not cfg.overwrite:
        meta = load_json(meta_path)
        log.info("chat data already built at %s (%d train / %d eval seqs)", out, meta["n_train"], meta["n_eval"])
        return out
    out.mkdir(parents=True, exist_ok=True)
    cc = cfg.data.chat
    thinking = cc.thinking == "on"
    s_tok = load_tokenizer(cfg.model.student_id, cfg.model.student_revision)
    check_student_template(s_tok, thinking)
    pad_id = s_tok.convert_tokens_to_ids(cfg.data.doc_sep_token)
    L = cfg.data.seq_len

    rows = collect_examples(cfg, s_tok)
    if any(s.kind == "synth" for s in cfg.data.active_sources()):
        from .synth_qa import build_synth_examples
        rows += build_synth_examples(cfg, s_tok, tracker)
    if any(r["answer"] is None for r in rows):
        rows = generate_answers(cfg, rows, tracker)

    active = cfg.data.active_sources()
    slices = [s.name for s in active]
    arrays = {"train": ([], [], []), "eval": ([], [], [])}
    per_source: Dict[str, Dict] = {}
    for si, src in enumerate(active):
        if src.kind == "text":
            continue
        name = src.name
        st = {}
        for split in ("train", "eval"):
            ex = [r for r in rows if r["source"] == name and r["split"] == split]
            need = ex[0]["need"] if ex else 0
            ex = ex[:need]
            items = [render_example(s_tok, r, thinking) for r in ex]
            seqs, masks, dropped = pack(items, L, pad_id, cc.pack)
            ids_a, mask_a, sl_a = arrays[split]
            ids_a += seqs
            mask_a += masks
            sl_a += [si] * len(seqs)
            st[f"{split}_examples"] = len(items) - dropped
            st[f"{split}_seqs"] = len(seqs)
            st[f"{split}_answer_tokens"] = int(sum(int(m.sum()) for m in masks))
            if len(items) < need:
                log.warning("%s/%s: only %d of %d examples available", name, split, len(items), need)
        per_source[name] = st
        log.info("  %s: %s", name, st)

    # text slices keep their weight in target tokens: budget = chat answer tokens * w / w_chat
    text_srcs = [(si, s) for si, s in enumerate(active) if s.kind == "text"]
    if text_srcs:
        from .data import build_source
        weights = cfg.data.normalized_weights()
        chat_w = sum(weights[s.name] for s in active if s.kind != "text")
        chat_tok = {sp: sum(per_source[s.name][f"{sp}_answer_tokens"] for s in active if s.kind != "text")
                    for sp in ("train", "eval")}
        for si, src in text_srcs:
            w = weights[src.name]
            if chat_w > 0 and chat_tok["train"] > 0:
                tb = int(chat_tok["train"] * w / chat_w)
                eb = max(L, int(chat_tok["eval"] * w / chat_w))
            else:
                tb, eb = int(cfg.data.train_tokens * w), max(L, int(cfg.data.eval_tokens * w))
            log.info("text slice %-8s %-32s weight %.2f -> train %s tok, eval %s tok (raw text)",
                     src.name, src.path, w, f"{tb:,}", f"{eb:,}")
            tr, ev, st = build_source(src, s_tok, cfg, tb, eb, pad_id)
            for split, seqs in (("train", tr), ("eval", ev)):
                ids_a, mask_a, sl_a = arrays[split]
                ids_a += seqs
                mask_a += [np.ones(L, np.uint8) for _ in seqs]
                sl_a += [si] * len(seqs)
                st[f"{split}_answer_tokens"] = len(seqs) * L
            per_source[src.name] = st

    def stack(lst, dt):
        return np.stack(lst) if lst else np.zeros((0, L), dt)

    tr_ids, tr_mask, tr_sl = arrays["train"]
    ev_ids, ev_mask, ev_sl = arrays["eval"]
    tr_ids, tr_mask = stack(tr_ids, np.uint32), stack(tr_mask, np.uint8)
    ev_ids, ev_mask = stack(ev_ids, np.uint32), stack(ev_mask, np.uint8)
    tr_sl, ev_sl = np.asarray(tr_sl, np.uint8), np.asarray(ev_sl, np.uint8)
    perm = np.random.RandomState(cfg.seed).permutation(len(tr_ids))
    tr_ids, tr_mask, tr_sl = tr_ids[perm], tr_mask[perm], tr_sl[perm]

    for name, arr in (("train_ids", tr_ids), ("eval_ids", ev_ids), ("train_mask", tr_mask),
                      ("eval_mask", ev_mask), ("train_slice", tr_sl), ("eval_slice", ev_sl)):
        np.save(out / f"{name}.npy", arr)

    meta = {
        "mode": "chat", "thinking": cc.thinking, "fingerprint": cfg.data_fingerprint(),
        "tokenizer": cfg.model.student_id, "seq_len": L, "slices": slices,
        "weights": cfg.data.normalized_weights(),
        "n_train": int(len(tr_ids)), "n_eval": int(len(ev_ids)),
        "train_tokens": int(tr_ids.size), "eval_tokens": int(ev_ids.size),
        "train_answer_tokens": int(tr_mask.sum()), "eval_answer_tokens": int(ev_mask.sum()),
        "per_source": per_source, "pad_id": int(pad_id), "data_config": cfg.to_dict()["data"],
    }
    save_json(meta, meta_path)
    log.info("chat data -> %s | train %d seqs (%s answer tok) | eval %d seqs", out, len(tr_ids),
             f"{int(tr_mask.sum()):,}", len(ev_ids))
    if tracker is not None:
        tracker.summary({"data/train_seqs": len(tr_ids), "data/train_answer_tokens": int(tr_mask.sum()),
                         "data/eval_answer_tokens": int(ev_mask.sum())})
    return out
