"""Build a small, mixed, packed token sample by streaming the source datasets.

Nothing is downloaded in full: each source is read with `streaming=True` and
we stop as soon as its token budget (weight x total budget) is filled.

Output, in `cfg.data_dir`:
    train_ids.npy     uint32 [N_train, seq_len]
    eval_ids.npy      uint32 [N_eval,  seq_len]
    train_slice.npy   uint8  [N_train]   index into meta["slices"]
    eval_slice.npy    uint8  [N_eval]
    meta.json         counts, settings, fingerprint

Eval sequences are made from whole documents that never appear in train.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from .config import Config, DataSource
from .utils import load_json, log, save_json


# --------------------------------------------------------------------------- #
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _number(v) -> Optional[float]:
    if isinstance(v, (int, float)):
        return float(v)
    m = _NUM_RE.search(str(v)) if v is not None else None
    return float(m.group()) if m else None


def keep_row(src: DataSource, ex: Dict) -> bool:
    if src.filters and any(ex.get(k) not in set(v) for k, v in src.filters.items()):
        return False
    for k, lo in (src.min_values or {}).items():
        x = _number(ex.get(k))
        if x is None or x < lo:
            return False
    return True


def stream_rows(src: DataSource, cfg: Config, seed: Optional[int] = None) -> Iterator[Dict]:
    from datasets import load_dataset

    seed = cfg.seed if seed is None else seed
    ds = load_dataset(src.path, src.config, split=src.split, streaming=cfg.data.streaming,
                      data_files=src.data_files)
    if cfg.data.shuffle_buffer and cfg.data.streaming:
        ds = ds.shuffle(seed=seed, buffer_size=cfg.data.shuffle_buffer)
    elif not cfg.data.streaming:
        ds = ds.shuffle(seed=seed)
    for ex in ds:
        if keep_row(src, ex):
            yield ex


def stream_texts(src: DataSource, cfg: Config) -> Iterator[str]:
    min_chars = cfg.data.min_doc_chars
    for ex in stream_rows(src, cfg):
        text = ex.get(src.text_field)
        if text and len(text) >= min_chars:
            yield text


def _tokenize_doc(tok, text: str, max_tokens: int, sep_id: int) -> List[int]:
    # Cut very long documents in characters first so we never tokenize 1M chars.
    text = text[: max_tokens * 8]
    ids = tok(text, add_special_tokens=False)["input_ids"][:max_tokens]
    ids.append(sep_id)
    return ids


def _pack(buffer: List[int], seq_len: int, out: List[np.ndarray]) -> List[int]:
    n = len(buffer) // seq_len
    for i in range(n):
        out.append(np.asarray(buffer[i * seq_len:(i + 1) * seq_len], dtype=np.uint32))
    return buffer[n * seq_len:]


def build_source(src: DataSource, tok, cfg: Config, train_budget: int, eval_budget: int,
                 sep_id: int) -> Tuple[List[np.ndarray], List[np.ndarray], Dict]:
    L = cfg.data.seq_len
    train_seqs: List[np.ndarray] = []
    eval_seqs: List[np.ndarray] = []
    train_buf: List[int] = []
    eval_buf: List[int] = []
    n_docs = n_eval_docs = 0
    need_train = max(1, train_budget // L)
    need_eval = eval_budget // L
    if need_eval == 0 and eval_budget > 0:
        log.warning("%s: eval budget %d < seq_len %d -> no eval sequences for this slice; "
                    "raise data.eval_tokens", src.name, eval_budget, L)

    for text in stream_texts(src, cfg):
        ids = _tokenize_doc(tok, text, src.max_doc_tokens or cfg.data.max_doc_tokens, sep_id)
        n_docs += 1
        if len(eval_seqs) < need_eval:          # whole documents go to eval first
            eval_buf.extend(ids)
            n_eval_docs += 1
            eval_buf = _pack(eval_buf, L, eval_seqs)
        else:
            train_buf.extend(ids)
            train_buf = _pack(train_buf, L, train_seqs)
        if len(train_seqs) >= need_train and len(eval_seqs) >= need_eval:
            break
        if n_docs >= cfg.data.max_docs_per_source:
            log.warning("%s: hit max_docs_per_source=%d before filling its budget",
                        src.name, cfg.data.max_docs_per_source)
            break
        if n_docs % 500 == 0:
            log.info("  %s: %d docs | train %d/%d seq | eval %d/%d seq",
                     src.name, n_docs, len(train_seqs), need_train, len(eval_seqs), need_eval)

    train_seqs = train_seqs[:need_train]
    eval_seqs = eval_seqs[:need_eval]
    stats = {"docs": n_docs, "eval_docs": n_eval_docs,
             "train_seqs": len(train_seqs), "eval_seqs": len(eval_seqs),
             "train_tokens": len(train_seqs) * L, "eval_tokens": len(eval_seqs) * L}
    log.info("  %s done: %s", src.name, stats)
    return train_seqs, eval_seqs, stats


# --------------------------------------------------------------------------- #
def build_dataset(cfg: Config, tracker=None) -> Path:
    from .models import load_tokenizer

    if cfg.data.mode == "chat":
        from .chat_data import build_chat_dataset
        return build_chat_dataset(cfg, tracker)

    out = cfg.data_dir
    meta_path = out / "meta.json"
    if meta_path.exists() and not cfg.overwrite:
        meta = load_json(meta_path)
        log.info("data already built at %s (%d train / %d eval seqs). Set overwrite=True to rebuild.",
                 out, meta["n_train"], meta["n_eval"])
        return out
    out.mkdir(parents=True, exist_ok=True)

    tok = load_tokenizer(cfg.model.student_id, cfg.model.student_revision)
    sep_id = tok.convert_tokens_to_ids(cfg.data.doc_sep_token)
    if sep_id is None or sep_id == tok.unk_token_id:
        raise ValueError(f"doc_sep_token {cfg.data.doc_sep_token!r} not in tokenizer")

    weights = cfg.data.normalized_weights()
    slices = list(weights.keys())
    all_train, all_eval, tr_slice, ev_slice, per_source = [], [], [], [], {}
    for si, src in enumerate(cfg.data.active_sources()):
        w = weights[src.name]
        tb, eb = int(cfg.data.train_tokens * w), int(cfg.data.eval_tokens * w)
        log.info("source %-8s %-40s weight %.2f -> train %s tok, eval %s tok",
                 src.name, src.path, w, f"{tb:,}", f"{eb:,}")
        tr, ev, st = build_source(src, tok, cfg, tb, eb, sep_id)
        all_train += tr
        all_eval += ev
        tr_slice += [si] * len(tr)
        ev_slice += [si] * len(ev)
        per_source[src.name] = st

    L = cfg.data.seq_len
    train = np.stack(all_train) if all_train else np.zeros((0, L), np.uint32)
    evals = np.stack(all_eval) if all_eval else np.zeros((0, L), np.uint32)
    tr_slice = np.asarray(tr_slice, np.uint8)
    ev_slice = np.asarray(ev_slice, np.uint8)

    # Shuffle training sequences so slices are interleaved.
    perm = np.random.RandomState(cfg.seed).permutation(len(train))
    train, tr_slice = train[perm], tr_slice[perm]

    np.save(out / "train_ids.npy", train)
    np.save(out / "eval_ids.npy", evals)
    np.save(out / "train_slice.npy", tr_slice)
    np.save(out / "eval_slice.npy", ev_slice)
    np.save(out / "train_mask.npy", np.ones(train.shape, np.uint8))   # raw mode: every token is a target
    np.save(out / "eval_mask.npy", np.ones(evals.shape, np.uint8))

    meta = {
        "mode": "raw",
        "fingerprint": cfg.data_fingerprint(),
        "tokenizer": cfg.model.student_id,
        "seq_len": L,
        "slices": slices,
        "weights": weights,
        "n_train": int(len(train)),
        "n_eval": int(len(evals)),
        "train_tokens": int(train.size),
        "eval_tokens": int(evals.size),
        "per_source": per_source,
        "doc_sep_id": int(sep_id),
        "data_config": cfg.to_dict()["data"],
    }
    save_json(meta, meta_path)
    log.info("data written to %s | train %s tok | eval %s tok", out,
             f"{train.size:,}", f"{evals.size:,}")
    if tracker is not None:
        tracker.summary({"data/train_tokens": int(train.size), "data/eval_tokens": int(evals.size),
                         **{f"data/{k}_train_tokens": v["train_tokens"] for k, v in per_source.items()}})
    return out


def load_meta(cfg: Config) -> Dict:
    meta = load_json(cfg.data_dir / "meta.json")
    if meta is None:
        raise FileNotFoundError(f"no data at {cfg.data_dir}; run the build_data stage first")
    return meta


# --------------------------------------------------------------------------- #
def check_tokenizers(cfg: Config, n_samples: int = 20, strict: bool = True) -> Dict:
    """Teacher and student must produce identical token ids for logit KD."""
    from .models import load_tokenizer, teacher_source

    t_tok = load_tokenizer(*teacher_source(cfg))
    s_tok = load_tokenizer(cfg.model.student_id, cfg.model.student_revision)

    tv, sv = t_tok.get_vocab(), s_tok.get_vocab()
    only_t = sorted(set(tv) - set(sv))
    only_s = sorted(set(sv) - set(tv))
    id_mismatch = [k for k in set(tv) & set(sv) if tv[k] != sv[k]]

    texts = [
        "The gNB forwards the RRC Setup message to the UE over SRB0 after PRACH.",
        "5G NR uses OFDM with numerology mu, subcarrier spacing 15*2^mu kHz.",
        "Compute 3x + 7 = 22 => x = 5.",
    ]
    if cfg.data.mode == "chat":
        from .chat_data import check_student_template, render_prompt
        thinking = cfg.data.chat.thinking == "on"
        check_student_template(s_tok, thinking)
        msgs = [{"role": "user", "content": "What does the AMF do in the 5G core?"}]
        texts.append(render_prompt(s_tok, msgs, thinking) +
                     "<think>\nThe AMF handles access.\n</think>\n\nIt manages registration.<|im_end|>\n")
    try:
        src = next(s for s in cfg.data.active_sources() if s.kind in {"text", "passage", "synth"})
        it = stream_texts(src, cfg)
        for _ in range(n_samples):
            texts.append(next(it)[:4000])
    except StopIteration:
        pass
    except Exception as e:  # network trouble should not block the check
        log.warning("could not stream sample texts for tokenizer check: %s", e)

    enc_mismatch = 0
    for t in texts:
        if t_tok(t, add_special_tokens=False)["input_ids"] != s_tok(t, add_special_tokens=False)["input_ids"]:
            enc_mismatch += 1

    report = {
        "teacher_vocab": len(tv), "student_vocab": len(sv),
        "only_in_teacher": only_t[:20], "only_in_student": only_s[:20],
        "id_mismatches": len(id_mismatch), "texts_checked": len(texts),
        "encoding_mismatches": enc_mismatch,
    }
    ok = not id_mismatch and enc_mismatch == 0
    report["ok"] = ok
    log.info("tokenizer check: %s", report)
    if strict and not ok:
        raise RuntimeError("teacher and student tokenizers differ; logit KD is not valid")
    return report
