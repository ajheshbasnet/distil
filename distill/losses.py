"""Top-k logit distillation losses.

Shapes inside one chunk (after the one-position shift):
    s_logits : [B, C, V]   student logits (fp32)
    t_ids    : [B, C, K]   teacher's top-k token ids (int64)
    t_logp   : [B, C, K]   teacher log-probs of those ids, normalized over the FULL vocab (T=1)
    labels   : [B, C]      real next token
    mask     : [B, C]      1 = position counts

Losses return SUMS over masked positions; the caller divides by the token count
so that chunking does not change the result.
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F

_EPS = 1e-6


def _log1m_exp(logsum: torch.Tensor) -> torch.Tensor:
    """log(1 - exp(x)) for x <= 0, stable; clamped so the tail bin is never exactly 0."""
    x = logsum.clamp(max=-_EPS)
    return torch.where(x > -0.6931, torch.log(-torch.expm1(x)), torch.log1p(-torch.exp(x)))


def kd_chunk(s_logits: torch.Tensor, t_ids: torch.Tensor, t_logp: torch.Tensor,
             labels: torch.Tensor, mask: torch.Tensor, loss_type: str,
             temperature: float) -> Dict[str, torch.Tensor]:
    s_logits = s_logits.float()
    t_logp = t_logp.float()
    mask = mask.float()
    T = float(temperature)

    s_logp_T1 = F.log_softmax(s_logits, dim=-1)                       # for CE / agreement
    ce = -(s_logp_T1.gather(-1, labels.unsqueeze(-1)).squeeze(-1))   # [B, C]

    if loss_type == "topk_tail":
        # K teacher tokens + one bin for the rest of the vocabulary. Exact at T=1.
        s_k = s_logp_T1.gather(-1, t_ids)                             # [B, C, K]
        t_p = t_logp.exp()
        t_tail = _log1m_exp(torch.logsumexp(t_logp, -1))              # [B, C]
        s_tail = _log1m_exp(torch.logsumexp(s_k, -1))
        kl = (t_p * (t_logp - s_k)).sum(-1) + t_tail.exp() * (t_tail - s_tail)
    elif loss_type == "topk_renorm":
        # Both distributions renormalized over the teacher's top-k, at temperature T.
        t_lp = F.log_softmax(t_logp / T, dim=-1)
        s_k = (s_logits / T).gather(-1, t_ids)
        s_lp = F.log_softmax(s_k, dim=-1)
        kl = (t_lp.exp() * (t_lp - s_lp)).sum(-1) * (T * T)
    elif loss_type == "topk_fullnorm":
        # Teacher renormalized over top-k; student normalized over the full vocab.
        t_lp = F.log_softmax(t_logp / T, dim=-1)
        s_lp = F.log_softmax(s_logits / T, dim=-1).gather(-1, t_ids)
        kl = (t_lp.exp() * (t_lp - s_lp)).sum(-1) * (T * T)
    else:
        raise ValueError(loss_type)

    with torch.no_grad():
        s_top1 = s_logits.argmax(-1)
        agree = (s_top1 == t_ids[..., 0]).float()                     # top-1 agreement with teacher
        acc = (s_top1 == labels).float()

    return {
        "kd_sum": (kl * mask).sum(),
        "ce_sum": (ce * mask).sum(),
        "agree_sum": (agree * mask).sum(),
        "acc_sum": (acc * mask).sum(),
        "n": mask.sum(),
    }


def ce_chunk(s_logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> Dict[str, torch.Tensor]:
    s_logits = s_logits.float()
    mask = mask.float()
    ce = F.cross_entropy(s_logits.flatten(0, 1), labels.flatten(), reduction="none").view_as(labels)
    acc = (s_logits.argmax(-1) == labels).float()
    return {"ce_sum": (ce * mask).sum(), "acc_sum": (acc * mask).sum(), "n": mask.sum()}
