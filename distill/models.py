"""Loading teacher and student, with any quantization backend, plus LoRA."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import torch

from .config import Config, LoraSettings, QuantConfig
from .utils import count_params, gpu_mem, load_json, log, resolve_dtype


# --------------------------------------------------------------------------- #
def _dtype_kwarg() -> str:
    """transformers >= 4.56 renamed `torch_dtype` to `dtype`."""
    import transformers
    from packaging import version
    return "dtype" if version.parse(transformers.__version__) >= version.parse("4.56.0") else "torch_dtype"


def build_quantization_config(q: QuantConfig, compute_dtype: torch.dtype):
    m = q.method.lower()
    if m == "none":
        return None
    if not torch.cuda.is_available():
        raise RuntimeError(f"quantization method {m!r} needs a CUDA GPU")
    if m == "bnb4":
        from transformers import BitsAndBytesConfig
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=q.bnb_quant_type,
            bnb_4bit_use_double_quant=q.double_quant,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    if m == "bnb8":
        from transformers import BitsAndBytesConfig
        return BitsAndBytesConfig(load_in_8bit=True)
    if m == "hqq":
        try:
            import hqq  # noqa: F401
        except ImportError as e:
            raise ImportError("method='hqq' needs `pip install hqq`") from e
        from transformers import HqqConfig
        return HqqConfig(nbits=q.bits, group_size=q.hqq_group_size)
    raise ValueError(m)


def _device_map(cfg: Config):
    if not torch.cuda.is_available():
        return None
    return {"": 0} if cfg.model.device_map == "single" else "auto"


def _is_prequantized(path: str) -> bool:
    c = load_json(Path(path) / "config.json", default={}) or {}
    return "quantization_config" in c


def teacher_source(cfg: Config) -> Tuple[str, Optional[str]]:
    """Local copy if present (bf16 shrink or pre-quantized), otherwise the Hub id."""
    d = cfg.model.teacher_local_dir
    if d and (Path(d) / "config.json").exists():
        return str(Path(d)), None
    return cfg.model.teacher_id, cfg.model.teacher_revision


# --------------------------------------------------------------------------- #
def load_tokenizer(name_or_path: str, revision: Optional[str] = None):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name_or_path, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def _load_causal_lm(path: str, revision: Optional[str], q: QuantConfig, cfg: Config,
                    weight_dtype: Optional[torch.dtype] = None):
    from transformers import AutoModelForCausalLM

    compute_dtype = resolve_dtype(q.compute_dtype)
    kwargs = {
        "revision": revision,
        _dtype_kwarg(): weight_dtype or compute_dtype,
        "attn_implementation": cfg.model.attn_implementation,
        "low_cpu_mem_usage": True,
    }
    dm = _device_map(cfg)
    if dm is not None:
        kwargs["device_map"] = dm
    if _is_prequantized(path):
        log.info("loading pre-quantized weights from %s (quant config read from disk)", path)
    else:
        qc = build_quantization_config(q, compute_dtype)
        if qc is not None:
            kwargs["quantization_config"] = qc
    log.info("loading %s  [%s, compute=%s]", path, q.tag(), str(compute_dtype).replace("torch.", ""))
    model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    if dm is None and torch.cuda.is_available():
        model.to("cuda")
    return model


# --------------------------------------------------------------------------- #
def load_teacher(cfg: Config):
    path, rev = teacher_source(cfg)
    model = _load_causal_lm(path, rev, cfg.model.teacher_quant, cfg)
    model.eval()
    model.requires_grad_(False)
    model.config.use_cache = False
    log.info("teacher ready | %s", {k: round(v, 2) for k, v in gpu_mem().items()})
    return model


def load_student(cfg: Config, for_training: bool = True, adapter_dir: Optional[str] = None,
                 weights_dir: Optional[str] = None):
    """Student in one of three set-ups:

    * quantized + LoRA (QLoRA)          -> pilot
    * full precision + LoRA             -> cheap but no quant noise
    * full precision, full weights      -> full run (fp32 master weights + autocast)

    `adapter_dir` loads a trained LoRA adapter, `weights_dir` loads full trained weights.
    For training, `cfg.model.init_from` continues from an earlier run's final adapter / weights.
    """
    mc = cfg.model
    q = mc.student_quant
    full_ft = (not q.is_quantized) and (not mc.lora.enabled)

    weight_dtype = None
    if full_ft and for_training:
        weight_dtype = resolve_dtype(mc.full_ft_master_dtype)

    init = mc.init_from if (for_training and adapter_dir is None and weights_dir is None) else None
    if init and not (Path(init) / ("adapter_config.json" if mc.lora.enabled else "config.json")).exists():
        raise FileNotFoundError(f"model.init_from={init} has no trained {'adapter' if mc.lora.enabled else 'model'}; "
                                "finish the earlier phase first")
    if init:
        log.info("starting from %s", init)
        if full_ft:
            weights_dir = init

    src = weights_dir or mc.student_id
    rev = None if weights_dir else mc.student_revision
    model = _load_causal_lm(src, rev, q, cfg, weight_dtype=weight_dtype)
    model.config.use_cache = False

    if adapter_dir is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=for_training)
    elif for_training and mc.lora.enabled:
        model = _attach_lora(model, mc.lora, q, cfg.train.grad_checkpointing, init)

    if for_training:
        if cfg.train.grad_checkpointing and not q.is_quantized:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if mc.lora.enabled:
                model.enable_input_require_grads()
        model.train()
    else:
        model.eval()
        model.requires_grad_(False)

    stats = count_params(model)
    log.info("student ready | trainable %.2fM / %.2fM params | %s",
             stats["params_trainable"] / 1e6, stats["params_total"] / 1e6,
             {k: round(v, 2) for k, v in gpu_mem().items()})
    return model


def _attach_lora(model, lora: LoraSettings, q: QuantConfig, grad_ckpt: bool, init_dir: Optional[str] = None):
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    if q.is_quantized:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=grad_ckpt,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    if init_dir:
        return PeftModel.from_pretrained(model, init_dir, is_trainable=True)
    lc = LoraConfig(
        r=lora.r,
        lora_alpha=lora.alpha,
        lora_dropout=lora.dropout,
        target_modules=lora.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lc)
    return model


# --------------------------------------------------------------------------- #
def body_and_head(model):
    """Split a causal LM into (decoder that returns hidden states, lm_head).

    Running the head ourselves lets us compute logits a chunk of positions at a
    time, so a [seq, 151936] logits tensor never has to exist in full.
    """
    base = model
    if hasattr(base, "get_base_model"):
        base = base.get_base_model()
    body = base.get_decoder() if hasattr(base, "get_decoder") else base.model
    head = base.get_output_embeddings()
    return body, head


def save_quantized_teacher(cfg: Config, out_dir: str) -> str:
    """Load the teacher with its quant config and save the quantized weights
    (bnb4 14B ~ 9-10 GB on disk instead of 28 GB bf16 / 59 GB fp32)."""
    model = load_teacher(cfg)
    tok = load_tokenizer(*teacher_source(cfg))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    log.info("saved quantized teacher -> %s", out_dir)
    del model
    return out_dir
