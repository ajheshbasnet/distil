"""All tunable settings for the distillation pipeline.

Every knob lives in one of the dataclasses below. The notebook builds a `Config`
from plain Python variables; the CLI (`run_distill.py`) loads one from JSON and
applies dotted overrides such as `train.lr=1e-4`.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# --------------------------------------------------------------------------- #
# Quantization
# --------------------------------------------------------------------------- #
@dataclass
class QuantConfig:
    """How one model is quantized when it is loaded.

    method:
        "none" -> no quantization (weights in `compute_dtype`, or fp32 master
                  weights for a full-weight student)
        "bnb8" -> bitsandbytes LLM.int8 (8 bit)
        "bnb4" -> bitsandbytes 4 bit (nf4 / fp4), QLoRA style
        "hqq"  -> HQQ, calibration-free, supports 1 / 2 / 3 / 4 / 8 bits.
                  This is the way to go *below* 4 bit.
    """

    method: str = "bnb4"
    bits: int = 4
    bnb_quant_type: str = "nf4"          # nf4 | fp4
    double_quant: bool = True            # bnb4 only: quantize the quant constants too
    hqq_group_size: int = 64             # hqq only: smaller = more accurate, more memory
    compute_dtype: str = "auto"          # auto | bf16 | fp16 | fp32

    def validate(self, role: str) -> None:
        m = self.method.lower()
        if m not in {"none", "bnb4", "bnb8", "hqq"}:
            raise ValueError(f"{role}.quant.method must be none|bnb4|bnb8|hqq, got {self.method!r}")
        if m == "bnb4" and self.bits != 4:
            raise ValueError(f"{role}: bnb4 means 4 bits; use method='hqq' for {self.bits} bits")
        if m == "bnb8" and self.bits != 8:
            raise ValueError(f"{role}: bnb8 means 8 bits")
        if m == "hqq" and self.bits not in {1, 2, 3, 4, 8}:
            raise ValueError(f"{role}: hqq supports bits in 1,2,3,4,8 (got {self.bits})")
        if self.bnb_quant_type not in {"nf4", "fp4"}:
            raise ValueError(f"{role}: bnb_quant_type must be nf4 or fp4")

    @property
    def is_quantized(self) -> bool:
        return self.method.lower() != "none"

    def tag(self) -> str:
        m = self.method.lower()
        if m == "none":
            return "fullprec"
        if m == "bnb4":
            return f"bnb4-{self.bnb_quant_type}"
        if m == "bnb8":
            return "bnb8"
        return f"hqq{self.bits}-g{self.hqq_group_size}"


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
@dataclass
class LoraSettings:
    enabled: bool = True                 # forced on when the student is quantized
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj",
                                 "gate_proj", "up_proj", "down_proj"]
    )


@dataclass
class ModelConfig:
    teacher_id: str = "farbodtavakkoli/OTel-LLM-14B-IT"
    student_id: str = "Qwen/Qwen3-4B-Base"
    # If this folder exists and holds a config.json, the teacher is loaded from
    # here instead of the Hub (e.g. the bf16 copy made by `shrink_teacher`, or a
    # pre-quantized copy saved with `save_quantized_teacher`).
    teacher_local_dir: Optional[str] = None
    teacher_revision: Optional[str] = None
    student_revision: Optional[str] = None
    # Start training from an earlier run's final adapter / weights (phase 2 starts from phase 1).
    init_from: Optional[str] = None

    teacher_quant: QuantConfig = field(default_factory=lambda: QuantConfig(method="bnb4", bits=4))
    student_quant: QuantConfig = field(default_factory=lambda: QuantConfig(method="bnb4", bits=4))
    lora: LoraSettings = field(default_factory=LoraSettings)

    attn_implementation: str = "sdpa"    # sdpa | eager | flash_attention_2
    # dtype of trainable weights when the student is NOT quantized and NOT LoRA
    # (full-weight training). fp32 master weights + autocast is the safe choice.
    full_ft_master_dtype: str = "fp32"   # fp32 | bf16
    device_map: str = "single"           # single (cuda:0) | auto


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@dataclass
class DataSource:
    """One slice of the mix. `weight` is its share of the token budget."""

    name: str
    path: str
    weight: float
    config: Optional[str] = None
    split: str = "train"
    text_field: str = "text"
    enabled: bool = True
    # Optional row filter, e.g. {"language": ["English"]}. Rows whose field value
    # is not in the list are skipped.
    filters: Dict[str, List[str]] = field(default_factory=dict)
    # Optional numeric lower bounds, e.g. {"token_count": 150, "date": 2015}. Rows whose
    # value is missing or below the bound are skipped (dates compare on their year).
    min_values: Dict[str, float] = field(default_factory=dict)
    max_doc_tokens: Optional[int] = None  # per-slice cut for long documents (None = data.max_doc_tokens)

    # ---- chat mode only ---- #
    # kind: "text"     raw documents (raw mode, or a raw-text slice in chat mode)
    #       "messages" a list of {role, content}; prompt = turns before the first
    #                  assistant turn, answer = that assistant turn
    #       "qa"       prompt_field -> answer_field
    #       "passage"  a raw document wrapped in an instruction (ChatConfig.passage_prompts);
    #                  needs answer_source="teacher"
    #       "synth"    the teacher reads a document passage and writes question-answer pairs
    #                  (ChatConfig.synth); the student is trained on question -> answer only
    kind: str = "text"
    prompt_field: str = "prompt"
    answer_field: str = "completion"
    messages_field: str = "messages"
    answer_source: str = "dataset"       # dataset (teacher-forced KD) | teacher (teacher writes the answer)
    system_prompt: Optional[str] = None
    # Explicit files inside the repo, when the repo holds other json/parquet files
    # that `datasets` would otherwise try to read (e.g. OTel-LLM's croissant.json).
    data_files: Optional[Any] = None


TCC_PATH = "GSMA/Telco-Common-Corpus"

TCC_GROUPS: Dict[str, Tuple[float, List[str]]] = {
    "tcc_3gpp":    (0.54, ["3GPP-TSG"]),
    "tcc_patents": (0.17, ["USPTO", "EPO"]),
    "tcc_ietf":    (0.20, ["IETF-RFCs", "IETF-Drafts"]),
    "tcc_other":   (0.09, ["IEEE-Access", "OpenAlex", "Wikipedia-Telecom", "Wikidata-Telecom",
                           "IETF-Mail-Daily", "IETF-Proceedings"]),
}
TCC_FILTERS: Dict[str, List[str]] = {"language": ["English"]}
TCC_MIN_VALUES: Dict[str, float] = {"token_count": 150}
TCC_DOC_TOKENS: Dict[str, int] = {"tcc_patents": 2048}

SYNTH_GROUPS: Dict[str, Tuple[float, List[str]]] = {
    "tcc_qa_3gpp":    (0.45, ["3GPP-TSG"]),
    "tcc_qa_ietf":    (0.25, ["IETF-RFCs", "IETF-Drafts"]),
    "tcc_qa_patents": (0.08, ["USPTO", "EPO"]),
    "tcc_qa_other":   (0.07, ["IEEE-Access", "OpenAlex", "Wikipedia-Telecom", "IETF-Proceedings"]),
}

TELECOM_GROUP_PREFIX = "tcc_"


def tcc_sources(groups: Optional[Dict[str, Tuple[float, List[str]]]] = None,
                extra_filters: Optional[Dict[str, List[str]]] = None,
                kind: str = "text") -> List[DataSource]:
    """One slice per TCC collection group (filter on `collection`)."""
    out = []
    for name, (weight, collections) in (groups or TCC_GROUPS).items():
        out.append(DataSource(name, TCC_PATH, weight, kind=kind,
                              filters={"collection": list(collections), **TCC_FILTERS, **(extra_filters or {})},
                              min_values=dict(TCC_MIN_VALUES), max_doc_tokens=TCC_DOC_TOKENS.get(name)))
    return out


def raw_sources() -> List[DataSource]:
    """Phase 1, raw mode (Base student): TCC documents only."""
    return tcc_sources()


def chat_sources() -> List[DataSource]:
    """Phase 1, chat mode (instruct / hybrid student): TCC documents only, as raw text
    (KD on every token). Sized by data.train_tokens."""
    return tcc_sources()


def phase2_sources() -> List[DataSource]:
    """Phase 2 (answering): teacher-written telecom Q&A from TCC passages, plus a little raw
    TCC so phase-1 knowledge is kept. Telecom only."""
    replay = {"tcc_3gpp": (0.08, TCC_GROUPS["tcc_3gpp"][1]), "tcc_ietf": (0.07, TCC_GROUPS["tcc_ietf"][1])}
    return tcc_sources(SYNTH_GROUPS, kind="synth") + tcc_sources(replay)


_default_sources = raw_sources


@dataclass
class GenerationSettings:
    """Teacher answer generation (answer_source="teacher")."""
    batch_size: int = 8
    max_new_tokens: int = 512            # thinking on: use 1024-2048
    do_sample: bool = True
    temperature: float = 0.7             # Qwen3 recommends 0.7/0.8/20 (non-thinking), 0.6/0.95/20 (thinking)
    top_p: float = 0.8
    top_k: int = 20
    drop_truncated: bool = True          # drop answers that hit max_new_tokens without finishing


SYNTH_PROMPT = """You are building a question-answer training set for telecom engineers.

Below is an excerpt from a telecommunications document ({collection}, {identifier}).

<excerpt>
{passage}
</excerpt>

Write {n} question-answer pairs about the technical knowledge in this excerpt.
Rules:
- Each question must make sense on its own, without the excerpt: name the protocol, specification, procedure, network entity or parameter it is about. Never write "the excerpt", "the text", "this document", "the passage" or "the author".
- Each answer must be correct according to the excerpt, complete, and 1 to 5 sentences long. Explain, do not just quote.
- Ask about technical facts: procedures, message flows, parameters, values, definitions, reasons. Skip references, meeting logistics, change-request bookkeeping and legal text.
- If the excerpt has no technical content, write only: NONE

Format exactly:
Q1: ...
A1: ...
Q2: ...
A2: ..."""


@dataclass
class SynthSettings:
    """Teacher-written Q&A from document passages (kind="synth")."""
    qa_per_passage: int = 3
    passage_tokens: int = 700            # window of the document shown to the teacher
    min_passage_tokens: int = 150
    oversample: float = 1.5              # extra passages to cover NONE / rejected pairs
    batch_size: int = 8
    max_new_tokens: int = 768
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    prompt: str = SYNTH_PROMPT


@dataclass
class ChatConfig:
    thinking: str = "off"                # off | on   (on: only for hybrid-thinking students)
    train_examples: int = 400            # total training conversations across slices
    eval_examples: int = 40              # held-out conversations
    max_prompt_tokens: int = 768         # longer prompts are skipped
    max_answer_tokens: int = 768         # longer dataset answers are skipped (never cut)
    pack: bool = True                    # several conversations per sequence (never split one)
    oversample: float = 1.3              # collect extra prompts to cover drops
    generation: GenerationSettings = field(default_factory=GenerationSettings)
    synth: SynthSettings = field(default_factory=SynthSettings)
    passage_prompts: List[str] = field(default_factory=lambda: [
        "Read the following excerpt from a telecommunications document and explain its main "
        "technical points clearly.\n\n{passage}",
        "Summarize the following telecom text for a network engineer, keeping all key terms "
        "and numbers.\n\n{passage}",
        "Based only on the text below, write two questions a telecom engineer might ask and "
        "answer them.\n\n{passage}",
    ])


@dataclass
class DataConfig:
    # raw : documents packed for continued pre-training (Base student). Budget in tokens.
    # chat: conversations rendered with the STUDENT's chat template, loss only on the
    #       assistant answer (instruct / hybrid-thinking student). Budget in examples.
    mode: str = "raw"
    sources: List[DataSource] = field(default_factory=_default_sources)
    chat: ChatConfig = field(default_factory=ChatConfig)
    # ---- size of the sample: the main "how much data" knobs ---- #
    train_tokens: int = 500_000          # total packed training tokens across all slices
    eval_tokens: int = 65_536            # total held-out tokens (whole documents)
    max_docs_per_source: int = 50_000    # hard safety cap while streaming
    # ---- document handling ---- #
    seq_len: int = 1024
    max_doc_tokens: int = 4096           # long docs (patents, papers) are cut here
    min_doc_chars: int = 200
    doc_sep_token: str = "<|endoftext|>"
    shuffle_buffer: int = 2_000          # streaming shuffle buffer (docs held in RAM)
    streaming: bool = True               # never download the full datasets

    def validate(self) -> None:
        if self.mode not in {"raw", "chat"}:
            raise ValueError("data.mode must be raw|chat")
        if self.chat.thinking not in {"off", "on"}:
            raise ValueError("data.chat.thinking must be off|on")
        for s in self.active_sources():
            if self.mode == "raw" and s.kind != "text":
                raise ValueError(f"raw mode needs kind='text' sources; {s.name} is {s.kind!r}")
            if self.mode == "chat" and s.kind == "text":
                continue
            if self.mode == "chat" and s.kind == "synth":
                if self.chat.thinking == "on":
                    raise ValueError(f"{s.name}: synth Q&A has no reasoning traces; use thinking='off'")
                continue
            if self.mode == "chat":
                if s.kind not in {"messages", "qa", "passage"}:
                    raise ValueError(f"chat mode needs kind text|messages|qa|passage|synth; {s.name} is {s.kind!r}")
                if s.answer_source not in {"dataset", "teacher"}:
                    raise ValueError(f"{s.name}: answer_source must be dataset|teacher")
                if s.kind == "passage" and s.answer_source != "teacher":
                    raise ValueError(f"{s.name}: passage sources need answer_source='teacher'")
                if self.chat.thinking == "on" and s.answer_source != "teacher":
                    raise ValueError(f"{s.name}: thinking='on' needs answer_source='teacher' "
                                     "(datasets have no reasoning traces)")

    def needs_teacher_answers(self) -> bool:
        return self.mode == "chat" and any(s.kind == "synth" or (s.answer_source == "teacher" and s.kind != "text")
                                           for s in self.active_sources())

    def active_sources(self) -> List[DataSource]:
        srcs = [s for s in self.sources if s.enabled and s.weight > 0]
        if not srcs:
            raise ValueError("no enabled data sources")
        return srcs

    def normalized_weights(self) -> Dict[str, float]:
        srcs = self.active_sources()
        total = sum(s.weight for s in srcs)
        return {s.name: s.weight / total for s in srcs}


# --------------------------------------------------------------------------- #
# Teacher cache
# --------------------------------------------------------------------------- #
@dataclass
class CacheConfig:
    top_k: int = 64
    batch_size: int = 2                  # sequences per teacher forward
    logits_chunk: int = 256              # positions per lm_head call (limits memory)
    splits: List[str] = field(default_factory=lambda: ["train", "eval"])


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    kd_mode: str = "offline"             # offline (cached teacher) | online (teacher in memory)
    # topk_tail    : k teacher tokens + 1 "everything else" bin; exact teacher probs (needs T=1)
    # topk_renorm  : teacher and student both renormalized over teacher's top-k (any T)
    # topk_fullnorm: student log-probs over full vocab, teacher renormalized over top-k
    loss_type: str = "topk_tail"
    alpha: float = 0.5                   # weight of KD loss; (1 - alpha) goes to CE
    temperature: float = 1.0

    lr: float = 2e-4
    weight_decay: float = 0.0
    scheduler: str = "cosine"            # any transformers.get_scheduler name
    warmup_ratio: float = 0.03
    optimizer: str = "paged_adamw_8bit"  # adamw | adamw_8bit | paged_adamw_8bit
    adam_betas: List[float] = field(default_factory=lambda: [0.9, 0.95])

    epochs: int = 1
    max_steps: int = 0                   # >0 overrides epochs
    micro_batch_size: int = 1
    grad_accum: int = 8
    max_grad_norm: float = 1.0
    grad_checkpointing: bool = True
    loss_chunk_size: int = 256           # positions per lm_head+loss chunk (0 = no chunking)

    log_every: int = 5
    eval_every: int = 50
    eval_max_batches: int = 32
    save_every: int = 100
    save_total_limit: int = 2
    resume: bool = True

    def validate(self) -> None:
        if self.kd_mode not in {"offline", "online"}:
            raise ValueError("train.kd_mode must be offline|online")
        if self.loss_type not in {"topk_tail", "topk_renorm", "topk_fullnorm"}:
            raise ValueError("train.loss_type must be topk_tail|topk_renorm|topk_fullnorm")
        if self.loss_type == "topk_tail" and abs(self.temperature - 1.0) > 1e-6:
            raise ValueError("topk_tail needs temperature=1.0; use topk_renorm for T != 1")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("train.alpha must be in [0, 1]")
        if self.optimizer not in {"adamw", "adamw_8bit", "paged_adamw_8bit"}:
            raise ValueError("train.optimizer must be adamw|adamw_8bit|paged_adamw_8bit")


# --------------------------------------------------------------------------- #
# Telecom benchmark
# --------------------------------------------------------------------------- #
@dataclass
class BenchConfig:
    """Multiple-choice telecom benchmark (GSMA Open-Telco ot-lite), scored by the
    likelihood of each option number. Options are shuffled with a fixed seed."""
    path: str = "GSMA/ot-lite"
    tasks: List[str] = field(default_factory=lambda: ["teleqna", "oranbench", "srsranbench", "sixg_bench"])
    limit: int = 0                       # questions per task (0 = all)
    batch_size: int = 8
    teacher: bool = True                 # also score the teacher (upper bound)


# --------------------------------------------------------------------------- #
# Tracking
# --------------------------------------------------------------------------- #
@dataclass
class WandbConfig:
    enabled: bool = False
    project: str = "otel-distill"
    entity: Optional[str] = None
    run_name: Optional[str] = None       # defaults to Config.run_name
    group: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    notes: Optional[str] = None
    mode: str = "online"                 # online | offline | disabled
    log_artifacts: bool = False          # upload final adapter / model as an artifact
    log_samples: bool = True             # log generation samples as a table


# --------------------------------------------------------------------------- #
# Top level
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    run_name: str = "pilot"
    work_dir: str = "./work"
    seed: int = 42
    overwrite: bool = False              # rebuild data / cache even if present

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    bench: BenchConfig = field(default_factory=BenchConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)

    # ---------------- paths ---------------- #
    @property
    def root(self) -> Path:
        return Path(self.work_dir).expanduser()

    @property
    def data_dir(self) -> Path:
        """Packed token data. Shared by runs that use the same data settings."""
        return self.root / "data" / f"{self.data_fingerprint()}"

    @property
    def cache_dir(self) -> Path:
        """Teacher top-k cache. Depends on data + teacher + quantization + k."""
        return self.data_dir / f"teacher_{self.teacher_fingerprint()}"

    @property
    def run_dir(self) -> Path:
        return self.root / "runs" / self.run_name

    # ---------------- fingerprints ---------------- #
    def data_fingerprint(self) -> str:
        d = asdict(self.data)
        d["student_tokenizer"] = self.model.student_id
        d["seed"] = self.seed
        if self.data.needs_teacher_answers():
            d["answer_teacher"] = [self.model.teacher_id, asdict(self.model.teacher_quant)]
        return "data-" + _short_hash(d)

    def teacher_fingerprint(self) -> str:
        d = {
            "teacher": self.model.teacher_id,
            "rev": self.model.teacher_revision,
            "quant": asdict(self.model.teacher_quant),
            "k": self.cache.top_k,
        }
        return f"{self.model.teacher_quant.tag()}-k{self.cache.top_k}-{_short_hash(d)}"

    # ---------------- validation / io ---------------- #
    def validate(self) -> "Config":
        self.model.teacher_quant.validate("teacher")
        self.model.student_quant.validate("student")
        self.train.validate()
        self.data.validate()
        if self.model.student_quant.is_quantized and not self.model.lora.enabled:
            # A quantized weight cannot take gradient updates directly.
            self.model.lora.enabled = True
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: Optional[Path] = None) -> Path:
        path = Path(path) if path else self.run_dir / "config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Config":
        return _from_dict(cls, d)

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def override(self, overrides: Dict[str, Any]) -> "Config":
        """Apply dotted overrides, e.g. {"train.lr": 1e-4, "model.teacher_quant.bits": 2}."""
        for key, value in overrides.items():
            obj = self
            parts = key.split(".")
            for p in parts[:-1]:
                obj = getattr(obj, p)
            if not hasattr(obj, parts[-1]):
                raise KeyError(f"unknown config key: {key}")
            setattr(obj, parts[-1], value)
        return self

    def copy(self) -> "Config":
        return copy.deepcopy(self)


def _short_hash(obj: Any) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:10]


def _from_dict(cls, d: Dict[str, Any]):
    kwargs = {}
    for f in fields(cls):
        if f.name not in d:
            continue
        v = d[f.name]
        ftype = f.type if not isinstance(f.type, str) else _resolve_type(cls, f.name)
        if ftype is not None and is_dataclass(ftype) and isinstance(v, dict):
            v = _from_dict(ftype, v)
        elif f.name == "sources" and isinstance(v, list):
            v = [DataSource(**s) if isinstance(s, dict) else s for s in v]
        kwargs[f.name] = v
    return cls(**kwargs)


_NESTED = {
    (Config, "model"): ModelConfig,
    (Config, "data"): DataConfig,
    (DataConfig, "chat"): ChatConfig,
    (ChatConfig, "generation"): GenerationSettings,
    (ChatConfig, "synth"): SynthSettings,
    (Config, "bench"): BenchConfig,
    (Config, "cache"): CacheConfig,
    (Config, "train"): TrainConfig,
    (Config, "wandb"): WandbConfig,
    (ModelConfig, "teacher_quant"): QuantConfig,
    (ModelConfig, "student_quant"): QuantConfig,
    (ModelConfig, "lora"): LoraSettings,
}


def _resolve_type(cls, name):
    return _NESTED.get((cls, name))
