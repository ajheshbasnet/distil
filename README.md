# OTel-LLM-14B-IT → Qwen3-4B: top-k logit distillation for telecom

The goal is a **4B model with the telecom knowledge of a 14B model**. The 14B teacher,
`farbodtavakkoli/OTel-LLM-14B-IT`, knows telecom well but is expensive to serve. A
Qwen3-4B student is trained to match the teacher's next-token probabilities, in **one training
run on telecom Q&A**:

1. The teacher reads a passage from a telecom document (3GPP, IETF, patents, papers; GSMA
   Telco-Common-Corpus) and writes **one** question–answer pair about it.
2. The student is trained on question → answer, without the passage, copying the teacher's
   probabilities on the answer.

The evaluation compares the distilled student with the base student on held-out telecom Q&A.
**All training data is telecom.**

- `distill.ipynb` holds every knob and runs one stage per cell. Open it in Colab and press **Run all**.
- `distill/` holds the code as plain `.py` files.
- `run_distill.py` runs the same stages from a terminal.

Contents: [Quick start](#quick-start) · [Models](#models) · [Data](#data) ·
[Distillation process](#distillation-process) · [Telecom Q&A](#telecom-qa) ·
[Evaluation](#evaluation) ·
[Dry run and full run](#dry-run-and-full-run) · [Knobs](#knobs) ·
[Platforms and disk](#platforms-and-disk) · [Files](#files) · [CLI](#cli)

---

## Quick start

1. Open `distill.ipynb` in Colab (`REPO_URL` already points to this repo) and choose a GPU runtime.
2. Nothing to set up: all models and datasets are public, and wandb logging is on by default
   (key in `distill/keys.py`). Graphs appear in the wandb project `otel-distill`.
3. The size is the first knob. The default `DATA_FRACTION = 0.02` is a pilot (1,040 train / 104
   eval telecom Q&A pairs); `0.0001` is a quick dry run (24 / 8); `1.0` is the full run (52,000).
4. **Runtime → Run all.** Nothing else to change. This writes the Q&A, caches the teacher,
   trains, and evaluates distilled vs base. Each stage resumes after a disconnect: run all again
   and finished work is skipped.

---

## Models

| Role | Model | Notes |
|---|---|---|
| Teacher | `farbodtavakkoli/OTel-LLM-14B-IT` | Qwen3 14B, telecom fine-tune, hybrid chat template (adds an empty `<think></think>` block before answers). Stored as 13 fp32 `.bin` shards, **59 GB**. |
| Student (default) | `Qwen/Qwen3-4B-Instruct-2507` | `STUDENT = "instruct"`. Chat model without a thinking mode. |
| Student (option) | `Qwen/Qwen3-4B` | `STUDENT = "hybrid"`. Chat model, used with thinking off. |

Training is on chat Q&A, so the student needs a chat template. `Qwen3-4B-Base` isn't offered in
the notebook. The library still supports raw-text mode for it (see [CLI](#cli)).

**Why these models can be distilled at the logit level:** logit KD compares the two models'
predictions for the same token, so both must split text into exactly the same tokens.
- **Tokenizer:** teacher and student are both Qwen3 with the same tokenizer: 151,669 tokens,
  0 mismatches on the check, 151,936 embedding rows. Stage 1 checks this on every run.
- **Chat templates:** they differ only in the teacher's empty `<think>\n\n</think>\n\n` before
  each answer. The teacher is given that block on its side, and its outputs are mapped back to
  the student's positions (`teacher_cache.teacher_answer_prefix`). The student never sees or
  learns it.

**Precision and quantization** (`QUANT_METHOD`, same for both models):

| `QUANT_METHOD` | What | When |
|---|---|---|
| `bnb4` (default) | bitsandbytes 4-bit nf4, LoRA on the student (QLoRA) | dry run, small GPUs |
| `bnb8` | bitsandbytes 8-bit | more accuracy, more memory |
| `none` | full precision, full-weight training possible | full run on A100/H100 |

- **Compute dtype:** bf16 on GPUs that support it (L4, A100, H100). On T4 and P100 both models
  compute in **fp32**, because fp16 overflows in the 14B teacher.
- **HQQ (1–3 bit):** doesn't load on transformers 5, which Colab uses, so 4 bit is the lowest
  that works.

---

## Data

**Telecom only.** Every slice comes from GSMA Telco-Common-Corpus (TCC). There is no general
chat, math or web text in the mix.

### Sources and mix

| Slice | Weight | TCC collections | Used as |
|---|---|---|---|
| `tcc_qa_3gpp` | 0.50 | `3GPP-TSG` (3GPP TDocs) | teacher-written Q&A |
| `tcc_qa_ietf` | 0.28 | `IETF-RFCs`, `IETF-Drafts` | teacher-written Q&A |
| `tcc_qa_patents` | 0.10 | `USPTO`, `EPO` (cut at 2,048 tokens) | teacher-written Q&A |
| `tcc_qa_other` | 0.12 | `IEEE-Access`, `OpenAlex`, `Wikipedia-Telecom`, `IETF-Proceedings` | teacher-written Q&A |

Weights count Q&A pairs (`QA_MIX` in the notebook). Everything is **streamed**: nothing is
downloaded in full, and reading stops once a slice has its passages.

### Telco-Common-Corpus (TCC)

TCC has 1.78M documents and 10.0B tokens (9.5 GB of parquet), almost all English. Natural shares:
3GPP 35%, patents 29%, IETF 4%, other 31%. The 3GPP and IETF standards hold the core telecom
knowledge, so they get more than their natural share. Patents get less: many are only loosely
telecom (one sample was a Bluetooth lock box). Mailing lists and Wikidata aren't used, since
they make poor Q&A.

A TCC row has 14 columns. The ones used: `text` (markdown, clean), `collection` (slice),
`language` (filter), `token_count` (filter), and `identifier` (e.g. `RFC8202`, `C1-072238`, a
patent number, shown to the teacher). Rows are chunks of a document, not always whole documents.

- **Cleaning (filters and limits):**
  - `TCC_FILTERS = {"language": ["English"]}` is added to every slice.
  - `TCC_MIN_TOKENS = 150`: chunks under 150 tokens (`token_count`) are skipped. Those are mostly
    reference lists and headers.
  - Documents are cut at `MAX_DOC_TOKENS` (4,096); patents at 2,048 (4th field of `QA_MIX`).
  - `TCC_MIN_YEAR` (off): e.g. `2015` keeps only LTE-Advanced / 5G era documents. It compares the
    year in the `date` column and drops rows without a date (about 10% of TCC).
- **Streaming cost:** every TCC parquet file mixes the collections, so each slice streams the
  corpus and keeps only its own rows. The rare IETF slice reads about 4–30 rows per kept
  document. That costs streaming time, not disk.
- **Not in TCC:** it holds 3GPP **TDocs** (the working documents of the 3GPP groups). The final
  3GPP TS/TR specifications aren't a separate collection in it.

### How the size is set

`TRAIN_EXAMPLES = DATA_FRACTION × FULL_EXAMPLES` (52,000; at least 24) Q&A pairs, split across the
slices by weight. `EVAL_EXAMPLES` is 10% of that (8 to 2,000), from passages never used for
training. Sizes per run are in [Telecom Q&A](#telecom-qa).

The data folder name is a hash of every data setting. Changing the mix, filters or student
starts a fresh build; it never reuses stale data.

---

## Distillation process

### What the student learns

At every position the teacher gives a probability for each possible next token, for example
"60% *gNB*, 20% *eNB*, 5% *base station*…". Real data only says which token came next. The
teacher also shows which other answers were close, so the student learns more from each token.
That's **logit-level knowledge distillation (KD)**.

The full distribution is 151,669 numbers per token, which is too much to store. The pipeline
keeps the teacher's **top 64 tokens** (`TOP_K`) and their log-probabilities. Those cover nearly
all of the probability; stage 3 prints the coverage as `topk_mass_mean`.

### Stages (one notebook cell each; all resumable)

| # | Stage | What happens |
|---|---|---|
| 0 | `shrink_teacher` | Download the 59 GB fp32 teacher one shard at a time, convert each to bf16 and delete the original. Result: ~29.5 GB, peak disk ~35 GB. Skipped once done. |
| 0b | `quantize_teacher` | Optional (`RUN_QUANTIZE_TEACHER`): save a 4-bit teacher of ~10 GB, so later sessions can skip stage 0. |
| 1 | `check_tokenizers` | Confirm teacher and student give identical token ids. Distillation is invalid without this, so the run stops if it fails. |
| 2 | `build_data` | The teacher writes one Q&A pair per TCC passage (see [Telecom Q&A](#telecom-qa)); the pairs become chat conversations. Writes `*_ids.npy`, `*_mask.npy`, `*_slice.npy` and `meta.json`. |
| 3 | `teacher_cache` | Run the teacher **once** over all train and eval sequences, save its top-64 ids and log-probs per position (`.npy` memmaps), then unload it. Teacher and student never share the GPU. |
| 4 | `train` | Train the student on the cached teacher outputs (see below). Checkpoints and resume. |
| 5 | `evaluate` | Base student vs distilled student on the held-out eval set (see [Evaluation](#evaluation)). |
| — | `generate`, `benchmark` | Not in the notebook. Still in `distill/pipeline.py` for the CLI: side-by-side answers, and telecom multiple choice (GSMA ot-lite). |

### The loss

Position *t* predicts token *t+1*, so the student logits and the teacher's top-k are aligned
by one position.

```
loss = ALPHA × KD + (1 − ALPHA) × CE          ALPHA = 0.5, TEMPERATURE = 1.0
```

- **KD** (`LOSS_TYPE = "topk_tail"`, default): the KL divergence between teacher and student on
  the teacher's 64 tokens plus one bin for the rest of the vocabulary. This is exact for the kept
  information, and it equals the full KL when K = vocabulary. It needs T = 1.
- **Other KD options:**
  - `topk_renorm`: both distributions renormalized over the top 64; works with any T.
  - `topk_fullnorm`: the student normalized over the full vocabulary (the version from `cpt.html`).
- **CE:** the normal next-token loss on the answer text.
- **Which tokens count:** only the answer tokens of each conversation. The question and the
  chat-template tokens aren't trained on.
- **Other settings:**
  - `ALPHA = 0` gives a plain CE baseline with no teacher.
  - `KD_MODE = "online"` skips the cache, but then both models have to fit in GPU memory together.

### Training defaults

| Setting | Default |
|---|---|
| Adapter | LoRA r=16, alpha=32, dropout 0.05, on all attention and MLP projections (forced on when the student is quantized) |
| Optimizer | `paged_adamw_8bit`, LR 2e-4, cosine schedule, 3% warmup, weight decay 0 |
| Batch | `MICRO_BATCH` 1 × `GRAD_ACCUM` 8 sequences of 1024 tokens (2 when `DATA_FRACTION < 0.01`) |
| Stability | grad-norm clip 1.0, gradient checkpointing, chunked lm_head + loss (`LOSS_CHUNK` 256), non-finite steps are skipped |
| Checkpoints | every `SAVE_EVERY` steps, keep 2, resume on by default; the final LoRA adapter goes to `runs/<run>/final` |
| Full-weight training | `QUANT_METHOD = "none"` and `LORA["enabled"] = False`, LR about 1e-5 to 3e-5 |

---

## Telecom Q&A

TCC is plain documents with no questions in it, so the teacher writes them. Training then teaches
the student telecom knowledge and answering in one pass.

**How the Q&A are made** (`distill/synth_qa.py`, inside stage 2; resumable):
1. **Passages:** each `tcc_qa_*` slice streams TCC with the cleaning above and cuts one random
   window of 700 tokens (`SYNTH["passage_tokens"]`) from each document. Saved to
   `synth_passages.jsonl`. Eval passages are separate from train passages.
2. **Teacher writes one pair:** the teacher gets the passage, its collection and identifier, and a
   prompt (`distill/config.py: SYNTH_PROMPT`) asking for **one** question–answer pair
   (`SYNTH["qa_per_passage"] = 1`) about the most important technical point. The question has to
   make sense without the passage (name the protocol, spec, entity), the answer has to be correct
   according to the passage and 1–5 sentences long, and boilerplate is skipped (`NONE` if the
   passage has no technical content). Generation stops at 320 new tokens. Output goes to
   `synth_raw.jsonl`.
3. **Filtering:** pairs that refer to "the text / the excerpt / this document", very short pairs,
   questions without a `?`, and a pair cut off by `max_new_tokens` are dropped. Extra pairs
   beyond `qa_per_passage` are ignored. About 1.5× the needed passages are read
   (`SYNTH["oversample"]`) to cover the dropped ones.
4. **Training format:** each pair becomes a plain conversation, user: question → assistant:
   answer, in the student's chat template. **The student never sees the passage**, so the
   answer has to come from its weights. The teacher cache then scores the same conversation, so
   the student copies the teacher's own (closed-book) distribution on the answer, plus CE on the
   passage-grounded answer text.

The student's chat skills come from the instruct model itself; no general chat data is mixed in.
The trade-off: non-telecom skills (general chat, math) aren't protected and may drift a little.

**Size and cost:**

| | Dry run (0.0001) | Pilot (0.02, default) | 0.1 | 1.0 |
|---|---|---|---|---|
| Q&A pairs train / eval | 24 / 8 | 1,040 / 104 | 5,200 / 520 | 52,000 / 2,000 |
| Passages the teacher reads (×1.5) | ~50 | ~1.7k | ~8.6k | ~81k |
| Teacher-generated tokens (~150 per pair) | ~7k | ~0.26M | ~1.3M | ~12M |
| Trained tokens (answers) | ~3k | ~0.12M | ~0.6M | ~6M |
| Teacher cache (all positions, `TOP_K` 64) | < 10 MB | ~80 MB | ~0.4 GB | ~4 GB |

Generation is the slow part: the teacher writes text instead of only reading it, with
Hugging Face `generate` (no vLLM). The log prints `new tok/s`; expect roughly 100–500 tok/s on
an A100 at batch 8 (bnb4 is the slower end). So `DATA_FRACTION = 1.0` takes about 7–33 h of
generation on one A100, 0.1 about 1–4 h, and the 0.02 pilot about 15–45 min (longer on an L4). The teacher cache and training afterwards are
small (a few hours at 1.0). On a T4 keep the dry-run size.

---

## Evaluation

Stage 5 runs the untouched student (**base**) and the trained student (**distilled**) on the
held-out Q&A answers, slice by slice. Only the student is loaded: base is the same model with the
LoRA adapter switched off, so the teacher isn't on the GPU. Its cached top-k on disk is only used
for `agree` and `kd`.

| Metric | Meaning | Better |
|---|---|---|
| `ppl` | perplexity on the target tokens: how surprised the model is by the real text | lower |
| `gain_%` | how much perplexity dropped from base to distilled | higher |
| `agree` | share of positions where the student's top token equals the teacher's top token | higher |
| `kd` | how far the student's distribution is from the teacher's | lower |
| `acc` | share of answer tokens where the student's top token is the real next token | higher |

- **Rows:** there is one row per slice (`tcc_qa_3gpp`, ...), plus **`telecom`** (all `tcc_*`
  slices combined) and `all`. Eval is on held-out Q&A answers.
- **During training:** the eval log shows `all_*` and `telecom_*` every `EVAL_EVERY` steps.
- **What to check:** answer perplexity and agreement should improve a lot over base.
- **Output:** the notebook shows a base vs distilled table; the numbers also go to
  `runs/<run>/eval_results.json` and the wandb table `final/ppl_table`.
- **Limits:** perplexity measures how well the model predicts the answer text, not whether its
  answers are correct.

---

## Dry run and full run

| | Dry run (now) | Full run (later) |
|---|---|---|
| `DATA_FRACTION` | 0.02 (1,040 Q&A pairs; 0.0001 = 24 for a quick check) | 0.1 first (5,200 pairs), then up to 1.0 (52,000) |
| `QUANT_METHOD` | `bnb4`, LoRA | `none`, full weights or LoRA |
| GPU | any Colab GPU (T4 works, in fp32) | A100 / H100 |
| Goal | every stage runs without errors | a good telecom model |

At `DATA_FRACTION = 1.0` the cost is mostly teacher generation, about 7–33 h on one A100 (see
[Telecom Q&A](#telecom-qa)). The cache is ~4 GB, and training is ~54k short conversations, a few
thousand optimizer steps. Start with 0.1 and scale up only if distilled vs base keeps improving.

The dry run on Colab ran the stages end to end on 28 Dec 2026 (bnb4, bf16 GPU), with an older
raw-text setup. The one-pass Q&A training was added after that.

---

## Knobs

All knobs are in the notebook's **Knobs** cell. The main ones:

| Knob | Default | Effect |
|---|---|---|
| `DATA_FRACTION` | 0.02 | how much data; the main size and cost knob |
| `STUDENT` | `"instruct"` | `instruct` / `hybrid` (see [Models](#models)) |
| `QUANT_METHOD` | `"bnb4"` | `bnb4` / `bnb8` / `none` |
| `FULL_EXAMPLES` | 52,000 | Q&A pairs at `DATA_FRACTION = 1.0` |
| `QA_MIX` | 0.50 / 0.28 / 0.10 / 0.12 | per slice: on/off, weight, collections, max tokens per document |
| `TCC_FILTERS` | English only | extra row filter for every TCC slice |
| `TCC_MIN_TOKENS`, `TCC_MIN_YEAR` | 150, off | skip tiny chunks; keep documents from this year on |
| `SYNTH` | 1 pair / 700-token passage, 320 new tokens | Q&A generation: pairs per passage, passage size, sampling |
| `MAX_ANSWER_TOKENS`, `PACK_CONVERSATIONS` | 768, on | skip longer answers; several Q&A per sequence |
| `SEQ_LEN` | 1024 | tokens per sequence |
| `TOP_K` | 64 | teacher tokens kept per position; cache = tokens × K × 6 bytes |
| `KD_MODE` | `"offline"` | `offline` (cache) or `online` (both models on the GPU) |
| `ALPHA`, `LOSS_TYPE`, `TEMPERATURE` | 0.5, `topk_tail`, 1.0 | the loss |
| `LR`, `GRAD_ACCUM`, `EPOCHS`, `MAX_STEPS` | 2e-4, 8, 1, 0 | training |
| `LOGITS_CHUNK`, `LOSS_CHUNK`, `CACHE_BATCH` | 256, 256, 2 | lower = less GPU memory |
| `EVAL_EVERY`, `SAVE_EVERY`, `EVAL_MAX_BATCHES` | 25, 50, 32 | eval and checkpoint frequency |
| `USE_WANDB`, `WANDB_MODE` | on, `online` | wandb project `otel-distill`; `metrics.jsonl` is written either way |
| `OVERWRITE` | False | True rebuilds data and cache even if they exist |

---

## Platforms and disk

The setup cell detects the platform, clones or pulls the repo, installs `requirements.txt` and
chooses paths:

| | work_dir (data, cache, runs) | teacher_dir (~29.5 GB bf16 copy) |
|---|---|---|
| Colab | `/content/work` (or Drive with `USE_DRIVE=True`) | `/content/teacher_bf16` |
| Kaggle | `/kaggle/working/work` (saved, ~20 GB cap) | `/kaggle/temp/teacher_bf16` (scratch) |
| local | `./work` | `./work/teacher_bf16` |

- **Secrets:** `HF_TOKEN`, `WANDB_API_KEY` and `GITHUB_TOKEN` (for a private repo) come from
  environment variables, Colab secrets or Kaggle secrets. If none is set, `WANDB_API_KEY` comes
  from `distill/keys.py`, so every run logs to wandb with no setup. That file is public in this
  repo: anyone can read the key, so revoke it on wandb when the repo stops needing it.
- **Kaggle:** turn on Internet in the notebook settings. With 2×T4, `DEVICE_MAP` becomes
  `"auto"` and a model can be split across both GPUs.
- **Disk:**
  - Teacher: ~35 GB at peak during stage 0, then ~29.5 GB for the bf16 copy (or ~10 GB for the
    stage 0b 4-bit copy).
  - Teacher cache: see [Dry run and full run](#dry-run-and-full-run).
  - Data: small, since only `.npy` token arrays are stored.
- **torch** is not in `requirements.txt` on purpose: Colab and Kaggle ship a CUDA build. Locally,
  install a CUDA build of torch ≥ 2.3 first.

---

## Files

```
distill/
  config.py         all knobs (dataclasses), TCC slice groups, JSON save/load, dotted overrides
  env.py            platform detection, paths, secrets, disk and GPU checks
  keys.py           wandb API key used when no secret is set
  models.py         teacher/student loading, quantization (bnb4, bnb8), LoRA
  teacher_prep.py   59 GB fp32 teacher -> 29.5 GB bf16, one shard at a time
  data.py           TCC streaming and filters, raw-text packing, tokenizer check
  chat_data.py      chat conversations (student template, answer-only mask) + raw-text TCC slices
  synth_qa.py       the teacher writes telecom Q&A from TCC passages (resumable)
  benchmark.py      telecom multiple-choice benchmark (GSMA ot-lite; CLI only)
  teacher_cache.py  teacher top-k cache (resumable), teacher/student format alignment, dataset class
  losses.py         topk_tail / topk_renorm / topk_fullnorm KD + CE
  trainer.py        training loop, per-slice eval, checkpoints, resume
  pipeline.py       the stages: shrink, quantize, check, build_data, cache, train, evaluate, benchmark, generate
  tracking.py       wandb on/off (+ local metrics.jsonl either way)
  utils.py          logging, JSON, memory helpers
distill.ipynb       knobs + one cell per stage
run_distill.py      CLI
configs/pilot.json  default config dump for the CLI
PIPELINE_BRIEF.md   one-page summary
cpt.html            the original technical plan
```

---

## CLI

```
python run_distill.py --dump-config configs/pilot.json
python run_distill.py --config configs/pilot.json --stages build_data,teacher_cache,train,evaluate \
    --set wandb.enabled=true train.alpha=0.7
```

`--dump-config` writes the library defaults (Base student, raw mode), so don't dump over
`configs/pilot.json`: it matches the notebook: Instruct-2507 student, chat mode, the four `tcc_qa_*`
Q&A slices, one pair per passage. Change sizes with `--set`, e.g.
`--set data.chat.train_examples=5200 data.chat.eval_examples=520`. For raw-text distillation of
the Base student, use `distill.config.raw_sources()` with `data.mode = "raw"`.
