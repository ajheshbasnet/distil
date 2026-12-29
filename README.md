# OTel-LLM-14B-IT → Qwen3-4B: top-k logit distillation for telecom

The goal is a **4B model with the telecom knowledge of a 14B model**. The 14B teacher,
`farbodtavakkoli/OTel-LLM-14B-IT`, knows telecom well but is expensive to serve. A
Qwen3-4B student is trained to match the teacher's next-token probabilities, in two phases:

1. **Phase 1, knowledge:** raw telecom documents (3GPP, IETF, patents) from GSMA
   Telco-Common-Corpus.
2. **Phase 2, answering:** the teacher reads telecom passages and writes question–answer pairs; the
   student learns to answer those questions without the passage, starting from its phase-1 adapter.

A telecom multiple-choice benchmark (GSMA ot-lite: TeleQnA, ORAN-Bench, srsRAN-Bench, 6G-Bench)
then scores the base student, phase 1, phase 2 and the teacher. **All training data is telecom.**

- `distill.ipynb` holds every knob and runs one stage per cell. Open it in Colab and press **Run all**.
- `distill/` holds the code as plain `.py` files.
- `run_distill.py` runs the same stages from a terminal.

Contents: [Quick start](#quick-start) · [Models](#models) · [Data](#data) ·
[Distillation process](#distillation-process) · [Phase 2: telecom Q&A](#phase-2-telecom-qa) ·
[Evaluation](#evaluation) ·
[Dry run and full run](#dry-run-and-full-run) · [Knobs](#knobs) ·
[Platforms and disk](#platforms-and-disk) · [Files](#files) · [CLI](#cli)

---

## Quick start

1. Open `distill.ipynb` in Colab (`REPO_URL` already points to this repo) and choose a GPU runtime.
2. Nothing to set up: all models and datasets are public, and wandb logging is on by default
   (key in `distill/keys.py`). Graphs appear in the wandb project `otel-distill`.
3. Set the size in the first knob: `DATA_FRACTION = 0.0001` is a dry run (about 65k phase-1
   tokens and about 20 phase-2 Q&A pairs); `1.0` is the full run.
4. **Runtime → Run all.** This runs phase 1, then phase 2 (`RUN_PHASE2`), then the telecom
   benchmark. Each stage resumes after a disconnect: run all again and finished work is skipped.

---

## Models

| Role | Model | Notes |
|---|---|---|
| Teacher | `farbodtavakkoli/OTel-LLM-14B-IT` | Qwen3 14B, telecom fine-tune, hybrid chat template (adds an empty `<think></think>` block before answers). Stored as 13 fp32 `.bin` shards, **59 GB**. |
| Student (default) | `Qwen/Qwen3-4B-Instruct-2507` | `STUDENT = "instruct"`. Chat model without a thinking mode. |
| Student (option) | `Qwen/Qwen3-4B` | `STUDENT = "hybrid"`. Chat model, used with thinking off. |
| Student (option) | `Qwen/Qwen3-4B-Base` | `STUDENT = "base"`. Pretrained only; phase 1 only. |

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

| Phase | Slice | Weight | Columns used | Used as |
|---|---|---|---|---|
| 1 | `tcc_3gpp` | 0.54 | `text`; filtered on `collection`, `language`, `token_count` | raw text |
| 1 | `tcc_patents` | 0.17 | same | raw text |
| 1 | `tcc_ietf` | 0.20 | same | raw text |
| 1 | `tcc_other` | 0.09 | same | raw text |
| 2 | `tcc_qa_*` (4 slices) | 0.85 | same, plus `identifier` | teacher-written Q&A, see [Phase 2](#phase-2-telecom-qa) |
| 2 | `tcc_3gpp`, `tcc_ietf` | 0.15 | same | raw text (replay) |

All other columns are ignored. Everything is **streamed**: nothing is downloaded in full, and
reading stops once a slice has its share.

### Telco-Common-Corpus (TCC)

TCC has 1.78M documents and 10.0B tokens (9.5 GB of parquet), almost all English. It is split by
its `collection` column into four slices (`TCC_MIX` in the notebook). The 3GPP and IETF
standards hold the core telecom knowledge, so they get more than their natural share. Papers,
wiki and IETF mailing lists get less, and so do patents: many are only loosely telecom (one
sample was a Bluetooth lock box) and they are long, so a few documents fill a slice. Token
counts are from the dataset card.

| Slice | TCC collections | TCC tokens | Natural share of TCC → share here |
|---|---|---|---|
| `tcc_3gpp` | `3GPP-TSG` (3GPP TDocs) | 3.55B | 35% → **54%** |
| `tcc_patents` | `USPTO`, `EPO` | 2.95B | 29% → **17%** |
| `tcc_ietf` | `IETF-RFCs`, `IETF-Drafts` | 0.42B | 4% → **20%** |
| `tcc_other` | `IEEE-Access`, `OpenAlex`, `Wikipedia-Telecom`, `Wikidata-Telecom`, `IETF-Mail-Daily`, `IETF-Proceedings` | 3.12B | 31% → **9%** |

A TCC row has 14 columns. The ones used: `text` (markdown, clean), `collection` (slice),
`language` (filter), `token_count` (filter), and in phase 2 `identifier` (e.g. `RFC8202`,
`C1-072238`, a patent number). Rows are chunks of a document, not always whole documents.

- **How TCC is read in phase 1:** documents are packed as **raw text** into 1024-token
  sequences, with `<|endoftext|>` between documents. The loss covers every token, and the
  teacher reads the same text as plain text. No questions or answers are needed: at every token
  the teacher's prediction carries its telecom knowledge.
- **Cleaning (filters and limits):**
  - `TCC_FILTERS = {"language": ["English"]}` is added to every TCC slice.
  - `TCC_MIN_TOKENS = 150`: chunks under 150 tokens (`token_count`) are skipped. Those are mostly
    reference lists and headers.
  - Documents are cut at `MAX_DOC_TOKENS` (4,096); patents at 2,048 (4th field of `TCC_MIX`),
    so one long patent can't fill a slice. A median patent is about 7,700 tokens.
  - `TCC_MIN_YEAR` (off): e.g. `2015` keeps only LTE-Advanced / 5G era documents. It compares the
    year in the `date` column and drops rows without a date (about 10% of TCC).
- **Streaming cost:** every TCC parquet file mixes the collections, so each slice streams the
  corpus and keeps only its own rows. The rare `tcc_ietf` reads about 4–30 rows per kept
  document. That costs streaming time, not disk.
- **Not in TCC:** it holds 3GPP **TDocs** (the working documents of the 3GPP groups). The final
  3GPP TS/TR specifications aren't a separate collection in it.
- **Chat students:** for `instruct` and `hybrid` the phase-1 TCC text is still raw text (mask
  all ones, no chat template). The chat template is used only in phase 2.

### How the size is set

- **Phase 1:** `TRAIN_TOKENS = DATA_FRACTION × FULL_TRAIN_TOKENS` (330M; at least 65,536), split
  across the four slices by weight. `EVAL_TOKENS` is 2% of that (32,768 to 2M), whole documents
  that never appear in train.
- **Phase 2:** `P2_TRAIN_EXAMPLES = DATA_FRACTION × P2_FULL_EXAMPLES` (52,000; at least 24)
  conversations, eval 10% of that (8 to 2,000). The replay slices get a token budget of Q&A
  answer tokens × weight / 0.85.

The data folder name is a hash of every data setting. Changing the mix, filters or student
starts a fresh build; it never reuses stale data.

### Data size

"Trained tokens" are the tokens the loss covers: every raw TCC token, and only the answers in
phase-2 Q&A. Settings: student Instruct-2507, `SEQ_LEN` 1024. Estimates from the budgets; stage 2
prints the real numbers for each run.

**Phase 1:**

| Slice | Share | Dry run (`DATA_FRACTION` 0.0001) | 0.1 | 1.0 |
|---|---|---|---|---|
| `tcc_3gpp` | 54% | ~35k tokens, 34 seqs | ~18M | ~178M |
| `tcc_patents` | 17% | ~11k, 10 seqs | ~5.6M | ~56M |
| `tcc_ietf` | 20% | ~13k, 12 seqs | ~6.6M | ~66M |
| `tcc_other` | 9% | ~6k, 5 seqs | ~3.0M | ~30M |
| **total** | | **~65k, 61 seqs** | **~33M** | **~330M (~240k TCC docs, ~3% of TCC)** |

**Phase 2:** see [Phase 2](#phase-2-telecom-qa).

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
| 2 | `build_data` | Stream and build the mix described in [Data](#data). Writes `*_ids.npy`, `*_mask.npy`, `*_slice.npy` and `meta.json`. |
| 3 | `teacher_cache` | Run the teacher **once** over all train and eval sequences, save its top-64 ids and log-probs per position (`.npy` memmaps), then unload it. Teacher and student never share the GPU. |
| 4 | `train` | Train the student on the cached teacher outputs (see below). Checkpoints and resume. |
| 5 | `evaluate` | Base student vs distilled student on the held-out eval set (see [Evaluation](#evaluation)). |
| 6 | `generate` | Answer the same prompts with the base and distilled student, side by side. |
| P2 | phase 2 | Stages 2–6 again with the phase-2 mix, starting from the phase-1 adapter (see [Phase 2](#phase-2-telecom-qa)). |
| B | `benchmark` | Telecom multiple choice for base, phase 1, phase 2 and the teacher (see [Evaluation](#evaluation)). |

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
- **CE:** the normal next-token loss on the real text.
- **Which tokens count:** raw TCC sequences count every token. Phase-2 Q&A conversations count
  only the answer tokens.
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

## Phase 2: telecom Q&A

Phase 1 teaches the student telecom **knowledge**: it reads raw TCC documents and copies the
teacher's predictions at every token. It never practices **answering** telecom questions,
because TCC has no questions in it. Phase 2 adds that. It is the standard recipe for a domain
model: domain reading first, then question-and-answer tuning.

**How the Q&A are made** (`distill/synth_qa.py`, inside stage 2 of phase 2; resumable):
1. **Passages:** each `tcc_qa_*` slice streams TCC with the same cleaning as phase 1 and cuts
   one random window of 700 tokens (`SYNTH["passage_tokens"]`) from each document. Saved to
   `synth_passages.jsonl`. Eval passages are separate from train passages, and the stream uses
   its own shuffle seed (`seed + 1`), so the Q&A come from other documents than phase 1 read.
2. **Teacher writes Q&A:** the teacher gets the passage, its collection and identifier, and a
   prompt (`distill/config.py: SYNTH_PROMPT`) asking for 3 question–answer pairs. The questions
   have to make sense without the passage (name the protocol, spec, entity), the answers have to
   be correct according to the passage and 1–5 sentences long, and boilerplate is skipped
   (`NONE` if the passage has no technical content). Output goes to `synth_raw.jsonl`.
3. **Filtering:** pairs that refer to "the text / the excerpt / this document", very short
   pairs, questions without a `?`, duplicates, and a pair cut off by `max_new_tokens` are
   dropped (only the cut-off one; complete pairs before it are kept).
4. **Training format:** each pair becomes a plain conversation, user: question → assistant:
   answer, in the student's chat template. **The student never sees the passage**, so the
   answer has to come from its weights. The teacher cache then scores the same conversation, so
   the student copies the teacher's own (closed-book) distribution on the answer, plus CE on the
   passage-grounded answer text.

**Phase-2 mix** (`P2_QA_MIX`, `P2_REPLAY`; telecom only. Q&A weights count conversations,
replay weights count tokens):

| Slice | Weight | What |
|---|---|---|
| `tcc_qa_3gpp` | 0.45 | Q&A from 3GPP TDocs |
| `tcc_qa_ietf` | 0.25 | Q&A from IETF RFCs and drafts |
| `tcc_qa_patents` | 0.08 | Q&A from patents (cut at 2,048 tokens) |
| `tcc_qa_other` | 0.07 | Q&A from IEEE Access, OpenAlex, Wikipedia-Telecom, IETF proceedings |
| `tcc_3gpp`, `tcc_ietf` | 0.08, 0.07 | raw TCC text, so phase-1 knowledge isn't lost |

The student's chat skills come from the instruct model itself; no general chat data is mixed in.
Phase 2's Q&A are in chat format, which keeps the student answering like an assistant. The
trade-off: non-telecom skills (general chat, math) aren't protected and may drift a little.

**Training:** `model.init_from` points to the phase-1 adapter (`runs/<run>/final`); training
continues that adapter with `LR / 2` (`P2_LR`) for `P2_EPOCHS` = 1. The run is `<run>-p2`, with
its own data folder, cache and wandb run (same `WANDB_GROUP`, tags `phase1` / `phase2`). Stage 5
compares the untouched student with the phase-2 result on phase-2 eval data.

**Size and cost:**

| | Dry run (`DATA_FRACTION` 0.0001) | `DATA_FRACTION` 0.1 | `DATA_FRACTION` 1.0 |
|---|---|---|---|
| Conversations (`P2_TRAIN_EXAMPLES`) | 24 | 5,200 | 52,000 |
| Telecom Q&A pairs (train) | ~21 | ~4,400 | ~44,000 |
| Passages the teacher reads | ~16 | ~2,200 | ~22,000 |
| Teacher-generated tokens | ~8k | ~1M | ~11M |
| Trained tokens (answers + raw replay) | ~3k | ~0.6M | ~6M |

Generation is the slow part: the teacher writes text instead of only reading it, with
Hugging Face `generate` (no vLLM). The log prints `new tok/s`; expect roughly 100–500 tok/s on
an A100 at batch 8 (bnb4 is the slower end). So `DATA_FRACTION = 1.0` takes about 6–30 h of
generation on one A100, and 0.1 takes about 1–3 h. On a T4 keep phase 2 at the dry-run size.

**Turning it off:** `RUN_PHASE2 = False`. Phase 2 also skips itself for `STUDENT = "base"`.

---

## Evaluation

Stage 5 runs the untouched student (**base**) and the trained student (**distilled**) on the
held-out eval set, slice by slice:

| Metric | Meaning | Better |
|---|---|---|
| `ppl` | perplexity on the target tokens: how surprised the model is by the real text | lower |
| `gain_%` | how much perplexity dropped from base to distilled | higher |
| `agree` | share of positions where the student's top token equals the teacher's top token | higher |
| `kd` | how far the student's distribution is from the teacher's | lower |
| teacher ppl | the teacher's own perplexity, roughly the best the student can reach | — |

- **Rows:** there is one row per slice (`tcc_3gpp`, ..., in phase 2 also `tcc_qa_*`), plus
  **`telecom`** (all `tcc_*` slices combined) and `all`.
- **During training:** the eval log shows `all_*` and `telecom_*` every `EVAL_EVERY` steps.
- **What to check:** telecom perplexity and agreement should improve a lot over base.
- **Limits:** perplexity measures how well the model predicts the text, not whether its answers
  are correct. That's what the benchmark below is for.

### Telecom benchmark (stage `benchmark`)

Multiple-choice questions from **GSMA Open-Telco `GSMA/ot-lite`** (public, no sign-up):

| Task | Questions | About |
|---|---|---|
| `teleqna` | 1,000 | TeleQnA: standards, research and lexicon questions across telecom |
| `oranbench` | 150 | O-RAN specifications |
| `srsranbench` | 150 | the srsRAN open-source 4G/5G code base |
| `sixg_bench` | 150 | 6G network-slicing decisions |

- **How it scores:** each question goes into the model's chat template with numbered options
  and "Answer with the number of the correct option only." The prediction is the option number
  with the highest next-token probability. No text is generated, so nothing has to be parsed.
- **Shuffled options:** the options are shuffled with a fixed seed, the same for every model.
  srsRAN-Bench has 83% of its answers at option 1 in the original order, so a model that always
  says "1" would look good otherwise. Numbers are therefore not directly comparable with the
  GSMA leaderboard.
- **Models scored:** `base` (the untouched student), `phase1`, `phase2` and the `teacher`
  (`BENCH_TEACHER`, the upper bound). Results go to `runs/<run>/bench_results.json`, the log and
  the wandb table `final/telecom_benchmark`.
- **Size:** `BENCH_LIMIT = 25` questions per task in the dry run (just to prove the stage works;
  that's noise), all 1,450 otherwise. Chance level is 20–25%.
- **What to check:** `phase1` > `base` shows the knowledge transfer. `phase2` > `phase1` shows
  the student uses that knowledge to answer. The gap to `teacher` is what's left.

---

## Dry run and full run

| | Dry run (now) | Full run (later) |
|---|---|---|
| `DATA_FRACTION` | 0.0001 (~65k phase-1 tokens) | 0.1 first (~33M), then up to 1.0 (~330M) |
| `QUANT_METHOD` | `bnb4`, LoRA | `none`, full weights or LoRA |
| GPU | any Colab GPU (T4 works, in fp32) | A100 / H100 |
| Phase 2 | ~21 Q&A pairs | 0.1 first (~4.4k pairs), then 1.0 (~44k) |
| Goal | every stage runs without errors | a good telecom model |

**Cost of phase 1 at `DATA_FRACTION = 1.0`, rough:**

| | Estimate |
|---|---|
| Compute (teacher forward + student training) | ~1.9×10¹⁹ FLOPs |
| Time | ~42–50 h on 1× A100, ~21–25 h on 1× H100 |
| Teacher cache | sequence tokens × `TOP_K` × 6 bytes: ~127 GB at `TOP_K` 64, ~64 GB at 32 |
| Steps | ~322k sequences / 8 ≈ 40k optimizer steps for one epoch |

Phase 2 adds its generation time (see [Phase 2](#phase-2-telecom-qa)); its cache and training are
small. These are estimates from FLOP counts. The real speed shows as `tok/s` in the training log.
Start with `DATA_FRACTION = 0.1` (~13 GB cache, ~4–5 h of phase 1 on an A100, plus ~1–3 h of
phase-2 generation), and scale up only if the benchmark is still clearly improving.

The dry run on Colab ran stages 0–6 end to end on 28 Dec 2026 (bnb4, bf16 GPU), with an older
mix. The telecom-only TCC mix, phase 2 and the benchmark were added after that.

---

## Knobs

All knobs are in the notebook's **Knobs** cell. The main ones:

| Knob | Default | Effect |
|---|---|---|
| `DATA_FRACTION` | 0.0001 | how much data; the main size and cost knob |
| `STUDENT` | `"instruct"` | `instruct` / `hybrid` / `base` (see [Models](#models)) |
| `QUANT_METHOD` | `"bnb4"` | `bnb4` / `bnb8` / `none` |
| `FULL_TRAIN_TOKENS` | 330M | phase-1 trained tokens at `DATA_FRACTION = 1.0` |
| `TCC_MIX` | 0.54 / 0.17 / 0.20 / 0.09 | per TCC slice: on/off, weight, collections, max tokens per document |
| `TCC_FILTERS` | English only | extra row filter for every TCC slice |
| `TCC_MIN_TOKENS`, `TCC_MIN_YEAR` | 150, off | skip tiny chunks; keep documents from this year on |
| `RUN_PHASE2` | True | phase 2 (telecom Q&A) after phase 1 |
| `P2_FULL_EXAMPLES` | 52,000 | phase-2 Q&A conversations at `DATA_FRACTION = 1.0` |
| `P2_QA_MIX`, `P2_REPLAY` | see [Phase 2](#phase-2-telecom-qa) | phase-2 mix |
| `SYNTH` | 3 pairs / 700-token passage | Q&A generation: pairs per passage, passage size, sampling |
| `P2_LR`, `P2_EPOCHS` | `LR / 2`, 1 | phase-2 training |
| `BENCH_TASKS`, `BENCH_LIMIT`, `BENCH_TEACHER` | 4 tasks, 25 in dry run, on | telecom benchmark |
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
  data.py           raw-text streaming and packing, tokenizer check
  chat_data.py      chat conversations (student template, answer-only mask) + raw-text TCC slices
  synth_qa.py       phase 2: teacher writes telecom Q&A from TCC passages (resumable)
  benchmark.py      telecom multiple-choice benchmark (GSMA ot-lite)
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

`configs/pilot.json` holds the library defaults (base student, raw mode). For the notebook's
setup, set `data.mode`, `data.sources` and `model.student_id` there, or with `--set`.
For phase 2 from the CLI, use a config whose `data.sources` is `distill.config.phase2_sources()`
and set `model.init_from` to the phase-1 `final` folder.
