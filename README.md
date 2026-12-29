# OTel-LLM-14B-IT → Qwen3-4B: top-k logit distillation for telecom

The goal is a **4B model with the telecom knowledge of a 14B model**. The 14B teacher,
`farbodtavakkoli/OTel-LLM-14B-IT`, knows telecom well but is expensive to serve. A
Qwen3-4B student is trained to match the teacher's next-token probabilities on telecom documents
(3GPP, IETF, patents), plus some general chat and math so that it keeps its general skills.

- `distill.ipynb` holds every knob and runs one stage per cell. Open it in Colab and press **Run all**.
- `distill/` holds the code as plain `.py` files.
- `run_distill.py` runs the same stages from a terminal.

Contents: [Quick start](#quick-start) · [Models](#models) · [Data](#data) ·
[Distillation process](#distillation-process) · [Evaluation](#evaluation) ·
[Dry run and full run](#dry-run-and-full-run) · [Knobs](#knobs) ·
[Platforms and disk](#platforms-and-disk) · [Files](#files) · [CLI](#cli)

---

## Quick start

1. Open `distill.ipynb` in Colab (`REPO_URL` already points to this repo) and choose a GPU runtime.
2. Nothing to set up: all models and datasets are public, and wandb logging is on by default
   (key in `distill/keys.py`). Graphs appear in the wandb project `otel-distill`.
3. Set the size in the first knob: `DATA_FRACTION = 0.0001` is a dry run of about 70k trained
   tokens; `1.0` is everything.
4. **Runtime → Run all.** Each stage resumes after a disconnect: run all again and finished work
   is skipped.

---

## Models

| Role | Model | Notes |
|---|---|---|
| Teacher | `farbodtavakkoli/OTel-LLM-14B-IT` | Qwen3 14B, telecom fine-tune, hybrid chat template (adds an empty `<think></think>` block before answers). Stored as 13 fp32 `.bin` shards, **59 GB**. |
| Student (default) | `Qwen/Qwen3-4B-Instruct-2507` | `STUDENT = "instruct"`. Chat model without a thinking mode. |
| Student (option) | `Qwen/Qwen3-4B` | `STUDENT = "hybrid"`. Chat model with thinking on/off (`THINKING`). |
| Student (option) | `Qwen/Qwen3-4B-Base` | `STUDENT = "base"`. Pretrained only; uses raw-text data. |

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

### Sources and mix

| Slice | Weight | Dataset | Columns used | Used as |
|---|---|---|---|---|
| `tcc_3gpp` | 0.28 | `GSMA/Telco-Common-Corpus` | `text`, filtered on `collection` | raw text |
| `tcc_patents` | 0.22 | same | same | raw text |
| `tcc_ietf` | 0.14 | same | same | raw text |
| `tcc_other` | 0.06 | same | same | raw text |
| `general` | 0.25 | `HuggingFaceTB/smoltalk`, config `smol-magpie-ultra` | `messages` | chat |
| `math` | 0.05 | `openai/gsm8k`, config `main` | `question`, `answer` | chat |
| `telecom_qa` | off | `farbodtavakkoli/OTel-LLM` (`OTel-LLM-Data.jsonl`) | `prompt`, `completion` | chat |
| `telecom_docs` | off | `GSMA/Telco-Common-Corpus` | `text` | teacher writes the answer |

All other columns are ignored. Everything is **streamed**: nothing is downloaded in full, and
reading stops once a slice has its share.

### Telecom: Telco-Common-Corpus (TCC), 70%

TCC has 1.78M documents and 10.0B tokens (9.5 GB of parquet), almost all English. It is split by
its `collection` column into four slices (`TCC_MIX` in the notebook). The standards and patents
hold the core telecom knowledge, so they get more than their natural share, and papers, wiki
and IETF mailing lists get less. Token counts are from the dataset card.

| Slice | TCC collections | TCC tokens | Natural share of TCC → share of telecom here |
|---|---|---|---|
| `tcc_3gpp` | `3GPP-TSG` (3GPP TDocs) | 3.55B | 35% → **40%** |
| `tcc_patents` | `USPTO`, `EPO` | 2.95B | 29% → **31%** |
| `tcc_ietf` | `IETF-RFCs`, `IETF-Drafts` | 0.42B | 4% → **20%** |
| `tcc_other` | `IEEE-Access`, `OpenAlex`, `Wikipedia-Telecom`, `Wikidata-Telecom`, `IETF-Mail-Daily`, `IETF-Proceedings` | 3.12B | 31% → **9%** |

- **How TCC is read:** documents are packed as **raw text** into 1024-token sequences, with
  `<|endoftext|>` between documents. The loss covers every token, and the teacher reads the
  same text as plain text.
- **Filters and limits:**
  - `TCC_FILTERS = {"language": ["English"]}` is added to every TCC slice.
  - Documents are cut at `MAX_DOC_TOKENS` (4,096), so one long patent can't fill a slice.
- **Streaming cost:** every TCC parquet file mixes the collections, so each slice streams the
  corpus and keeps only its own rows. The rare `tcc_ietf` reads about 4–30 rows per kept
  document. That costs streaming time, not disk.
- **Not in TCC:** it holds 3GPP **TDocs** (the working documents of the 3GPP groups). The final
  3GPP TS/TR specifications aren't a separate collection in it.

### General and math chat, 30%

Each row becomes one conversation, formatted with the **student's** chat template:
- **SmolTalk:** the system and user turns before the first assistant turn are the prompt, and
  that assistant turn is the answer. Later turns are dropped.
- **GSM8K:** `question` → user, `answer` → assistant (worked steps ending in `#### <number>`).
- **Loss:** only on the **answer tokens** (plus `<|im_end|>`), through a `*_mask.npy` array.
- **Packing:** several conversations go into one 1024-token sequence. A conversation is never
  split.
- **Skipped rows:** a row is dropped if its prompt is over `MAX_PROMPT_TOKENS` (1,000), its
  answer is over `MAX_ANSWER_TOKENS` (768), or it doesn't fit in one sequence.
- **Answers:** with `ANSWER_SOURCE = "dataset"` (default), the teacher scores the dataset's own
  answers. `"teacher"` makes the teacher write the answers first; it's slower, and needed for
  `THINKING = "on"`.

These slices are there so the student keeps how to chat and do arithmetic while it learns
telecom. For that, their size matters less than for RL: distillation gets a full teacher
distribution at every token, not one reward per answer.

### How the mix is sized

1. `DATA_FRACTION` sets the number of chat conversations:
   `DATA_FRACTION × all rows`, split across the chat slices by weight.
   Eval gets 10% as many, capped at 2,000 (`CHAT_EVAL_EXAMPLES`).
2. After the chat slices are built, each TCC slice gets a **token budget**:
   chat answer tokens × slice weight / 0.30. So telecom is always 70% of the trained tokens.
3. Within the chat slices the weights count **conversations, not tokens**. GSM8K answers are
   short (about 123 tokens, against about 353 for SmolTalk), so math comes out at about 2% of
   tokens. At full scale GSM8K runs out (7,473 problems), so math falls to about 0.2% and general
   chat takes the rest. Telecom stays at 70%.

The data folder name is a hash of every data setting. Changing the mix, filters or student
starts a fresh build; it never reuses stale data.

### Data size

"Trained tokens" are the tokens the loss covers: every TCC token, and only the answers in chat
data. Settings: student Instruct-2507, `SEQ_LEN` 1024.

**Dry run, `DATA_FRACTION = 0.0001`** (from test builds, 29 Dec 2026):

| Slice | Train | Trained tokens | Share |
|---|---|---|---|
| tcc_3gpp | 11 docs, 19 seqs | 19,456 | ~28% |
| tcc_patents | 5 docs, 15 seqs | 15,360 | ~22% |
| tcc_ietf | ~9 seqs (budget 10,017) | ~9,200 | ~14% |
| tcc_other | ~4 seqs (budget 4,293) | ~4,100 | ~6% |
| general | ~55 conversations, ~25 seqs | ~17–20k | ~25% |
| math | 11 conversations, 3 seqs | ~1,300 | ~2% |
| **total** | **~75 seqs** | **~70k** | |

The exact numbers move a little from run to run with the shuffle. Stage 2 prints them for each
run.

**Full run, `DATA_FRACTION = 1.0`** (estimate: all of GSM8K and 3,000 SmolTalk rows measured
with the student tokenizer):

| Slice | Train | Trained tokens | Share |
|---|---|---|---|
| telecom (4 `tcc_*` slices) | ~300k TCC docs, ~3% of TCC | ~331M | 70% |
| general | all of SmolTalk magpie-ultra, ~399k conversations | ~141M | ~29.8% |
| math | all of GSM8K, ~7.4k problems | ~0.9M | ~0.2% |
| **total** | **~507k seqs, ~519M sequence tokens** | **~473M** | |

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
- **Which tokens count:** TCC sequences count every token. Chat sequences count only the answer
  tokens.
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

- **Rows:** there is one row per slice (`tcc_3gpp`, ..., `general`, `math`), plus **`telecom`**
  (all four TCC slices combined) and `all`.
- **During training:** the eval log shows `all_*` and `telecom_*` every `EVAL_EVERY` steps.
- **What to check:** telecom perplexity and agreement should improve a lot, and `general` and
  `math` should stay close to base. If they get worse, the student is forgetting: move some
  weight from TCC to `general`.
- **Limits:** perplexity measures how well the model predicts the text, not whether its answers
  are correct. A telecom QA accuracy test is the next step to show real gains.

---

## Dry run and full run

| | Dry run (now) | Full run (later) |
|---|---|---|
| `DATA_FRACTION` | 0.0001 (~70k trained tokens) | 0.1 first (~68M), then up to 1.0 (~473M) |
| `QUANT_METHOD` | `bnb4`, LoRA | `none`, full weights or LoRA |
| GPU | any Colab GPU (T4 works, in fp32) | A100 / H100 |
| Goal | every stage runs without errors | a good telecom model |

**Cost of the full run (`DATA_FRACTION = 1.0`), rough:**

| | Estimate |
|---|---|
| Compute (teacher forward + student training) | ~2.7×10¹⁹ FLOPs |
| Time | ~60–70 h on 1× A100, ~30–35 h on 1× H100 |
| Teacher cache | sequence tokens × `TOP_K` × 6 bytes: ~200 GB at `TOP_K` 64, ~100 GB at 32 |
| Steps | ~507k sequences / 8 ≈ 63k optimizer steps for one epoch |

These are estimates from FLOP counts. The real speed shows as `tok/s` in the training log.
Start with `DATA_FRACTION = 0.1` (~28 GB cache, ~10 h on an A100), and scale up only if telecom
is still clearly improving at the end.

The dry run on Colab ran stages 0–6 end to end on 28 Dec 2026 (bnb4, bf16 GPU), with the
telecom slice from OTel-LLM. The TCC slices were added after that.

---

## Knobs

All knobs are in the notebook's **Knobs** cell. The main ones:

| Knob | Default | Effect |
|---|---|---|
| `DATA_FRACTION` | 0.0001 | how much data; the main size and cost knob |
| `STUDENT` | `"instruct"` | `instruct` / `hybrid` / `base` (see [Models](#models)) |
| `QUANT_METHOD` | `"bnb4"` | `bnb4` / `bnb8` / `none` |
| `TCC_MIX` | 0.28 / 0.22 / 0.14 / 0.06 | per TCC slice: on/off, weight, collections |
| `TCC_FILTERS` | English only | extra row filter for every TCC slice |
| `MIX_CHAT` | general 0.25, math 0.05 | chat slices (dataset, columns, weight) |
| `MIX_RAW`, `TRAIN_TOKENS` | fineweb-edu 0.20, open-web-math 0.10, 0.5M tokens | general and math slices when `STUDENT = "base"` |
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
  teacher_cache.py  teacher top-k cache (resumable), teacher/student format alignment, dataset class
  losses.py         topk_tail / topk_renorm / topk_fullnorm KD + CE
  trainer.py        training loop, per-slice eval, checkpoints, resume
  pipeline.py       the stages: shrink, quantize, check, build_data, cache, train, evaluate, generate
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
