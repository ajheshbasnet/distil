# OTel-LLM-14B-IT → Qwen3-4B-Base: top-k logit distillation

Pilot pipeline from `cpt.html`. The code lives in `distill/` as plain `.py` files. `distill.ipynb` holds all the knobs and calls the stages, and `run_distill.py` runs the same stages from a terminal.

## Files

```
distill/
  config.py         all knobs (dataclasses), JSON save/load, dotted overrides
  models.py         teacher/student loading, quantization (bnb4, bnb8, hqq 1-8 bit), LoRA
  teacher_prep.py   59 GB fp32 teacher -> 29.5 GB bf16, one shard at a time
  data.py           streams a small 70/20/10 sample, packs it, holds out eval docs; tokenizer check
  teacher_cache.py  teacher top-k log-probs -> .npy on disk (resumable), dataset class
  losses.py         topk_tail / topk_renorm / topk_fullnorm KD + CE
  trainer.py        training loop: grad accum, chunked loss, fp16 scaler, checkpoints, resume
  pipeline.py       stages: shrink, quantize, check, build_data, cache, train, evaluate, generate
  tracking.py       wandb on/off (+ local metrics.jsonl either way)
distill.ipynb       knobs + one cell per stage
run_distill.py      CLI
requirements.txt
```

## Facts checked against the Hub (27 Dec 2026)

- The teacher `farbodtavakkoli/OTel-LLM-14B-IT` is Qwen3ForCausalLM, vocab 151,936, stored as **13 fp32 `.bin` shards, 59 GB**. Stage 0 handles that size.
- The student `Qwen/Qwen3-4B-Base` also has vocab 151,936, with tied embeddings.
- The dataset `GSMA/Telco-Common-Corpus` has 1.78M documents (9.5 GB of parquet) and a `text` column. The pipeline only streams it, so it never downloads the full corpus.

## Running on Colab, Kaggle or a local GPU

1. Push this folder to GitHub.
2. Open `distill.ipynb` on any platform and set `REPO_URL` in the setup cell. The notebook detects the platform. It then clones the repo, or pulls if a clone already exists, installs `requirements.txt` and chooses paths:

| | work_dir (small outputs) | teacher_dir (~29.5 GB bf16 copy) |
|---|---|---|
| Colab | `/content/work` (or Drive with `USE_DRIVE=True`) | `/content/teacher_bf16` |
| Kaggle | `/kaggle/working/work` (saved, ~20 GB cap) | `/kaggle/temp/teacher_bf16` (scratch) |
| local | `./work` | `./work/teacher_bf16` |

3. Secrets (`HF_TOKEN`, `WANDB_API_KEY`, and `GITHUB_TOKEN` for a private repo) are read from environment variables, Colab secrets or Kaggle secrets. When wandb has no key, the run switches to offline mode instead of waiting at a login prompt.
4. **Kaggle:** turn on Internet in the notebook settings. With 2×T4, `DEVICE_MAP` becomes `"auto"`, so a model can be split across both GPUs.
5. **GPU choice:** bf16 GPUs (L4, A100, H100) are safer than T4 or P100, where everything runs in fp16. In fp16 the 14B teacher can overflow; the cache stage warns when that happens.

Disk needed: about 35 GB at peak while shrinking the teacher, then about 29.5 GB for the bf16 copy. Stage 0b saves a 4-bit teacher of about 10 GB. Later sessions can start from that copy, for example a Kaggle dataset, by setting `cfg.model.teacher_local_dir`.

## Students and data modes

Set the `STUDENT` knob in the notebook:

| `STUDENT` | model | data mode | thinking |
|---|---|---|---|
| `hybrid` (default) | `Qwen/Qwen3-4B` | chat | `THINKING="off"` or `"on"` |
| `instruct` | `Qwen/Qwen3-4B-Instruct-2507` | chat | none (the template has no thinking mode) |
| `base` | `Qwen/Qwen3-4B-Base` | raw | n/a |

**Chat mode** (`distill/chat_data.py`):
1. Collect prompts from each slice.
2. Optionally have the teacher write the answers.
3. Render every conversation with the **student's** chat template. The renders were checked to match the official Qwen3 templates exactly.
4. Pack the conversations. The loss covers **only the assistant answer** (plus `<|im_end|>`), through a `*_mask.npy` array.

Default chat slices:
- **telecom 0.70:** `farbodtavakkoli/OTel-LLM`, the teacher's own instruction-tuning set of telecom RAG questions and answers.
- **general 0.20:** SmolTalk `smol-magpie-ultra`.
- **math 0.10:** GSM8K.
- **telecom_docs (off by default):** TCC passages turned into instructions; this one needs the teacher to write the answers.

Answer source (`ANSWER_SOURCE`):
- `dataset`: the teacher scores the dataset's own answer. Fast, no generation step.
- `teacher`: the teacher writes the answer first. Needed for `THINKING="on"`. Resumable, kept in `answers.jsonl`.

Thinking (hybrid only):
- **off:** the prompt ends with the template's empty `<think>\n\n</think>\n\n`, so the student learns the non-thinking format.
- **on:** the teacher writes `<think>…</think>` followed by the answer, and the student is trained on both.

Notes from the real data:
- OTel-LLM answers are **short and extractive**: median about 31 tokens, for example "CT-CDMA systems". KD on dataset answers therefore teaches terse answers. Use `ANSWER_SOURCE="teacher"` for fuller ones.
- The mix ratio counts **conversations**, not tokens. The general slice has much longer answers, so in a small test build telecom was 70% of conversations but only about 24% of answer tokens.

## Knobs that control size and memory

| Knob | Effect |
|---|---|
| `TRAIN_TOKENS`, `EVAL_TOKENS` | size of the data sample (0.5M train tokens by default) |
| `TEACHER_QUANT`, `STUDENT_QUANT` | `bnb4` nf4 (default), `bnb8`, `hqq` with 1/2/3/4/8 bits, or `none` |
| `TOP_K` | cache size on disk = tokens × K × 6 bytes |
| `LOGITS_CHUNK`, `LOSS_CHUNK` | how many positions go through the lm_head at once; lower uses less GPU memory |
| `KD_MODE` | `offline` = teacher and student never share the GPU; `online` = no cache but both are loaded |
| `ALPHA` | 0 = plain CE baseline with no teacher, 1 = KD only |
| `USE_WANDB`, `WANDB_MODE` | tracking on/off; `metrics.jsonl` is written either way |

## The loss

Position *t* predicts token *t+1*, so the student logits and the teacher's top-k are both shifted by one before the loss.

- `topk_tail` (default): the teacher's top-k tokens plus one bin for the rest of the vocabulary. This is the exact teacher distribution at that resolution, and it equals the full KL when K = V. It needs T = 1.
- `topk_renorm`: teacher and student are both renormalized over the teacher's top-k. Works with any T.
- `topk_fullnorm`: the version from `cpt.html`, with the student normalized over the full vocabulary.

## CLI

```
python run_distill.py --dump-config configs/pilot.json
python run_distill.py --config configs/pilot.json --stages build_data,teacher_cache,train,evaluate \
    --set wandb.enabled=true model.teacher_quant.method=hqq model.teacher_quant.bits=3
```
