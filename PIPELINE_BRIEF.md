# What we are doing: distilling OTel-LLM-14B into Qwen3-4B

## The goal
OTel-LLM-14B-IT is a 14B telecom model: Qwen3, trained on about 400B telecom tokens. It knows
telecom well, but it is expensive to serve. We want a **4B Qwen3 model that behaves like it**:
cheap to run on one GPU, but with the teacher's telecom knowledge. Training a 4B model on 400B
tokens ourselves would cost too much, so we **distill**: the 14B model (the **teacher**) teaches
the 4B model (the **student**).

## Why distillation works here
- On normal training data, the student sees only the one correct next token.
- From the teacher, it gets a **full probability distribution** at every position: "60% *gNB*,
  20% *eNB*, 5% *base station*…". That shows which answers were close and which were far off,
  so the student learns more per token and needs fewer tokens.
- This only works if both models split text into the same tokens. Teacher and student are both
  Qwen3 with the same 151,936-token vocabulary, so we can match them position by position
  (**logit distillation**, the strongest form).

## The pipeline (one stage per notebook cell; every stage can resume)

| # | Stage | What happens |
|---|---|---|
| 0 | shrink_teacher | The teacher is stored as 59 GB of fp32. Download one shard at a time, convert it to bf16 (~29.5 GB in total) and delete the original, so disk use stays small. |
| 0b | quantize_teacher | Optional: save a 4-bit teacher (~10 GB) so later sessions can skip step 0. |
| 1 | check_tokenizers | Confirm the teacher and student produce identical token ids. Without this, distillation is invalid. |
| 2 | build_data | Stream a **small sample** in a 70% telecom / 25% general / 5% math mix, pack it into fixed-length sequences, and hold out an eval set. |
| 3 | teacher_cache | Run the teacher **once** over all the data and save its **top-64 tokens and their probabilities** for every position to disk. After that the teacher is unloaded, so the two models never share the GPU. |
| 4 | train | Train the student: loss = α·KD (match the teacher's distribution) + (1−α)·CE (predict the real next token). α = 0.5 by default. |
| 5 | evaluate | Compare the untouched student with the distilled one on held-out data: perplexity per slice, and how often the student's top choice matches the teacher's. |
| 6 | generate | Answer the same prompts with the base and distilled students side by side. |

## Two kinds of data, depending on the student
- **Chat mode** (default; student `Qwen3-4B-Instruct-2507`, or the `Qwen3-4B` hybrid): questions and answers
  rendered in the student's chat template. Loss is computed **only on the answer tokens**.
  Telecom = Telco-Common-Corpus as raw text (loss on every token, 70% of trained tokens),
  with 3GPP TDocs, patents and IETF RFCs upweighted. General = SmolTalk (25%), math = GSM8K (5%). The answers can come from
  the dataset (fast) or be written by the teacher (needed when "thinking" is on).
- **Raw mode** (student `Qwen3-4B-Base`): plain documents (Telco-Common-Corpus, FineWeb-Edu,
  OpenWebMath), with loss on every token. This is continued-pretraining style.

## The two phases
- **Phase 1, now (pilot):** a 4-bit teacher, a 4-bit student trained through LoRA adapters
  (QLoRA), about 70k trained tokens (`DATA_FRACTION = 0.0001`), on one cheap GPU (Colab, Kaggle or local). The goal is **to prove
  every stage runs end to end**, not to get a good model.
- **Phase 2, later (rented A100/H100):** the same code with bf16 everywhere, full-weight
  training (no LoRA) and much more data (`DATA_FRACTION` 0.1, then up to 1.0 = ~473M trained tokens). Only the knobs change.

## The pilot passes when
The tokenizer check passes. The cache verifies. Both KD and CE loss go down. Telecom perplexity
beats the base student while general perplexity does not jump. And the saved adapter reloads
and generates text.

## Where things live
- `distill.ipynb`: every knob and one cell per stage.
- `run_distill.py`: the same stages from a terminal.
- `distill/`: the code (config, models, data, chat_data, teacher_cache, losses, trainer, pipeline).
- `cpt.html`: the original technical plan.
