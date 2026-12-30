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
| 2 | build_data | The teacher reads passages from telecom documents (GSMA Telco-Common-Corpus: 3GPP 50%, IETF 28%, patents 10%, other 12%) and writes **one question–answer pair** per passage. The pairs become chat conversations; some are held out for eval. |
| 3 | teacher_cache | Run the teacher **once** over all the conversations and save its **top-64 tokens and their probabilities** for every position to disk. After that the teacher is unloaded, so the two models never share the GPU. |
| 4 | train | Train the student on the answer tokens: loss = α·KD (match the teacher's distribution) + (1−α)·CE (predict the real next token). α = 0.5 by default. |
| 5 | evaluate | Compare the untouched student with the distilled one on held-out Q&A answers: perplexity per slice, and how often the student's top choice matches the teacher's. |

## One training run on telecom Q&A
- The corpus is plain documents with no questions, so the **teacher writes one question–answer
  pair** for each passage it reads.
- The student is trained on question → answer **without the passage**, so the knowledge has to
  go into its weights. It copies the teacher's probabilities on every answer token.
- One pass teaches both the facts and how to answer them. There's no separate raw-text phase, so
  no GPU time is spent caching and training on whole documents.
- **Proof:** on held-out telecom Q&A the distilled student should beat the base student
  (lower answer perplexity, more agreement with the teacher).

## The data: telecom only
- Everything comes from GSMA Telco-Common-Corpus. There is no general chat, math or web text.
- 3GPP TDocs and IETF RFCs are upweighted, patents are downweighted, and chunks under 150 tokens
  are skipped.
- Q&A are in the student's chat template, with the loss only on the answer tokens. Chat students
  only: `Qwen3-4B-Instruct-2507` (the default) or the `Qwen3-4B` hybrid.

## Dry run and full run
- **Dry run, now (pilot):** a 4-bit teacher, a 4-bit student trained through LoRA adapters
  (QLoRA), 1,040 Q&A pairs (`DATA_FRACTION = 0.02`), on one Colab GPU (Colab, Kaggle or local). The goal is **to prove
  every stage runs end to end**, not to get a good model.
- **Full run, later (rented A100/H100):** the same code with bf16 everywhere, full-weight
  training (no LoRA) and much more data (`DATA_FRACTION` 0.1, then up to 1.0 = 52,000 Q&A pairs, mostly teacher generation time). Only the knobs change.

## The pilot passes when
The teacher writes one Q&A pair for most passages. The tokenizer check passes. The cache
verifies. Both KD and CE loss go down. Answer perplexity beats the base student. The saved
adapter reloads for the evaluation.

## Where things live
- `distill.ipynb`: every knob and one cell per stage.
- `run_distill.py`: the same stages from a terminal.
- `distill/`: the code (config, models, data, chat_data, synth_qa, teacher_cache, losses, trainer, benchmark, pipeline).
- `cpt.html`: the original technical plan.
