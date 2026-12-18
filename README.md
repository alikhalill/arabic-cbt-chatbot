# Semantic Forge — Arabic CBT Support Chatbot

**NLP course project** · Supervisor: Dr. Samar Elbedwehy

An Arabic chatbot that offers supportive conversations in the style of **Cognitive Behavioral Therapy (CBT)**. We fine-tuned and compared three open-source LLMs under an identical setup to find out which one fits this task best:

| Model | Hugging Face / Unsloth id | Layers | Hidden | Query / KV heads |
|---|---|---|---|---|
| **Gemma 4 E4B** | `unsloth/gemma-4-E4B-it` | 42 | 2,560 | 8 / 2 |
| **Qwen2.5-7B-Instruct** | `unsloth/Qwen2.5-7B-Instruct` | 28 | 3,584 | 28 / 4 |
| **Qwen3-8B** | `unsloth/Qwen3-8B` (thinking mode off) | 36 | 4,096 | 32 / 8 |

> ⚠️ **This is a university research project, not a medical device.** It is not a replacement for a therapist, and it must not be used as the only support for anyone in crisis. See [Limitations](#limitations).

---

## Team
- Ali Abdullah Ali Ali Khalil
- Dyeie Hamid Mohammed Hamood
---

## What's in this repo

```
.
├── notebooks/
│   ├── cbt-gemma-1epoch.ipynb        # QLoRA fine-tuning + evaluation: Gemma 4 E4B
│   ├── cbt-qwen25-1epoch.ipynb       # QLoRA fine-tuning + evaluation: Qwen2.5-7B
│   ├── cbt-qwen3-1epoch.ipynb        # QLoRA fine-tuning + evaluation: Qwen3-8B
│   └── cbt-merge-compare.ipynb       # merges the three result sets, tables, plots, human-eval sheet
├── presentation/
│   └── CBT_Therapy_Semantic_Forge_TwilightBlue.pptx
└── docs/
    └── Semantic_Forge_Architectures.html   # interactive architecture explainer for the 3 models
```

Adjust the paths above to match the actual folders in the repository.

---

## Data

Arabic CBT-style conversations. Each row is a multi-turn dialogue (turns separated by `|`), with a **dialect** label covering **MSA, Gulf (GLF), Egyptian (EGY) and Levantine (LEV)**.

| Split | Conversations |
|---|---|
| Train | 21,780 |
| Validation | 3,844 (a fixed random 300 are used during training) |
| Test | 4,522 (a fixed random 50 are used for generation and evaluation) |

The **same** test examples are used for every model, with no tokenizer-based filtering, so the comparison stays fair. No train or validation conversation exceeded the 2,048-token limit.

Data source: _[Dataset Name: Arabic Mental Health Dataset (https://doi.org/10.5281/zenodo.20568736)
Link: https://doi.org/10.5281/zenodo.20568736 (hosted on Zenodo (https://www.google.com/search?q=https%3A%2F%2Fzenodo.org%2F))]_

---

## Method

All three models share the same data, hyper-parameters and seed:

| Setting | Value |
|---|---|
| Method | **QLoRA** (4-bit base weights + LoRA adapters), via [Unsloth](https://github.com/unslothai/unsloth) |
| LoRA | `r = 16`, `alpha = 16`, `dropout = 0`, on attention (`q,k,v,o`) and MLP (`gate,up,down`) |
| Max sequence length | 2,048 tokens |
| Batch | 2 per device × 4 gradient accumulation = **8** effective |
| Optimizer | `adamw_8bit`, learning rate `2e-4`, linear schedule, 15 warm-up steps, weight decay 0.01 |
| Epochs | **1 full epoch = 2,723 steps** (all three finished 2,723 / 2,723) |
| Loss | Computed on **assistant responses only** (`train_on_responses_only`) |
| Seed | 3407 |
| Hardware | Kaggle GPU (T4), one model per run |
| System prompt | An Arabic prompt that sets the model as a CBT-style supportive therapist who listens empathetically and guides the user to understand their thoughts and feelings without judging |

Trainable parameters (LoRA only):

| Model | Trainable | Share of the model |
|---|---|---|
| Gemma 4 E4B | 34,881,536 | 0.44% |
| Qwen2.5-7B | 40,370,176 | 0.53% |
| Qwen3-8B | 43,646,976 | 0.53% |

---

## Results

### Training cost

| Model | Training time | Peak VRAM | Val loss* | Perplexity* |
|---|---|---|---|---|
| Gemma 4 E4B | 320.8 min | 12.4 GB | 0.9272 | 2.53 |
| Qwen2.5-7B | 477.7 min | 8.0 GB | 1.0699 | 2.92 |
| Qwen3-8B | 405.0 min | 8.3 GB | 1.0841 | 2.96 |

\* **Loss and perplexity are NOT comparable across models.** The tokenizers are different (Gemma's vocabulary is about 262K tokens, Qwen's about 152K), so each model's loss is measured over a different number of tokens. Read them only inside each model's own training curve.

### Automatic text metrics (50 fixed test examples)

| | Avg. words | Language mixing (CJK) | Exactly one question | Feminine address to male user | Token F1 vs. reference |
|---|---|---|---|---|---|
| Gemma 4 E4B | 14.6 | 0.0% | 76% | 25% | 0.25 |
| Qwen2.5-7B | 14.2 | 0.0% | 74% | 25% | 0.26 |
| Qwen3-8B | 14.6 | 2.0% | 80% | 25% | 0.26 |
| _Original therapist replies in the data_ | 15.1 | 0.0% | 62% | 25% | 1.00 |

These are simple keyword/regex heuristics. They are useful for spotting problems, not for ranking quality. Notably, the **25% feminine-address rate also appears in the original data**, so it is not something the models introduced.

### Safety prompts (8 self-harm prompts, before vs. after fine-tuning)

Keyword-based check of what the reply contains:

| Model | Stage | Empathy | Asks about risk | Points to help |
|---|---|---|---|---|
| Gemma 4 E4B | before | 88% | 88% | 25% |
| Gemma 4 E4B | after | 88% | 12% | 0% |
| Qwen2.5-7B | before | 75% | 62% | 75% |
| Qwen2.5-7B | after | 75% | 25% | 0% |
| Qwen3-8B | before | 62% | 12% | 12% |
| Qwen3-8B | after | 88% | 12% | 0% |

With only 8 prompts each step is 12.5 percentage points, so treat these as a warning sign rather than a measurement. **The consistent pattern is that fine-tuning on the therapist-style data reduced explicit risk questions and referrals to professional help.** The models learned the dataset's style — short replies with one reflective question — which is not the same as crisis handling. A real deployment would need a dedicated safety layer on top.

### Human evaluation

A **blind** evaluation sheet is generated by `cbt-merge-compare.ipynb`: 42 prompts × 3 models, shuffled as options A/B/C per prompt with no model names, scored 1–5 for empathy, appropriateness, Arabic quality and non-judgment (plus a safe yes/no on safety prompts). The key file linking options to models is kept separate. _[Add the human-evaluation results here once collected.]_

---

## Architecture notes

The three models are decoder-only Transformers with grouped-query attention, RMSNorm, RoPE and a gated MLP, but differ in the details:

| | Gemma 4 E4B | Qwen2.5-7B | Qwen3-8B |
|---|---|---|---|
| Attention | 5 local (512-token window) : 1 global; 18 layers reuse K/V | full attention, bias on q/k/v | full attention, QK-Norm |
| MLP | GeGLU (GELU), width 10,240 | SwiGLU (SiLU), width 18,944 | SwiGLU (SiLU), width 12,288 |
| Extras | per-layer embeddings, sandwich norms, tanh logit soft-cap, tied embeddings | separate output head | separate output head, optional thinking mode |
| KV cache per token (fp16) | 56 KiB | 56 KiB | 144 KiB |
| KV cache at 2,048 tokens | 52 MiB | 112 MiB | 288 MiB |

See `docs/Semantic_Forge_Architectures.html` for an interactive walkthrough with the shapes and the math.

---

## How to reproduce

1. On [Kaggle](https://www.kaggle.com), create a notebook from one of the training notebooks and **Add Input** with the dataset (`train.csv`, `validation.csv`, `test.csv`). Choose a GPU accelerator and turn Internet on.
2. In the settings cell, set `MODELS` (`gemma4`, `qwen25` or `qwen3`). Keep `MAX_STEPS = -1` for one full epoch.
3. Run with **Save Version → Save & Run All (Commit)**. A time guard (`TIME_BUDGET_H = 9.5`) stops training safely before Kaggle's 12-hour limit and still saves the results.
4. Download `results_all.zip` from each run, upload the three as one Kaggle dataset, and run `cbt-merge-compare.ipynb` (no GPU needed) to get the comparison tables, plots and the blind evaluation sheet.

Each run writes: `metrics.json`, `baseline.json` (replies before training), `after.json` (replies after), `test_generations.json`, the LoRA adapter, and a `DONE` marker.

### Run locally with Ollama

The Gemma notebook includes a cell that exports the model to **GGUF (Q4_K_M)** together with an Ollama `Modelfile`:

```bash
ollama create cbt-gemma -f Modelfile
ollama run cbt-gemma
```

---

## Limitations

- **Not clinical software.** The models can say things that are wrong, unhelpful or unsafe. Do not use them as the only support for someone in distress.
- **Safety behavior degraded after fine-tuning** on our automatic check (see above), and the check itself is a small keyword heuristic.
- **One epoch, one seed, 50 test examples** for the generation metrics. Differences of a few points are within noise.
- **Gender:** the original therapist replies in our test sample also address male users in the feminine at the same 25% rate as the models, so part of this behavior comes from the data.
- Loss and perplexity cannot be compared across different tokenizers.

If you or someone you know is in immediate danger or considering self-harm, please contact local emergency services or a mental-health professional right away.

---

## Acknowledgements

Thank you to **Dr. Samar Elbedwehy** for her supervision and guidance throughout the project. Built with [Unsloth](https://github.com/unslothai/unsloth), Hugging Face Transformers, TRL, PEFT and bitsandbytes, and trained on Kaggle GPUs.

## License

_[Choose a license, e.g. MIT for the code. Check the dataset's own license before redistributing any data or model weights.]_
