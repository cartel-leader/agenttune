# AgentTune

**Fine-Tuning Small Language Models (`FunctionGemma-270M`) for Production Slack Tool-Calling**

AgentTune is an end-to-end post-training, error-analysis, and ablation pipeline built to replace cloud LLM API calls (`openai/gpt-oss-120b` via Groq) in [`Mini_Clawdbot`](https://github.com/cartel-leader) with a locally hosted, fine-tuned Small Language Model (SLM).

By combining native FunctionGemma delimiters, strict schema-aware evaluation, and error-targeted synthetic data curation, `AgentTune v2` raises held-out test accuracy from **38.2% to 82.7% strict (86.4% functional)** across 11 English/Hinglish workspace tools—closing **84% of the accuracy gap** to a 120B cloud model (`95.5%`) using a **270M local model** (~440× smaller).

---

## Key Results (Locked 110-Case Test Set)

Evaluated **once** on `data/test.jsonl` (`110` stratified examples across 4 routing behaviors) after locking all prompts, training data, and hyperparameters on `data/dev.jsonl`:

| Model | Params | Overall Accuracy | `direct_tool` (55) | `lookup_first` (15) | `confusing_pairs` (15) | `no_tool_ambiguous` (25) | Median Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base `functiongemma-270m-it`** (zero-shot) | 270M | **42/110 (38.2%)** | 19/55 (34.5%) | 3/15 (20.0%) | 4/15 (26.7%) | 16/25 (64.0%) | 4816.6 ms (T4) |
| **AgentTune `v2` (`r=16`, strict)** | 270M (`3.80M` LoRA) | **91/110 (82.7%)** | — | — | — | — | Local SLM |
| **AgentTune `v2` (`r=16`, functional)**\* | 270M (`3.80M` LoRA) | **95/110 (86.4%)** | — | — | — | — | Local SLM |
| **Cloud Teacher (`openai/gpt-oss-120b`)** | ~120B | **105/110 (95.5%)** | 52/55 (94.5%) | 15/15 (100.0%) | 14/15 (93.3%) | 24/25 (96.0%) | 1351.4 ms (Groq) |

*\*In manual auditing of `v2` test predictions (`results/errors.md`), 4 of the 19 strict misses were semantically valid tool calls that fell slightly below the `0.65` lexical token-F1 threshold on free-text fields (`95/110 = 86.4%` functional accuracy).*

---

## Architecture & Workflow

```text
User Message (English / Hinglish) + Current Timestamp
                       │
                       ▼
       ┌───────────────────────────────┐
       │   Fine-Tuned SLM (270M)       │
       │  (unsloth/functiongemma-270m) │
       └───────────────┬───────────────┘
                       │
        ┌──────────────┴──────────────┐
        ▼                             ▼
  Tool Call Emitted             No Tool Call (null)
  <start_function_call>         Clarifying question /
  call:tool_name{args}          conversational reply
        │
        ▼
  Strict Schema & Argument Validation (Mini_Clawdbot Executor)
```

### Supported Workspace Tools (11)
- **Messaging & Channels (4):** `send_message`, `get_channel_history`, `list_channels`, `list_users`
- **Knowledge & Long-Term Memory (3):** `search_knowledge_base`, `remember`, `forget`
- **Scheduling & Reminders (4):** `set_reminder`, `schedule_recurring_message`, `list_reminders`, `cancel_reminder`

---

## Evaluation Design (`Stage 0`)

Before training any model, a **110-example frozen test set (`data/test.jsonl`)** and a deterministic grading harness (`eval/score.py`) were built and verified against 10 intentionally broken edge cases:

- **Strict vs. Flexible Argument Grading:** Exact matching is enforced on structured parameters (`channel_id`, `run_at_iso`, `cron_expr`, `job_id`, `category`); token-overlap F1 (`>= 0.65`) is used on free-text fields (`text`, `message`, `query`, `fact`).
- **Hallucination & Schema Guardrails:** Any invented parameter not defined in `data/tools.json`, unclosed `<start_function_call>` block, or multi-call emission in a single turn is marked as a failure.
- **Lookup-Before-Action Rule:** Prompts referencing `#channel` names without a Slack channel ID must route to `list_channels` first rather than fabricating IDs.
- **Ambiguity & Abstention (`tool: null`):** General chat and requests missing required parameters (e.g., missing channel or reminder time) must abstain from calling tools.

---

## Iterative Progression (`Stages 1–4`)

1. **Stage 1 — Baseline Diagnosis (`38.2%`):** Auditing the first 20 base model failures revealed three systematic bottlenecks: over-refusal on Hinglish prompts and custom tools (`12/20`), trigger-happy collapse onto `list_channels{}` (`5/20`), and lexical confusion between `remember`, `forget`, and `set_reminder` (`3/20`).
2. **Stage 2 & 3 — Synthetic Data & `v1` LoRA (`74.0%` dev):** Generated 850 schema-validated, deduplicated synthetic examples (`722` `train.jsonl` / `128` `val.jsonl`) plus a 50-case stratified `dev.jsonl`. Fine-tuning `unsloth/functiongemma-270m-it` (`r=16`, `lora_alpha=32`, 3 epochs) raised `dev.jsonl` accuracy from `38.2%` to **74.0% (`37/50`)** with zero parse errors.
3. **Stage 4 — Error-Targeted Curation & `v2` (`88.0%` dev → `82.7%` strict / `86.4%` functional test):** Error analysis of `v1` isolated three failure clusters: relative date/cron math (`5/13`), abstention failures caused by a static example channel ID (`C0CPP0Y5EER`) in the developer prompt (`4/13`), and `remember` vs. `forget` + `category` omissions (`4/13`). Scrubbing the prompt placeholder and adding 200 targeted hard examples (`data/generate_v2_hard.py` → `data/train_v2.jsonl`, 922 rows) pushed `dev.jsonl` to **88.0% (`44/50`)**, unlocking our single evaluation on `data/test.jsonl`.

---

## Stage 5: Controlled Ablations (`data/dev.jsonl`, `n=50`, 3 Seeds)

To isolate key empirical trends, 6 configurations were trained across **3 fixed seeds (`42`, `102`, `2026`)** (`18` runs total) under identical hyperparameters (`3 epochs`, `batch_size=4`, `grad_accum=2`, `lr=2e-4`, cosine schedule, `max_seq_length=2048`, `float32` precision on Tesla T4):

| Configuration | Dataset | Rows | LoRA Rank (`Trainable Params`) | Seed 42 | Seed 102 | Seed 2026 | Mean (Min–Max Range) | Δ vs. `v2_baseline` | Avg Train Time |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v2_baseline`** | `train_v2.jsonl` (100%) | 922 | `r=16` (`3.80M` / `1.40%`) | 86.0% | 90.0% | 86.0% | **87.3%** (`86.0%–90.0%`) | — | 48.9 min |
| **`abl_no_target200`** | `train.jsonl` (100%) | 722 | `r=16` (`3.80M` / `1.40%`) | 72.0% | 70.0% | 72.0% | **71.3%** (`70.0%–72.0%`) | **-16.0%** | 38.5 min |
| **`abl_data_25pct`** | `train_v2.jsonl` (25%) | 230 | `r=16` (`3.80M` / `1.40%`) | 60.0% | 58.0% | 60.0% | **59.3%** (`58.0%–60.0%`) | **-28.0%** | 12.8 min |
| **`abl_data_50pct`** | `train_v2.jsonl` (50%) | 460 | `r=16` (`3.80M` / `1.40%`) | 76.0% | 80.0% | 80.0% | **78.7%** (`76.0%–80.0%`) | **-8.7%** | 25.6 min |
| **`abl_rank_8`** | `train_v2.jsonl` (100%) | 922 | `r=8` (`1.90M` / `0.70%`) | 86.0% | 88.0% | 84.0% | **86.0%** (`84.0%–88.0%`) | **-1.3%** | 51.9 min |
| **`abl_rank_32`** | `train_v2.jsonl` (100%) | 922 | `r=32` (`7.59M` / `2.75%`) | 90.0% | 94.0% | 94.0% | **92.7%** (`90.0%–94.0%`) | **+5.3%** | 50.8 min |

### Key Takeaways
1. **Targeted Hard Slice + Volume (`-16.0%` without the 200 rows):** Removing the 200 failure-mode rows (`abl_no_target200`) drops mean dev accuracy from `87.3%` to `71.3%` with non-overlapping ranges (`86–90%` vs. `70–72%`). Note that this comparison varies both slice composition and row count (`922` vs. `722`), and because the 200 rows were designed around `v1` dev failures, dev accuracy is higher than held-out test accuracy (`82.7%` strict / `86.4%` functional).
2. **Data Scaling (`59.3% → 78.7% → 87.3%`):** Subsampling `train_v2.jsonl` shows steady gains from `230 → 460` rows (`+19.4%`) and `460 → 922` rows (`+8.6%`) with tight cross-seed variance (`±1–2%`). Because epochs were fixed at `3`, smaller subsets also ran proportionally fewer gradient steps (`87` and `174` vs. `348`), so the gap combines data volume and training step budget.
3. **LoRA Rank Capacity (`r=32` is promising on dev):** `r=8` retains `86.0%` with half the parameters, while `r=32` (`7.59M` trainable params) reaches `92.7%` mean dev accuracy (`90.0%–94.0%`). Because `+5.3%` on `n=50` equals ~2.7 examples and seed ranges touch at `90.0%`, we treat `r=32` as promising on dev and keep `v2` (`r=16`) locked as our unbiased test benchmark.

---

## Repository Structure

```text
agenttune/
├── data/
│   ├── tools.json                 # Exported schemas for 11 Mini_Clawdbot Slack tools
│   ├── generate.py                # Base synthetic dataset generator (722 train / 128 val)
│   ├── generate_v2_hard.py        # Error-targeted hard slice generator (+200 rows)
│   ├── split.py                   # Stratified train / val / dev / test splitter
│   ├── validate.py                # Schema, format, and anti-leakage validator
│   ├── train.jsonl                # v1 training set (722 rows)
│   ├── train_v2.jsonl             # v2 training set (922 rows)
│   ├── val.jsonl                  # Validation loss split (128 rows)
│   ├── dev.jsonl                  # Stratified dev evaluation set (50 rows)
│   └── test.jsonl                 # Locked 110-example held-out test set
├── eval/
│   ├── SPEC.md                    # Formal grading specification and rules
│   └── score.py                   # Native FunctionGemma parser + deterministic scorer
├── notebooks/
│   └── 01_baseline.ipynb          # Colab/Kaggle training, inference, and scoring pipeline
├── scripts/
│   └── run_ablation.py            # Config-driven multi-seed ablation runner
├── results/
│   ├── baselines.md               # Stage 1 base vs. cloud teacher comparison
│   ├── errors.md                  # Stage 3/4 error audit & lexical vs. functional breakdown
│   ├── ablations.md               # Stage 5 18-run ablation report
│   ├── pred_base.jsonl            # Raw outputs and latencies for Base FunctionGemma-270M
│   ├── pred_groq.jsonl            # Raw outputs and latencies for Groq ceiling baseline
│   ├── pred_v1_dev.jsonl          # v1 dev predictions (37/50)
│   ├── pred_v2_test.jsonl         # v2 locked test predictions (91/110 strict, 95/110 functional)
│   ├── v1_config.md / v2_config.md
│   └── v1_dev_eval.json / v2_test_eval.json
├── decisions.md                   # Engineering decisions and experimental trade-offs log
└── README.md
```

---

## Reproducibility

```bash
# 1. Validate dataset formatting, tool schemas, and zero dev/test leakage
python data/validate.py

# 2. Score predictions with exact structured matching + token-F1 text matching
python eval/score.py --gold data/test.jsonl --pred results/pred_v2_test.jsonl

# 3. Run a single ablation seed or full multi-seed sweep (requires CUDA GPU)
python -c "from pathlib import Path; from scripts.run_ablation import run_single_seed; run_single_seed('v2_baseline', 'data/train_v2.jsonl', 1.0, 16, 42, Path('results/ablations'))"
```

---

## Project Roadmap

- [x] **Stage 0:** Export 11 tool schemas, freeze 110-prompt `test.jsonl`, and verify `score.py` against 10 broken edge cases.
- [x] **Stage 1:** Benchmark `unsloth/functiongemma-270m-it` (`38.2%`) vs. `openai/gpt-oss-120b` (`95.5%`) and diagnose top 3 failure patterns.
- [x] **Stage 2:** Generate schema-validated, deduplicated English + Hinglish synthetic datasets (`train.jsonl`, `val.jsonl`, `dev.jsonl`).
- [x] **Stage 3:** Fine-tune `unsloth/functiongemma-270m-it` (`v1`, `r=16`) and verify convergence (`74.0%` dev, `0` parse errors).
- [x] **Stage 4:** Run error analysis (`errors.md`), cure prompt leakage + hard slices (`train_v2.jsonl`), reach `88.0%` dev, and evaluate `v2` once on `test.jsonl` (`82.7%` strict / `86.4%` functional).
- [x] **Stage 5:** Execute 18 controlled ablation runs (6 configs × 3 seeds) analyzing targeted curation + volume (`-16.0%`), data/step scaling (`59.3% → 87.3%`), and LoRA rank (`r=8` vs. `r=16` vs. `r=32`).
- [ ] **Stage 6:** Export GGUF, serve locally via Ollama on MacBook Air M2, and wire into `Mini_Clawdbot` with confidence-based cloud fallback.