# AgentTune

**Fine-Tuning Small Language Models (`FunctionGemma-270M`) for Production Slack Tool-Calling**

[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-agenttune--functiongemma--270m--v2-yellow)](https://huggingface.co/smehtagarv/agenttune-functiongemma-270m-v2)
[![Dataset on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-agenttune--slack--tool--calling-blue)](https://huggingface.co/datasets/smehtagarv/agenttune-slack-tool-calling)
[![Companion Bot](https://img.shields.io/badge/GitHub-Mini__Clawdbot-black)](https://github.com/cartel-leader/Mini_Clawdbot)

## Problem Statement

Production Slack assistants like [`Mini_Clawdbot`](https://github.com/cartel-leader/Mini_Clawdbot) rely on large cloud LLMs (`openai/gpt-oss-120b` via Groq) for every incoming message, incurring `~1.35 s` median latency and recurring API token overhead even for routine single-step actions (`list_channels`, `set_reminder`, `send_message`). However, deploying an off-the-shelf 270M Small Language Model (`google/functiongemma-270m-it`) zero-shot fails on custom workspace schemas, Hinglish phrasing, and ambiguity abstention (`38.2%` strict test accuracy).

**AgentTune** solves this via an end-to-end post-training, error-analysis, ablation, and quantization pipeline that fine-tunes `FunctionGemma-270M` (`r=16` LoRA) into a **`50.7 ms` local first-step router** on Apple M2 Metal—gaining **+44.5 percentage points** over the base model (`38.2% -> 82.7%`) and closing **78% of the accuracy gap** to the 120B cloud teacher (`95.5%`) using a `~440x` smaller local model backed by deterministic runtime guardrails.

---

## Key Results (Locked 110-Case Test Set)

Evaluated **once** on `data/test.jsonl` (`110` stratified examples across 4 routing behaviors) after locking all prompts, training data, and hyperparameters on `data/dev.jsonl`:

| Model                                        |       Params        |  Overall Accuracy   | `direct_tool` (55) | `lookup_first` (15) | `confusing_pairs` (15) | `no_tool_ambiguous` (25) |     Median Latency      |
| :------------------------------------------- | :-----------------: | :-----------------: | :----------------: | :-----------------: | :--------------------: | :----------------------: | :---------------------: |
| **Base `functiongemma-270m-it`** (zero-shot) |        270M         | **42/110 (38.2%)**  |   19/55 (34.5%)    |    3/15 (20.0%)     |      4/15 (26.7%)      |      16/25 (64.0%)       |     4816.6 ms (T4)      |
| **AgentTune `v2` (`r=16`)**\*                | 270M (`3.80M` LoRA) | **91/110 (82.7%)**  |         —          |          —          |           —            |            —             | **50.7 ms** (M2 `Q8_0`) |
| **Cloud Teacher (`openai/gpt-oss-120b`)**    |        ~120B        | **105/110 (95.5%)** |   52/55 (94.5%)    |   15/15 (100.0%)    |     14/15 (93.3%)      |      24/25 (96.0%)       |    1351.4 ms (Groq)     |

_\*In manual auditing of `v2` test predictions (`results/errors.md`), 4 of the 19 strict misses were semantically valid tool calls whose free-text arguments fell slightly below the `0.65` lexical token-F1 threshold (`95/110 = 86.4%` functional accuracy)._

---

## Architecture & Production Routing Workflow

```text
Slack User Message (English / Hinglish) + Current Timestamp
│
▼
┌───────────────────────────────────────┐
│ Local Ollama: agenttune-v2 (Q8_0) │
│ ~290 MB | 50.7 ms on Apple M2 Metal │
└───────────────────┬───────────────────┘
│
▼
┌───────────────────────────────────────┐
│ 5 Deterministic Runtime Guardrails │
│ (<1 ms: schema, ISO/cron, Slack IDs) │
└───────────────────┬───────────────────┘
│
┌─────────────────┼─────────────────┐
▼ ▼ ▼
Valid Single Tool Clarification Guardrail Fail /
Call Emitted (tool = null) Multi-Step Lookup
│ │ │
▼ ▼ ▼
Execute Locally Reply Directly Automatic Fallback to
($0 API Cost) in Thread ($0) Groq Cloud Agent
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

## Error Analysis & Iterative Progression (`Stages 1–4`)

1. **Stage 1 — Baseline Failure Audit (`38.2%`):** Auditing the first 20 zero-shot base failures isolated three systematic bottlenecks: over-refusal on Hinglish prompts and custom tools (`12/20`), trigger-happy collapse onto `list_channels{}` (`5/20`), and lexical confusion between `remember`, `forget`, and `set_reminder` (`3/20`).
2. **Stage 2 & 3 — Synthetic Data & `v1` LoRA (`74.0%` dev, `+35.8 pts`):** Generated 850 schema-validated, deduplicated synthetic examples (`722` `train.jsonl` / `128` `val.jsonl`) plus a 50-case stratified `dev.jsonl`. Fine-tuning `unsloth/functiongemma-270m-it` (`r=16`, `lora_alpha=32`, 3 epochs) raised `dev.jsonl` accuracy from `38.2%` to **74.0% (`37/50`)** with zero parse errors.
3. **Stage 4 — Error-Targeted Curation & `v2` (`88.0%` dev, `+14.0 pts` over `v1` -> `82.7%` strict test):** Auditing all 13 `v1` dev misses (`results/errors.md`) exposed three failure clusters: relative date/cron arithmetic (`5/13`), abstention failures caused by a static example channel ID (`C0CPP0Y5EER`) in the developer prompt (`4/13`), and `remember` vs. `forget` + `category` omissions (`4/13`). Scrubbing the prompt placeholder and adding 200 targeted hard examples (`data/generate_v2_hard.py` -> `data/train_v2.jsonl`, 922 rows) pushed `dev.jsonl` to **88.0% (`44/50`)**, unlocking our single evaluation on `data/test.jsonl` (**`82.7%`**, **`+15.4 pts`** over `v1`'s `67.3%`).
4. **Post-Test Error Audit (`19` strict misses on `test.jsonl`):** Auditing the 19 strict misses showed 4 lexical paraphrase near-misses on free-text fields and 15 true errors concentrated in multi-day cron expressions (dropping the second weekday), Hinglish-to-English normalization in `remember(fact=...)`, and borderline abstention prompts.

---

## Stage 5: Controlled Ablations (`data/dev.jsonl`, `n=50`, 3 Seeds)

To isolate key empirical trends, 6 configurations were trained across **3 fixed seeds (`42`, `102`, `2026`)** (`18` runs total) under identical hyperparameters (`3 epochs`, `batch_size=4`, `grad_accum=2`, `lr=2e-4`, cosine schedule, `max_seq_length=2048`, `float32` precision on Tesla T4):

| Configuration          | Dataset                 | Rows | LoRA Rank (`Trainable Params`) | Seed 42 | Seed 102 | Seed 2026 |   Mean (Min–Max Range)    | Δ vs. `v2_baseline` | Avg Train Time |
| :--------------------- | :---------------------- | :--: | :----------------------------- | :-----: | :------: | :-------: | :-----------------------: | :-----------------: | :------------: |
| **`v2_baseline`**      | `train_v2.jsonl` (100%) | 922  | `r=16` (`3.80M` / `1.40%`)     |  86.0%  |  90.0%   |   86.0%   | **87.3%** (`86.0%–90.0%`) |          —          |    48.9 min    |
| **`abl_no_target200`** | `train.jsonl` (100%)    | 722  | `r=16` (`3.80M` / `1.40%`)     |  72.0%  |  70.0%   |   72.0%   | **71.3%** (`70.0%–72.0%`) |    **-16.0 pts**    |    38.5 min    |
| **`abl_data_25pct`**   | `train_v2.jsonl` (25%)  | 230  | `r=16` (`3.80M` / `1.40%`)     |  60.0%  |  58.0%   |   60.0%   | **59.3%** (`58.0%–60.0%`) |    **-28.0 pts**    |    12.8 min    |
| **`abl_data_50pct`**   | `train_v2.jsonl` (50%)  | 460  | `r=16` (`3.80M` / `1.40%`)     |  76.0%  |  80.0%   |   80.0%   | **78.7%** (`76.0%–80.0%`) |    **-8.7 pts**     |    25.6 min    |
| **`abl_rank_8`**       | `train_v2.jsonl` (100%) | 922  | `r=8` (`1.90M` / `0.70%`)      |  86.0%  |  88.0%   |   84.0%   | **86.0%** (`84.0%–88.0%`) |    **-1.3 pts**     |    51.9 min    |
| **`abl_rank_32`**      | `train_v2.jsonl` (100%) | 922  | `r=32` (`7.59M` / `2.75%`)     |  90.0%  |  94.0%   |   94.0%   | **92.7%** (`90.0%–94.0%`) |    **+5.3 pts**     |    50.8 min    |

### Key Takeaways

1. **Targeted Hard Slice + Volume (`-16.0 pts` without the 200 rows):** Removing the 200 failure-mode rows (`abl_no_target200`) drops mean dev accuracy from `87.3%` to `71.3%` with non-overlapping ranges (`86–90%` vs. `70–72%`). Because this comparison varies both slice composition and row count (`922` vs. `722`), and the 200 rows targeted `v1` dev failure patterns, dev accuracy is `5.3 pts` higher than held-out test accuracy (`88.0%` vs. `82.7%`).
2. **Data Scaling (`59.3% -> 78.7% -> 87.3%`):** Subsampling `train_v2.jsonl` shows steady gains from `230 -> 460` rows (`+19.4 pts`) and `460 -> 922` rows (`+8.6 pts`) with tight cross-seed variance (`±1–2 pts`). Because epochs were fixed at `3`, smaller subsets also ran proportionally fewer gradient steps (`87` and `174` vs. `348`), combining data volume and optimization budget.
3. **LoRA Rank Capacity (`r=32` is promising on dev):** `r=8` retains `86.0%` (`-1.3 pts`) with half the parameters, while `r=32` (`7.59M` trainable params) reaches `92.7%` mean dev accuracy (`+5.3 pts`). Because `+5.3 pts` on `n=50` equals ~2.7 examples and seed ranges touch at `90.0%`, we treat `r=32` as promising on dev and keep `v2` (`r=16`) locked as our unbiased test benchmark.

---

## Stage 6: GGUF Quantization & Local Deployment (`MacBook Air M2`)

To serve `AgentTune v2` locally inside `Mini_Clawdbot`, the merged 16-bit checkpoint was exported to **`Q8_0` GGUF** and verified against `data/dev.jsonl` (`n=50`) prior to Ollama registration:

| Artifact                                        |  File Size  | `dev.jsonl` Accuracy |  `lookup_first`  | `confusing_pairs` | M2 Metal Decode Speed | 8-Token Tool Call Latency |
| :---------------------------------------------- | :---------: | :------------------: | :--------------: | :---------------: | :-------------------: | :-----------------------: |
| `adapter_v2` (16-bit PyTorch ref)               |  517.7 MB   |  **44/50 (88.0%)**   |   8/8 (100.0%)   |   7/7 (100.0%)    |           —           |             —             |
| **`agenttune-functiongemma-270m-v2-q8_0.gguf`** | **~290 MB** |  **45/50 (90.0%)**   | **8/8 (100.0%)** | **7/7 (100.0%)**  |    **141.4 tok/s**    |        **50.7 ms**        |

- **Exact Template & Stop-Token Parity:** Rendering `adapter_v2/chat_template.jinja` via Jinja2 in Ollama `raw: true` mode (with duplicate `<bos>` stripping and `<end_function_call>` as an explicit stop token) prevents template skew and cuts local generation latency from `1131 ms` (unstopped loop) to **`50.7 ms`**.
- **5 Deterministic Runtime Guardrails (`Mini_Clawdbot/local_router.py`):** Every local prediction passes `<1 ms` checks for (1) allowed tool name, (2) strict JSONSchema argument keys/types, (3) ISO-8601 datetime and 5-field cron syntax, (4) live cached Slack `channel_id` / `job_id` grounding, and (5) single-call delimiter integrity—falling back automatically to Groq on any violation.

---

## Limitations

- **Fixed 11-Tool Scope:** Fine-tuned and evaluated strictly on the 11 Slack workspace tools defined in `data/tools.json`. Adding new MCP or custom tools requires generating new schema-aligned training rows and retraining the LoRA adapter.
- **Small 50-Row Dev Set (`data/dev.jsonl`):** Hyperparameter selection, ablation comparisons, and quantization verification rely on a 50-example stratified dev set (`1` example = `2.0 pts`), so small deltas (such as `+5.3 pts` for `r=32` or `+2.0 pts` for `Q8_0`) carry finite-sample variance.
- **Single-Turn First-Step Routing Only:** Designed strictly to emit the first tool call or a clarifying question (`tool: null`). Multi-step tool chaining (e.g., `list_channels` followed by `send_message` using the resolved ID) and complex multi-day cron expressions delegate back to the cloud Groq agent.
- **Lexical Paraphrase Scorer (`Token-F1 >= 0.65`):** `eval/score.py` grades free-text fields (`text`, `message`, `query`, `fact`) via surface token-overlap F1 rather than semantic equivalence, which penalizes valid English/Hinglish paraphrases (accounting for 4 of the 19 strict test misses).

---

## Repository Structure

```text
agenttune/
├── adapter_v2/
│ ├── adapter_config.json # LoRA r=16 configuration
│ └── chat_template.jinja # Exact Gemma-3 function-calling template used at runtime
├── artifacts/
│ └── agenttune-functiongemma-270m-v2-q8_0.gguf # Quantized local GGUF (~290 MB, gitignored)
├── data/
│ ├── tools.json # Exported schemas for 11 Mini_Clawdbot Slack tools
│ ├── generate.py # Base synthetic dataset generator (722 train / 128 val)
│ ├── generate_v2_hard.py # Error-targeted hard slice generator (+200 rows)
│ ├── split.py # Stratified train / val / dev / test splitter
│ ├── validate.py # Schema, format, and anti-leakage validator
│ ├── train.jsonl # v1 training set (722 rows)
│ ├── train_v2.jsonl # v2 training set (922 rows)
│ ├── val.jsonl # Validation loss split (128 rows)
│ ├── dev.jsonl # Stratified dev evaluation set (50 rows)
│ └── test.jsonl # Locked 110-example held-out test set
├── eval/
│ ├── SPEC.md # Formal grading specification and rules
│ └── score.py # Native FunctionGemma parser + deterministic scorer
├── notebooks/
│ └── 01_baseline.ipynb # Colab/Kaggle training, inference, and scoring pipeline
├── scripts/
│ └── run_ablation.py # Config-driven multi-seed ablation runner
├── results/
│ ├── baselines.md # Stage 1 base vs. cloud teacher comparison
│ ├── errors.md # Stage 3/4 error audit & lexical vs. functional breakdown
│ ├── ablations.md # Stage 5 18-run ablation report
│ ├── quant_eval_summary.json # Stage 6 F16 vs. Q8_0 GGUF dev.jsonl verification
│ ├── pred_base.jsonl # Raw outputs and latencies for Base FunctionGemma-270M
│ ├── pred_groq.jsonl # Raw outputs and latencies for Groq ceiling baseline
│ ├── pred_v1_dev.jsonl # v1 dev predictions (37/50)
│ ├── pred_v2_test.jsonl # v2 locked test predictions (91/110 strict)
│ ├── v1_config.md / v2_config.md
│ └── v1_dev_eval.json / v2_test_eval.json
├── Modelfile # Ollama configuration (temperature=0, <end_function_call> stop)
├── decisions.md # Engineering decisions and experimental trade-offs log
└── README.md
```

---

## How to Reproduce

```bash
# 1. Validate dataset formatting, tool schemas, and zero dev/test leakage
python data/validate.py

# 2. Score locked test predictions with exact structured matching + token-F1 text matching
python eval/score.py --gold data/test.jsonl --pred results/pred_v2_test.jsonl

# 3. Run a single ablation seed or full multi-seed sweep (requires CUDA GPU)
python -c "from pathlib import Path; from scripts.run_ablation import run_single_seed; run_single_seed('v2_baseline', 'data/train_v2.jsonl', 1.0, 16, 42, Path('results/ablations'))"

# 4. Download the quantized Q8_0 GGUF (~290 MB) from Hugging Face & register in Ollama
huggingface-cli download smehtagarv/agenttune-functiongemma-270m-v2 agenttune-functiongemma-270m-v2-q8_0.gguf --local-dir artifacts
ollama create agenttune-v2 -f Modelfile
ollama list
```

---

## Project Roadmap

- [x] **Stage 0:** Export 11 tool schemas, freeze 110-prompt `test.jsonl`, and verify `score.py` against 10 broken edge cases.
- [x] **Stage 1:** Benchmark `unsloth/functiongemma-270m-it` (`38.2%`) vs. `openai/gpt-oss-120b` (`95.5%`) and diagnose top 3 failure patterns.
- [x] **Stage 2:** Generate schema-validated, deduplicated English + Hinglish synthetic datasets (`train.jsonl`, `val.jsonl`, `dev.jsonl`).
- [x] **Stage 3:** Fine-tune `unsloth/functiongemma-270m-it` (`v1`, `r=16`) and verify convergence (`74.0%` dev, `0` parse errors).
- [x] **Stage 4:** Run error analysis (`errors.md`), cure prompt leakage + hard slices (`train_v2.jsonl`), reach `88.0%` dev, and evaluate `v2` once on `test.jsonl` (`82.7%` strict).
- [x] **Stage 5:** Execute 18 controlled ablation runs (6 configs × 3 seeds) analyzing targeted curation + volume (`-16.0 pts`), data/step scaling (`59.3% -> 87.3%`), and LoRA rank (`r=8` vs. `r=16` vs. `r=32`).
- [x] **Stage 6:** Export `Q8_0` GGUF (`45/50 = 90.0%` on `dev.jsonl`), serve locally via Ollama on MacBook Air M2 (`50.7 ms`), and wire into `Mini_Clawdbot` with 5 deterministic guardrails + Groq fallback.
