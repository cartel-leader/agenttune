# AgentTune

**Fine-Tuning Small Language Models (`FunctionGemma-270M`) for Production Slack Tool-Calling**

AgentTune is an end-to-end post-training and evaluation pipeline built to replace cloud LLM API calls (`openai/gpt-oss-120b` via Groq) in [`Mini_Clawdbot`](https://github.com/cartel-leader) with a locally hosted, fine-tuned Small Language Model (SLM). The goal is to achieve near-cloud routing accuracy (`>= 85%`) on 11 workspace tools—including Hinglish queries, channel-ID lookup routing, RAG search, memory operations, and ISO-8601/cron scheduling—while running locally on consumer hardware via Ollama.

---

## Architecture & Workflow

```text
User Message (English / Hinglish) + Current Timestamp
                       │
                       ▼
       ┌───────────────────────────────┐
       │   Fine-Tuned SLM (270M)       │
       │   (unsloth/functiongemma)     │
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
- **Messaging & Channels:** `send_message`, `get_channel_history`, `list_channels`, `list_users`
- **Knowledge & Long-Term Memory:** `search_knowledge_base`, `remember`, `forget`
- **Scheduling & Reminders:** `set_reminder`, `schedule_recurring_message`, `list_reminders`, `cancel_reminder`

---

## Evaluation Design (`Stage 0`)

Before training any model, a **110-example frozen test set (`data/test.jsonl`)** and a deterministic grading harness (`eval/score.py`) were built and verified against 10 intentionally broken edge cases:

- **Strict vs. Flexible Argument Grading:** Exact matching is enforced on `channel_id`, `run_at_iso`, `cron_expr`, `job_id`, and `category`; token-overlap matching is used on free-text fields (`text`, `message`, `query`, `fact`).
- **Hallucination & Schema Guardrails:** Any invented parameter not defined in `data/tools.json`, unclosed `<start_function_call>` block, or multi-call emission in a single turn is marked as a failure.
- **Lookup-Before-Action Rule:** Prompts referencing `#channel` names without a Slack channel ID must route to `list_channels` first rather than fabricating IDs.
- **Ambiguity & Abstention (`tool: null`):** General chat and requests missing required parameters (e.g., missing channel or reminder time) must abstain from calling tools.

---

## Stage 1 Baseline Benchmarks

Both models were evaluated on the identical 110-prompt `data/test.jsonl` benchmark using equivalent system/developer instructions and fixed `"now"` timestamps.

- **v1 Target:** `>= 85.0%` (`94/110`) overall accuracy, with `>= 90.0%` on `lookup_first` and `no_tool_ambiguous`.
- **Hardware Note:** `unsloth/functiongemma-270m-it` ran locally on a Colab Tesla T4 GPU (16-bit precision); `openai/gpt-oss-120b` ran on Groq's remote cloud LPU infrastructure, so latencies are not hardware-equivalent.

| Model | Overall | `direct_tool` (55) | `lookup_first` (15) | `confusing_pairs` (15) | `no_tool_ambiguous` (25) | Median Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base `functiongemma-270m-it`** | **42/110 (38.2%)** | 19/55 | 3/15 | 4/15 | 16/25 | 4816.6 ms |
| **Groq (`openai/gpt-oss-120b`)** | **105/110 (95.5%)** | 52/55 | 15/15 | 14/15 | 24/25 | 1351.4 ms |
| **v1 Target (Fine-Tuned)** | **>= 94/110 (85.0%)** | — | >= 14/15 | — | >= 23/25 | Local M2 (GGUF) |

---

## Stage 1 Failure Analysis (Base Model Diagnosis)

Manual inspection of the first 20 failures from `results/pred_base.jsonl` revealed three systematic failure modes driving the `38.2%` baseline score:

1. **Over-Refusal on Hinglish & Custom Workspace Tools (`missed_tool` — 12/20 sampled failures)**
   - **Observation:** The untrained model frequently refuses Hinglish prompts (`t003`, `t005`, `t018`, `t022`, `t025`, `t028`) and workspace tools (`search_knowledge_base`, `list_users`, `forget`) with generic apology text (*"I apologize, but I cannot assist..."*) instead of invoking the tool.
   - **Mitigation:** Include balanced English + Hinglish training examples across all 11 tools in Stage 2 synthetic data.

2. **`list_channels` Trigger-Happy Collapse (`wrong_tool` — 5/20 sampled failures)**
   - **Observation:** Because `list_channels` requires zero arguments and the prompt mentions resolving `#channel` names first, the model blindly defaults to `list_channels{}` even when a valid `channel_id` (`C0CPP0Y5EER`) is already provided (`t006`, `t008`, `t009`) or when `list_users` / `search_knowledge_base` is requested (`t016`, `t023`).
   - **Mitigation:** Train on contrastive pairs contrasting explicit `channel_id` calls against `#channel` lookup-first calls.

3. **Lexical Confusion Across Memory & Reminder Tools (`wrong_tool` — 3/20 sampled failures)**
   - **Observation:** Triggered by keywords like *"Remember"*, the model routes durable memory writes (`remember` in `t026`, `t027`) to `set_reminder`—hallucinating invalid `channel_id` values (`"default"`, `"qwen2.5-1.5B-Instruct"`)—or confuses `remember` with `forget` (`t030`).
   - **Mitigation:** Generate dedicated contrastive examples separating `remember` (preferences/decisions/commitments), `forget` (deletion), and `set_reminder` (time-anchored alerts).

---

## Repository Structure

```text
agenttune/
├── data/
│   ├── tools.json          # Exported OpenAI-compatible schemas for 11 Slack tools
│   └── test.jsonl          # Frozen 110-example benchmark across 4 categories
├── eval/
│   ├── SPEC.md             # Formal grading specification and rules
│   └── score.py            # Self-tested deterministic evaluation scorer
├── notebooks/
│   └── 01_baseline.ipynb   # Colab T4 baseline inference and scoring pipeline
├── results/
│   ├── baselines.md        # Stage 1 benchmark table and hardware notes
│   ├── pred_base.jsonl     # Raw outputs and latencies for Base FunctionGemma-270M
│   └── pred_groq.jsonl     # Raw outputs and latencies for Groq ceiling baseline
├── decisions.md            # Engineering decisions and design trade-offs log
└── README.md
```

---

## Project Roadmap

- [x] **Stage 0:** Export tool schemas, freeze 110-prompt `test.jsonl`, and verify `score.py` against 10 broken outputs.
- [x] **Stage 1:** Benchmark `unsloth/functiongemma-270m-it` (38.2%) vs. `openai/gpt-oss-120b` (95.5%) and diagnose top 3 failure patterns.
- [ ] **Stage 2:** Generate ~850 targeted synthetic training examples via Groq with automated schema validation and anti-leakage deduplication.
- [ ] **Stage 3:** Fine-tune `functiongemma-270m-it` on Colab T4 (sanity-overfit on 20 rows first, then full train/val run).
- [ ] **Stage 4:** Run validation error analysis (`errors.md`) and iterate to `v2` until hitting `>= 85%` target.
- [ ] **Stage 5:** Run controlled ablations (dataset size, LoRA rank vs. full fine-tuning).
- [ ] **Stage 6:** Export GGUF, serve locally via Ollama on MacBook Air M2, and wire into `Mini_Clawdbot` with confidence-based Groq fallback.