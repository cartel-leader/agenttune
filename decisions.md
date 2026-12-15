# Engineering & Experimental Decisions (`AgentTune`)

This log documents the architectural, data, evaluation, and experimental choices made across **Stages 0–6**, along with the empirical evidence and caveats behind each decision.

---

## Stage 0: Evaluation Contract & Grading Spec (`eval/SPEC.md`, `eval/score.py`)

### 1. Exact Match vs. Flexible Argument Grading
- **Decision:** Enforce **exact match** on structured parameters (`channel_id`, `run_at_iso`, `cron_expr`, `job_id`, `category`) and **token-overlap F1 (`>= 0.65`)** on free-text fields (`text` in `send_message`, `message` in `set_reminder` / `schedule_recurring_message`, `query` in `search_knowledge_base` / `forget`, `fact` in `remember`).
- **Rationale:** A single wrong character in a Slack `channel_id`, ISO timestamp, or cron expression breaks execution, whereas penalizing minor wording differences on free-text summaries creates false negatives.
- **Limitation Observed in Stage 4:** Manual audit of `v2` test outputs showed 4 semantically valid calls missed the `0.65` lexical F1 cutoff (`82.7%` strict vs. `86.4%` functional). Future iterations should pair lexical F1 with an embedding-similarity or LLM-judge check on free-text arguments.

### 2. Optional Arguments & Schema Guardrails
- **Omitted optional arg (when unspecified by user):** **Pass** (e.g., omitting `limit` in `get_channel_history` or `channel_id` in `set_reminder`, where `Mini_Clawdbot` applies defaults).
- **Explicitly requested optional arg:** **Must match** (e.g., *"show last 10 messages"* requires `limit: 10`).
- **Hallucinated extra arg or malformed delimiters:** **Fail** (any key not defined in `data/tools.json`, unclosed `<start_function_call>` block, or multi-call emission in one turn is rejected).

### 3. Single-Turn First-Step Routing, Lookup-First & Abstention
- **Single-Turn First-Step Scope:** Evaluate immediate first-step routing (`tool_name` + `args`, prerequisite lookup, or `tool: null` clarification) rather than multi-turn simulated trajectories, matching `Mini_Clawdbot`'s deterministic Python execution loop.
- **Lookup-Before-Action Rule:** Prompts referencing `#channel` names without a Slack ID must route to `list_channels{}` first rather than guessing a `channel_id`.
- **Ambiguity & Abstention (`tool: null`):** General chat and requests missing required parameters (e.g., *"Send hello"* with no channel or *"Remind me to submit the report"* with no time) must abstain and ask a clarifying question.

---

## Stage 1: Baseline Benchmarks & Failure Diagnosis

### 1. Shared Instruction Prompt & Baseline Reference
- **Decision:** Evaluate both `unsloth/functiongemma-270m-it` (via `role: "developer"`) and `openai/gpt-oss-120b` (via `role: "system"`) on the frozen 110-case `data/test.jsonl` using identical rules and `"now"` timestamps.
- **Baseline Scores:** Base `FunctionGemma-270M` achieved **38.2% (`42/110`)** (`4816.6 ms` median latency on T4); Groq `openai/gpt-oss-120b` achieved **95.5% (`105/110`)** (`1351.4 ms` median latency on LPU).
- **Target:** `>= 85.0%` (`94/110`) overall accuracy, prioritizing `lookup_first` and `no_tool_ambiguous` (`>= 90.0%`) for production safety.

### 2. Top 3 Base Failure Patterns (Input for Stage 2 Data Mix)
1. **Over-Refusal on Hinglish & Custom Tools (`missed_tool` — `12/20` sampled failures):** Apologizes in plain text instead of calling tools on Hinglish queries and custom functions (`search_knowledge_base`, `list_users`, `forget`).
2. **`list_channels` Trigger-Happy Collapse (`wrong_tool` — `5/20`):** Blindly emits `list_channels{}` even when an explicit `channel_id` is given or when `list_users` / `search_knowledge_base` is requested.
3. **Memory vs. Reminder Confusion (`wrong_tool` — `3/20`):** Routes `remember` prompts to `set_reminder` with hallucinated `channel_id` values or confuses `remember` with `forget`.

---

## Stage 2: Synthetic Dataset Design & Anti-Leakage Controls

### 1. Failure-Weighted Category Allocation (`850` Post-Dedup Rows)
- **Split:** `722` training (`data/train.jsonl`, 85%) / `128` validation (`data/val.jsonl`, 15%), plus a separate 50-example stratified `data/dev.jsonl` for Stage 4 error analysis.
- **Mix:** `direct_hinglish_en` (`350`), `explicit_id_vs_lookup` (`150`), `memory_vs_reminder` (`150`), `confusing_pairs_rag` (`100`), and `no_tool_ambiguous` (`100`).
- **Noise & Bilingual Ratios:** ~35% Romanized Hinglish (`"kal 5 baje"`, `"bhej do"`), ~10% natural typos/casual casing, and ~15% incomplete/ambiguous (`tool: null`) prompts.

### 2. Automated Leakage & Deduplication Threshold (`rapidfuzz`)
- **Rule:** Reject any candidate prompt with `fuzz.token_sort_ratio >= 85` against `data/test.jsonl` or `data/dev.jsonl` (strict zero-leakage guarantee), and `>= 90` against existing training rows.

---

## Stage 3: Fine-Tuning Architecture & Training Dynamics (`v1`)

### 1. Full-Precision LoRA (`r=16`, `load_in_4bit=False`)
- **Decision:** Apply 16-bit LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0`, `load_in_4bit=False`) across all 7 linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), yielding `3.80M` trainable parameters (`1.40%` of `271.9M`).
- **Rationale & Runtime Note:** At `270M` parameters, the model fits easily inside 14.5 GB T4 VRAM without 4-bit quantization noise. Because Tesla T4 (Compute Capability 7.5) lacks native `bfloat16` tensor cores and Gemma-3 activations overflow in `float16`, Unsloth automatically executes training in `float32`, preventing NaN gradient spikes on structured tokens (`<start_function_call>`, ISO timestamps, cron fields).

### 2. Optimization & Validation Checkpoint Policy
- **Hyperparameters:** `lr=2e-4`, cosine schedule with `warmup_ratio=0.06`, `num_train_epochs=3`, effective batch size `8` (`batch_size=4`, `grad_accum=2`), `optim="adamw_8bit"`, `weight_decay=0.01`, `max_grad_norm=1.0`, `max_seq_length=2048`.
- **Checkpointing & `v1` Outcome:** Evaluated on `data/val.jsonl` every `25` steps with `load_best_model_at_end=True`. `v1` achieved `0` parse/schema errors and **74.0% (`37/50`)** on `data/dev.jsonl` (`+35.8 pts` over base), triggering targeted Stage 4 error analysis.

---

## Stage 4: Error Analysis & `v2` Iteration

### 1. Diagnostic Findings (`v1` Dev Errors = `13/50`)
1. **Date & Cron Arithmetic (`5/13` errors):** Off-by-one relative day calculations and non-`:00` minute / Sunday (`0`) cron formatting.
2. **Abstention & Prompt ID Leak (`4/13` errors):** A hardcoded example channel ID `(e.g. C0CPP0Y5EER)` in `build_dev_prompt` caused the model to copy placeholder IDs instead of abstaining when a channel was unspecified.
3. **`remember` vs. `forget` + `category` (`4/13` errors):** Omitted required `category` keys on `remember` or confused memory writes with deletions.

### 2. Targeted `v2` Fixes & Locked Test Evaluation
- **Changes Applied:** Scrubbed `(e.g. C0CPP0Y5EER)` to `(e.g. CXXXXXXXXXX)` in `build_dev_prompt` and generated 200 targeted hard examples (`data/generate_v2_hard.py`: 120 date/cron math, 40 missing-slot abstentions, 40 contrasted `remember`/`forget` pairs) to create `data/train_v2.jsonl` (`922` rows), keeping LoRA hyperparameters unchanged.
- **Outcome:** Dev accuracy jumped from **74.0% (`37/50`) to 88.0% (`44/50`)** (`seed=42`). Following our stopping rule, `v2` was locked and evaluated **once** on `data/test.jsonl`, achieving **82.7% (`91/110`) strict** and **86.4% (`95/110`) functional accuracy** (`+44.5 pts` / `+48.2 pts` over base).

---

## Stage 5: Controlled Ablations & Test-Set Integrity Policy

### 1. Multi-Seed Ablation Findings & Caveats (`data/dev.jsonl`, 18 Runs)
- **Targeted Hard Slice + Volume (`abl_no_target200`):** Removing the 200 hard examples dropped 3-seed mean dev accuracy from **87.3% to 71.3%** (`-16.0 pts`, non-overlapping ranges). Note that this comparison varies both targeted slice composition and dataset size (`922` vs. `722` rows), prompt ID-leak scrubbing was not ablated separately, and dev accuracy benefits from designing those 200 rows after auditing `v1` dev failures (which explains the gap between `87.3%` dev mean and `82.7%` strict test accuracy).
- **Data Scaling (`abl_data_25pct` → `50pct` → `100pct`):** Mean dev accuracy scaled monotonically from **59.3% (`230` rows) → 78.7% (`460` rows) → 87.3% (`922` rows)** with low cross-seed variance (`±1–2 pts`). Because `num_train_epochs=3` was held constant, smaller subsets also ran proportionally fewer optimizer steps (`87` and `174` vs. `348`), confounding data volume with step budget.
- **LoRA Rank Capacity (`r=8` vs. `r=16` vs. `r=32`):** `r=8` (`1.90M` params) retained **86.0%** (`-1.3 pts`), while `r=32` (`7.59M` params) reached **92.7%** (`90.0%–94.0%`). Because `+5.3 pts` on `n=50` corresponds to ~2.7 dev examples and the min–max ranges meet at `90.0%`, we classify `r=32` as **promising on dev** rather than conclusively superior without a separate held-out evaluation.

### 2. Test-Set Isolation Policy (Why `v2` Remains Locked)
- **Decision:** Keep `v2` (`r=16`) as our official reported test model (`82.7%` strict / `86.4%` functional on `data/test.jsonl`) and do not overwrite test results with `abl_rank_32` post-hoc.
- **Rationale:** Selecting test models after observing Stage 5 ablation scores on `dev.jsonl` introduces dev-to-test selection bias. `v2` stands as our clean, single-evaluation benchmark, while `r=32` is documented as a promising candidate for future iterations.

---

## Stage 6: GGUF Quantization, Runtime Guardrails & Local M2 Deployment

### 1. Quantization Selection (`Q8_0` vs. `F16` and `Q4_K_M`)
- **Decision:** Merge `adapter_v2` into 16-bit weights and export to **`Q8_0` GGUF (`~290 MB`)** rather than 4-bit (`Q4_K_M`) or unquantized `F16` (`517.7 MB`).
- **Evidence & Rationale:** Compact 270M models have minimal parameter redundancy, making aggressive 4-bit quantization prone to corrupting exact Slack IDs and cron tokens. Verified on `data/dev.jsonl` (`n=50`) via `llama.cpp`, `Q8_0` achieved **90.0% (`45/50`)** (`100.0%` on both `lookup_first` and `confusing_pairs`)—showing zero quantization drop vs. the 16-bit `seed=42` reference (`88.0%`) while halving memory footprint and running at **141.4 tok/s** on Apple M2 Metal.

### 2. Training–Inference Template & Stop-Token Parity
- **Decision:** Serve `agenttune-v2` via Ollama `/api/generate` with `"raw": true`, rendering `adapter_v2/chat_template.jinja` directly via Jinja2, stripping the leading `<bos>` token (to prevent double-BOS shifting), and adding `<end_function_call>` alongside `<end_of_turn>` and `<eos>` as explicit stop tokens in `Modelfile`.
- **Impact:** Bypassing Ollama's generic chat-tool wrapper preserved exact `<start_function_declaration>` / `<escape>` delimiter parity, while stopping on `<end_function_call>` eliminated post-call generation loops and reduced local single-call latency from `1131.4 ms` (`160` tokens) to **`50.7 ms`** (`8` tokens).

### 3. Hybrid SLM-First Routing + 5 Deterministic Runtime Guardrails (`Mini_Clawdbot/local_router.py`)
- **Decision:** Deploy `AgentTune v2` as a local first-step router in `Mini_Clawdbot` guarded by 5 deterministic `<1 ms` checks before executing any tool locally:
1. **Tool Whitelist:** Rejects any tool name outside the 11 schemas in `data/tools.json`.
2. **JSONSchema Validation:** Rejects hallucinated keys, missing required parameters, or type/enum mismatches.
3. **Domain Syntax Checks:** Validates ISO-8601 `run_at_iso` timestamps and 5-field `cron_expr` strings.
4. **Live Entity Grounding:** Verifies `channel_id` against a 5-minute TTL-cached Slack workspace channel list (`0 ms` per-turn overhead) and `job_id` against active scheduled jobs.
5. **Delimiter & Single-Turn Integrity:** Rejects truncated or multi-call outputs, executes valid single-step calls locally (`$0` API cost), replies directly on `tool: null` clarifications, and escalates multi-step `#channel` lookups or any guardrail failure to the Groq cloud agent.

### 4. Artifact Distribution Policy (`.gitignore` + External Binary Hosting)
- **Decision:** Exclude `artifacts/*.gguf` (`~290 MB`) from Git commits via `.gitignore` (avoiding GitHub's 100 MB file limit) while version-controlling `adapter_v2/`, `Modelfile`, `data/tools.json`, and `results/quant_eval_summary.json`, hosting the prebuilt `.gguf` binary separately via GitHub Releases / Hugging Face Hub for one-command reproduction.
