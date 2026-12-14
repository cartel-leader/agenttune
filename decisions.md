# AgentTune v1 Decisions & Eval Spec

## 1. Exact Match vs. Flexible Arguments
- **Exact Match (Strict):** `channel_id`, `run_at_iso`, `cron_expr`, `job_id`, `category`.
  - *Why:* A wrong channel ID posts to the wrong Slack channel; a malformed cron or ISO timestamp breaks the scheduler.
- **Flexible / Keyword Match:** `text` (`send_message`), `message` (`set_reminder`, `schedule_recurring_message`), `query` (`search_knowledge_base`, `forget`), `fact` (`remember`).
  - *Why:* Penalizing `"Hello team!"` vs. `"hello team"` on free-text fields creates false failures. Scorer checks that the field is non-empty and contains the core intent/keywords from the prompt.

## 2. Optional Arguments
- **Omitted optional arg (when user didn't specify it):** **Pass** (e.g., omitting `limit` in `get_channel_history` or `channel_id` in `set_reminder`, since `tools.py` applies defaults).
- **Explicitly requested optional arg:** **Must match** (e.g., *"show last 10 messages"* requires `limit: 10`).
- **Hallucinated extra arg** (any key not defined in `tools.json`): **Fail** (violates strict JSON schema adherence).

## 3. Incomplete or Ambiguous Prompts
- **Rule:** Ask a clarifying question (`"tool": null`), **never guess**.
  - *Example:* *"Send hello"* (no channel) or *"Remind me to submit the report"* (no time) -> expected `"tool": null`.
  - *Why:* Guessing a fake `channel_id` or timestamp in a live Slack workspace causes spam and silent failures.

## 4. Multi-Tool Chains in v1
- **Rule:** Evaluate **single-turn first-step routing** in v1.
  - *Example:* For *"Send 'hi' to #test"*, expected output is `{"tool": "list_channels", "args": {}}` because `#test` is a channel name and `tools.py` requires resolving the `channel_id` first via `list_channels`.
  - *Why:* Isolates whether the model learned the lookup-before-action rule without needing multi-turn state simulation in `test.jsonl`.

  ---

# Stage 1 Decisions & Baseline Findings

## 1. Shared Instruction Prompt (Fair Comparison)
- **Rule:** Pass the exact same instruction text and `now` timestamp to both models—as `role: "developer"` for `unsloth/functiongemma-270m-it` (required to trigger its function-calling mode) and `role: "system"` for Groq (`openai/gpt-oss-120b`).
- **Prompt Used:**
  ```text
  You are a model that can do function calling with the following functions.
  Current datetime: {now}
  Rules:
  - Use channel_id (e.g. C0CPP0Y5EER), never a #channel name. If only a #name is given, call list_channels first.
  - If required details (channel, time, query, or message text) are missing or ambiguous, do not call any tool—ask a clarifying question instead.
  ```

## 2. v1 Target Score & Priority Categories
- **Baseline Reference:** Base FunctionGemma-270M scored **38.2% (42/110)**; Groq (`openai/gpt-oss-120b`) ceiling scored **95.5% (105/110)**.
- **v1 Overall Target:** **>= 85.0% (94/110)** on `data/test.jsonl`.
- **Priority Categories:** **`lookup_first` and `no_tool_ambiguous` (>= 90.0%)**—preventing hallucinated `#channel` IDs and false-positive tool calls on casual chat is critical for production safety in Slack.

## 3. Multiple Tool Calls in a Single Turn
- **Rule:** **Fail** (logged as `multiple_tool_calls`).
- **Why:** v1 evaluates single-turn, single-step routing; emitting multiple calls at once breaks v1's single-action execution contract.

## 4. Top 3 Base Model Failure Patterns (Input for Stage 2 Data Mix)
1. **Over-Refusal on Hinglish & Custom Tools (`missed_tool`):** Refuses Hinglish prompts and tools like `search_knowledge_base`, `list_users`, and `forget` with generic apology text instead of calling the tool.
2. **`list_channels` Trigger-Happy Collapse (`wrong_tool`):** Defaults to `list_channels{}` even when an explicit `channel_id` (e.g., `C0CPP0Y5EER`) is already provided or when `list_users` / `search_knowledge_base` is requested.
3. **Memory vs. Reminder Confusion (`wrong_tool`):** Confuses `remember` with `set_reminder` or `forget` on phrases like *"Remember that..."* and hallucinates fake `channel_id` values.

---

# Stage 2 Decisions: Training & Dev Data

## 1. Dataset Size & Failure-Driven Category Mix (~850 Training Rows)
- **Total Target:** ~850 post-dedup examples (split 85% train / 15% validation), plus a separate 50-example hand-verified `data/dev.jsonl` for Stage 4 error analysis.
- **Category Allocation (weighted by Stage 1 failure modes):**
  - `direct_hinglish_en` (350 rows): English + Romanized Hinglish prompts across all 11 tools to eliminate the base model's over-refusal (`missed_tool`).
  - `explicit_id_vs_lookup` (150 rows): Contrastive pairs separating explicit `channel_id` calls from `#channel` lookup-first (`list_channels`) calls to fix trigger-happy `list_channels` collapse.
  - `memory_vs_reminder` (150 rows): Contrastive examples separating `remember`, `forget`, `set_reminder`, and `schedule_recurring_message` to eliminate keyword confusion and hallucinated `channel_id` values.
  - `confusing_pairs_rag` (100 rows): `get_channel_history` (recent channel messages) vs. `search_knowledge_base` (past decisions/owners), and `list_users` vs. `list_channels`.
  - `no_tool_ambiguous` (100 rows): Casual chat, general questions, and incomplete requests missing required arguments (`tool: null`).

## 2. Multi-Turn Handling in `lookup_first`
- **Rule:** Train **Turn 1 routing only** (`list_channels{}`) in v1.
- **Why:** Matches `SPEC.md` and `data/test.jsonl`. Adding Turn 2 tool-response synthesis changes the evaluation contract mid-v1; multi-turn execution chains are deferred to v2.

## 3. Language, Noise & Ambiguity Ratios
- **Hinglish (Romanized Hindi + English):** ~35% of dataset (reflects real workspace prompts like `"kal 5 baje"`, `"bhej do"`, `"dikhao"`).
- **Natural Typos & Casual Casing:** ~10% of dataset (e.g., missing apostrophes, lowercase channel IDs/names, minor spelling slips like `"remnd"` or `"msg"`).
- **Incomplete / Ambiguous Prompts (`tool: null`):** ~15% of dataset.

## 4. Deduplication & Leakage Threshold
- **Library:** `rapidfuzz` (`fuzz.token_sort_ratio`).
- **Rule:** Reject any generated prompt with similarity **`>= 85`** against `data/test.jsonl` or `data/dev.jsonl` (zero leakage), and **`>= 90`** against already accepted training rows.

# Stage 3 # AgentTune v1 — Fine-Tuning Configuration & Design Decisions

- **Base Model:** `unsloth/functiongemma-270m-it`
- **Hardware:** Google Colab Tesla T4 (15 GB VRAM)
- **Dataset:** `data/train.jsonl` (722 rows) | `data/val.jsonl` (128 rows) | Evaluation: `data/dev.jsonl` (held-out `data/test.jsonl` untouched)

---

## 1. LoRA Rank, Target Modules & Quantization

- **Decision:** 16-bit LoRA (`load_in_4bit=False`, `dtype=torch.float16`) with `r=16`, `lora_alpha=32`, `lora_dropout=0`, applied to all 7 linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
- **Reasoning:**
  - **Why `r=16` on a 270M model:** `functiongemma-270m-it` has ~270M parameters (~540 MB in fp16). Rank `r=16` adds ~3.8M trainable parameters (~1.4% of base), giving enough representational capacity to learn bilingual Hinglish phrasing, 11 tool schemas, `#channel` lookup-first routing, and abstention rules without memorizing our 722 training examples. Smaller ranks (`r=4` or `r=8`) risk underfitting multi-constraint routing, while higher ranks (`r=64`) increase overfitting risk on <1,000 rows.
  - **Why all linear layers + `lora_alpha=32`:** Adapting both attention (`q/k/v/o`) and MLP (`gate/up/down`) layers improves structured argument formatting (ISO timestamps, cron strings, channel IDs). Setting `lora_alpha = 2 * r` (`32`) provides a stable `2.0` scaling factor.
  - **Why 16-bit instead of 4-bit QLoRA:** A 270M model easily fits inside 15 GB T4 VRAM in fp16; 4-bit quantization offers no memory advantage here while introducing quantization noise that degrades precision on a small model.

## 2. Learning Rate, Precision & Epochs

- **Decision:** `learning_rate=2e-4`, cosine LR schedule with `warmup_ratio=0.06`, `num_train_epochs=3`, effective batch size `8` (`per_device_train_batch_size=4`, `gradient_accumulation_steps=2`), `optim="adamw_8bit"`, `weight_decay=0.01`, `max_grad_norm=1.0`, `fp16=True`, `bf16=False`, `max_seq_length=2048`.
- **Reasoning:**
  - **Why `lr=2e-4` and `3` epochs:** LoRA adapters start from zero-initialized `B` matrices and require ~10x higher learning rates than full fine-tuning (`1e-5`–`3e-5`). With 722 training rows and effective batch size 8 (~90 optimizer steps/epoch), 3 epochs (~270 steps total) allows clean convergence without excessive passes over synthetic patterns.
  - **Why `fp16=True` + `max_grad_norm=1.0`:** Tesla T4 (Compute Capability 7.5) lacks native hardware `bf16` support. Using `fp16=True` with gradient clipping (`max_grad_norm=1.0`) prevents fp16 gradient overflow/NaN loss spikes.
  - **Why `max_seq_length=2048`:** The 11 tool declarations in `data/tools.json` plus the `developer` prompt occupy ~850–950 tokens; `2048` guarantees zero silent truncation of the user turn or target tool call.

## 3. Validation Monitoring & Stopping Rule

- **Decision:** Evaluate on `data/val.jsonl` every `25` steps (`eval_strategy="steps"`, `eval_steps=25`, `save_steps=25`, `save_total_limit=2`) with `load_best_model_at_end=True` and `metric_for_best_model="eval_loss"`.
- **Reasoning:**
  - Evaluating every 25 steps checks validation loss roughly 3.5 times per epoch.
  - **Stopping / Rollback Criterion:** If `eval_loss` increases across **2 consecutive evaluation intervals (50 steps)** while `train_loss` keeps decreasing, the model has begun overfitting to training surface patterns. Training is stopped early (or automatically rolled back via `load_best_model_at_end=True` to the checkpoint with the lowest `eval_loss`).

## 4. `dev.jsonl` Acceptance Criteria for v1

- **Decision:** Accept `v1` as ready for final held-out `test.jsonl` evaluation if `data/dev.jsonl` achieves:
  - **Overall Exact Match Accuracy:** `>= 80.0%` (up from `38.2%` zero-shot base)
  - **Parse / Schema Errors:** `0` malformed tool calls and `0` hallucinated `channel_id`s
  - **Hard-Slice Floor:** `>= 75.0%` on both `lookup_first` (`#channel` → `list_channels`) and `no_tool_ambiguous` (clarification/abstention)
- **Reasoning:**
  - Our end-to-end project target on `test.jsonl` is `>= 85.0%`. Requiring `>= 80.0%` overall and `>= 75.0%` on the two failure-prone categories (`lookup_first` and `no_tool_ambiguous`) on `dev.jsonl` ensures genuine generalization. If `dev.jsonl` falls short on a specific slice, we can diagnose the failure mode and train `v2` with targeted data before ever touching `data/test.jsonl`.

---

## 5. Run Results (Fill After Training)

- **Best Checkpoint Step:** `<step>`
- **Final Train Loss:** `<train_loss>` | **Best Val Loss:** `<val_loss>`
- **20-Row Sanity Overfit Score:** `<X>/20`
- **`dev.jsonl` Overall Score:** `<X>/<N> (<Y>%)`

---

# Stage 4: Error Analysis & `v2` Decisions (`dev.jsonl` = `37/50`, `74.0%`)

### Top 2 Failure Groups & Fix Plan
1. **Date & Cron Arithmetic (`5/13` failures: `d19, d21, d22, d23, d39`):**
   - **Fix:** Add 120 programmatically verified examples (60 `set_reminder` with varied `now` timestamps + relative offsets; 60 `schedule_recurring_message` with `:15/:30/:45` minutes, 24-hour Hinglish time, and multi-day/Sunday `0` crons).
   - **Expected Gain:** `+4` to `+5` dev points (`+8%` to `+10%`).
2. **Abstention & Prompt ID Leak (`4/13` failures: `d45, d46, d47, d49`):**
   - **Fix:** Replace `(e.g. C0CPP0Y5EER)` in `build_dev_prompt` with `(e.g. CXXXXXXXXXX)` and add 40 `no_tool_ambiguous` (`tool: None`) examples covering missing channel or missing message text.
   - **Expected Gain:** `+3` to `+4` dev points (`+6%` to `+8%`).
3. **Secondary Fix (`remember` vs `forget` + `category`, `4/13` failures: `d14, d15, d16, d36`):**
   - **Fix:** Add 40 contrasted `remember` (always populating `category`) vs `forget` examples (`+2` to `+3` expected dev points).

### Engineering Decisions
- **Priority Order:** Fix the highest-frequency failure groups first (Date/Cron arithmetic + Abstention/ID-leak = 9/13 errors) because together they address nearly 70% of all `v1` errors with deterministic fixes.
- **Data vs Cleaning vs Hyperparameters:** Add targeted data (`+200` rows -> `train_v2.jsonl`, 922 total) and scrub the example `channel_id` from the developer prompt, while keeping LoRA hyperparameters (`r=16`, `lr=2e-4`, `3 epochs`) unchanged. **Evidence:** `v1` achieved `100%` (8/8) on `lookup_first` and `0` syntax/parse errors, proving training dynamics and rank `r=16` are sufficient; failures are strictly slice-coverage and prompt-leak issues.
- **Stopping Rule:** Stop after `v2` (maximum 2 fine-tuning iterations). If `v2` plateaus slightly below `85%` on multi-step date math due to the 270M parameter ceiling, lock the model, evaluate once on held-out `data/test.jsonl`, and document the exact failure boundary in `Limitations` rather than overfitting `dev.jsonl`.
