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