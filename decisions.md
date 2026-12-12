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