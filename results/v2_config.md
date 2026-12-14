# AgentTune v2 — Fine-Tuning Configuration

- **Base Model:** `unsloth/functiongemma-270m-it`
- **Dataset:** `data/train_v2.jsonl` (922 rows = 722 `v1` + 200 targeted error-slice rows) | `data/val.jsonl` (128 rows)
- **What Changed vs `v1` (Controlled Variables):**
  1. Replaced realistic example ID `(e.g. C0CPP0Y5EER)` with placeholder `(e.g. CXXXXXXXXXX)` in `build_dev_prompt` to eliminate prompt-ID leakage (`d45`).
  2. Added 200 deterministic rows targeting `v1` dev failures: 60 `set_reminder` (varied `now` timestamps + offsets), 60 `schedule_recurring_message` (`:15/:30/:45` minutes, 24-hr Hinglish, multi-day crons), 40 `remember`/`forget` contrast rows (with `category`), and 40 `no_tool_ambiguous` (`None`) rows.
- **Unchanged Hyperparameters:** `r=16`, `lora_alpha=32`, `lora_dropout=0`, all 7 linear layers, `lr=2e-4`, cosine schedule, `warmup_ratio=0.06`, `epochs=3`, effective batch size `8`, `fp16=True`, `max_seq_length=2048`.
