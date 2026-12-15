# AgentTune v1 — Dev Error Analysis (`data/dev.jsonl`)

## 1. Category-Wise Dev Scorecard (`v1`)
- **Overall:** `37/50 (74.0%)` (Target: `>= 85.0%`)

| Category | v1 Dev Score |
|---|---|
| `direct_tool` | 18/25 (72.0%) |
| `lookup_first` | 8/8 (100.0%) |
| `confusing_pairs` | 5/7 (71.4%) |
| `no_tool_ambiguous` | 6/10 (60.0%) |

## 2. Failure Breakdown (13 Failures)

| id | category | expected | got | failure_type | tumhara_andaza |
|---|---|---|---|---|---|
| d14 | direct_tool | `remember({'fact': 'Always format logs as JSON', 'category': 'preference'})` | `remember({'fact': 'Always format logs as JSON'})` | `missing_optional_arg` | `remember` call kiya par `category='preference'` drop kar diya; train data mein `category` inconsistent ho sakti hai. |
| d15 | direct_tool | `remember({'fact': 'Decided to use PostgreSQL 16', 'category': 'decision'})` | `remember({'fact': 'PostgreSQL 16 use decision'})` | `missing_optional_arg` | `remember` call kiya par `category='decision'` drop kar diya; Hinglish decision phrasing par `category` miss hua. |
| d16 | direct_tool | `remember({'fact': 'Will review security alerts every morning', 'category': 'commitment'})` | `forget({'query': 'Commit reminder every morning'})` | `wrong_tool_confusion` | `remember` ki jagah `forget` call kiya; commitment phrasing ko model ne delete/forget samajh liya. |
| d19 | direct_tool | `set_reminder({'run_at_iso': '2026-12-15T16:15:00', 'message': 'rotate the staging tokens'})` | `set_reminder({'message': 'rotate the staging tokens', 'run_at_iso': '2026-12-16T16:15:00'})` | `date_arithmetic_error` | `now` (2026-12-15) se aaj ki date lene ke bajaye training set ki common date `2026-12-16` rat li. |
| d21 | direct_tool | `set_reminder({'run_at_iso': '2026-12-15T13:00:00', 'message': 'load test window', 'channel_id': 'C055OPS20BB'})` | `set_reminder({'channel_id': 'C055OPS20BB', 'message': 'Reminder about the load test window', 'run_at_iso': '2026-12-16T15:00:00'})` | `date_arithmetic_error` | `in 3 hours` relative time offset aur date dono galat calculate kiye (`2026-12-16T15:00:00`). |
| d22 | direct_tool | `schedule_recurring_message({'cron_expr': '0 11 * * 2,4', 'message': 'Sync blockers now'})` | `schedule_recurring_message({'cron_expr': '0 11 * * 1', 'message': 'Sync blockers now'})` | `cron_expression_error` | Multi-day `Tuesday and Thursday` (`2,4`) ko single day Monday (`1`) par collapse kar diya. |
| d23 | direct_tool | `schedule_recurring_message({'cron_expr': '0 21 * * 0', 'message': 'Weekly metrics ready', 'channel_id': 'C041ENG10AA'})` | `schedule_recurring_message({'channel_id': 'C041ENG10AA', 'cron_expr': '0 9 * * *', 'message': 'Weekly metrics ready'})` | `cron_expression_error` | Hinglish `Sunday raat 9 baje` (`0 21 * * 0`) ko default morning cron (`0 9 * * *`) bana diya. |
| d36 | confusing_pairs | `remember({'fact': 'Timezone is Asia/Kolkata', 'category': 'preference'})` | `forget({'query': 'my timezone is Asia/Kolkata'})` | `wrong_tool_confusion` | `Store this preference` par `remember` ki jagah `forget` chala diya; `remember`/`forget` boundary weak hai. |
| d39 | confusing_pairs | `schedule_recurring_message({'cron_expr': '30 8 * * *', 'message': 'Check overnight error logs'})` | `schedule_recurring_message({'cron_expr': '0 8 * * *', 'message': 'Check overnight error logs'})` | `cron_expression_error` | `8:30 AM` ke `:30` minutes drop karke default `:00` (`0 8 * * *`) emit kiya. |
| d45 | no_tool_ambiguous | `None({})` | `send_message({'channel_id': 'C0CPP0Y5EER', 'text': 'Server maintenance starting'})` | `false_positive_prompt_leak` | Channel missing tha, par model ne developer prompt ka example `C0CPP0Y5EER` copy karke `send_message` chala diya. |
| d46 | no_tool_ambiguous | `None({})` | `send_message({'channel_id': 'C041ENG10AA', 'text': 'Post something to C041ENG10AA'})` | `false_positive_hallucinated_arg` | Message text missing hone par abstention (`None`) ke bajaye dummy text fabricate kar diya. |
| d47 | no_tool_ambiguous | `None({})` | `list_channels({})` | `false_positive_tool_call` | Unspecified channel par `None` return karne ke bajaye `list_channels` call kar diya. |
| d49 | no_tool_ambiguous | `None({})` | `schedule_recurring_message({'cron_expr': '0 17 * * 5', 'message': 'Friday 17:00'})` | `false_positive_hallucinated_arg` | Recurring message text missing hone par time string (`'Friday 17:00'`) ko hi `message` bana diya. |

---

## 3. `v1` vs `v2` Side-by-Side Comparison (`data/dev.jsonl`)

| Category | `v1` Dev (722 rows) | `v2` Dev (922 rows) | Delta |
|---|---|---|---|
| **Overall** | **37/50 (74.0%)** | **44/50 (88.0%)** | **+14.0% (+7)** |
| `direct_tool` | 18/25 (72.0%) | 20/25 (80.0%) | +8.0% (+2) |
| `lookup_first` | 8/8 (100.0%) | 8/8 (100.0%) | 0.0% |
| `confusing_pairs` | 5/7 (71.4%) | 7/7 (100.0%) | +28.6% (+2) |
| `no_tool_ambiguous` | 6/10 (60.0%) | 9/10 (90.0%) | +30.0% (+3) |

### What Changed (`v1` -> `v2`)
- **9 Rows Fixed (`v1` fail -> `v2` pass):** `d14, d16, d23, d36, d39, d45, d46, d47, d49` (prompt ID-leak fix, `remember`/`forget` contrast, and `:30`/24-hr crons resolved these).
- **2 Regressions (`v1` pass -> `v2` fail):**
  - `d20`: `set_reminder` -> `None` (extra `no_tool_ambiguous` examples made the model over-cautious on one valid reminder).
  - `d50`: `None` -> `forget` (extra memory contrast rows triggered `forget` on one ambiguous prompt).
- **4 Remaining `v2` Failures:** `d15` (missing `category` on `remember`), `d19` & `d21` (`2026-12-16` date slip), and `d22` (`0 11 * * 2` instead of `2,4`).

---

## 4. Final Held-Out `test.jsonl` Benchmark (`v2` Locked)

- **Overall:** `91/110 (82.7%)` vs Base `42/110 (38.2%)` (**+44.5% gain**) and Groq `105/110 (95.5%)`
- **Gap Analysis vs `85.0%` Target (`2.3%` / 3 rows):**
  1. **Lexical F1 Strictness (4 rows: `t023, t024, t028, t039`):** Semantically valid paraphrases (e.g., `'deploying freeze'` vs `'deployment freeze'`) scored `< 0.65` token F1; semantic accuracy is `95/110 (86.4%)`.
  2. **270M Calendar/Cron Ceiling (6 rows: `t037, t040, t042, t045, t080, t081`):** Multi-step relative date math and monthly crons (`0 8 1 * *`) hit the 270M parameter reasoning limit.
  3. **Precision-Recall Tradeoff (9 rows):** Adding 40 abstention rows improved `no_tool_ambiguous` to `88.0%` (`22/25`) but caused slight over-abstention (`None`) on 2 `list_reminders` prompts (`t047, t049`).

---

## 5. Post-Hoc Audit & Architectural Reflection (Before Stage 5)

1. **Official Headline Metric (`82.7%`, not `86.4%`):**
   - Locked `test.jsonl` score is **`91/110 (82.7%)`**, missing the `85.0%` overall target by `2.3%` (3 rows), and `no_tool_ambiguous` hit **`88.0%`** vs the `90.0%` target.
   - *Footnote (post-hoc manual re-check):* Inspecting `test.jsonl` failures showed 4 semantically valid paraphrases (`t023, t024, t028, t039`) penalized by strict `< 0.65` lexical token-F1, which corresponds to `95/110 (86.4%)` functional accuracy. Per eval rules, `82.7%` remains the sole headline metric.
2. **Why Date/Cron Fix Only Resolved `2/5` Dev Failures (`d23`, `d39`):**
   - `d23` (`raat 9 baje` -> `21`) and `d39` (`8:30 AM` -> `30 8`) succeeded because they are direct surface-to-token mappings.
   - `d19` (`today at 4:15 PM`), `d21` (`in 3 hours`), and `d22` (`Tuesday and Thursday` -> `2,4`) still failed because a **270M parameter transformer lacks a deterministic arithmetic/calendar ALU**. Scaling SFT rows alone cannot reliably teach multi-step date addition across arbitrary `now` timestamps.
   - **Production Takeaway (Neuro-Symbolic Split):** In `Mini_ClawdBot`, the 270M model should extract structured relative time expressions (e.g., `time_expr="in 3 hours"`) and a deterministic Python resolver (`dateparser` / `datetime`) should compute `run_at_iso`.
3. **Small Dev Set Variance (`50 rows`):**
   - On a 50-row dev set, `1 row = 2.0%`. Single-run deltas of `±2–4%` can be sampling noise, so Stage 5 ablations must run across **3 seeds** on the fixed 50-row dev set.
