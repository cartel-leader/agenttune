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
