#!/usr/bin/env python3
"""Build and validate a fresh 70-example held-out test set (data/test_fresh.jsonl)
with zero overlap against train_v2.jsonl, val.jsonl, dev.jsonl, and test.jsonl."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

RAW_CASES = [
    # --- 1. direct_tool (35 cases: tf001 - tf035) ---
    {
        "id": "tf001",
        "category": "direct_tool",
        "now": "2026-12-16T09:10:00",
        "prompt": "Send 'Build pipeline is green again' to channel C07MNBV4321",
        "expected": {"tool": "send_message", "args": {"channel_id": "C07MNBV4321", "text": "Build pipeline is green again"}},
    },
    {
        "id": "tf002",
        "category": "direct_tool",
        "now": "2026-12-16T10:05:00",
        "prompt": "Channel C08ZXCV8765 mein 'Deployment window starts in 15 mins' message bhej do",
        "expected": {"tool": "send_message", "args": {"channel_id": "C08ZXCV8765", "text": "Deployment window starts in 15 mins"}},
    },
    {
        "id": "tf003",
        "category": "direct_tool",
        "now": "2026-12-16T11:00:00",
        "prompt": "Post 'Hotfix v2.4.1 rolled out to prod' in C09QWER1357",
        "expected": {"tool": "send_message", "args": {"channel_id": "C09QWER1357", "text": "Hotfix v2.4.1 rolled out to prod"}},
    },
    {
        "id": "tf004",
        "category": "direct_tool",
        "now": "2026-12-16T12:30:00",
        "prompt": "C07MNBV4321 pe likh do 'Lunch break ke baad triage karte hain'",
        "expected": {"tool": "send_message", "args": {"channel_id": "C07MNBV4321", "text": "Lunch break ke baad triage karte hain"}},
    },
    {
        "id": "tf005",
        "category": "direct_tool",
        "now": "2026-12-16T14:15:00",
        "prompt": "Fetch the recent chat history from channel C08ZXCV8765",
        "expected": {"tool": "get_channel_history", "args": {"channel_id": "C08ZXCV8765"}},
    },
    {
        "id": "tf006",
        "category": "direct_tool",
        "now": "2026-12-16T15:00:00",
        "prompt": "Show the last 12 messages in C09QWER1357",
        "expected": {"tool": "get_channel_history", "args": {"channel_id": "C09QWER1357", "limit": 12}},
    },
    {
        "id": "tf007",
        "category": "direct_tool",
        "now": "2026-12-16T16:20:00",
        "prompt": "Channel C07MNBV4321 ke pichhle 5 messages dikhao",
        "expected": {"tool": "get_channel_history", "args": {"channel_id": "C07MNBV4321", "limit": 5}},
    },
    {
        "id": "tf008",
        "category": "direct_tool",
        "now": "2026-12-16T09:40:00",
        "prompt": "List all available Slack channels in the workspace",
        "expected": {"tool": "list_channels", "args": {}},
    },
    {
        "id": "tf009",
        "category": "direct_tool",
        "now": "2026-12-16T10:50:00",
        "prompt": "Workspace ke saare channels ki list dikha do",
        "expected": {"tool": "list_channels", "args": {}},
    },
    {
        "id": "tf010",
        "category": "direct_tool",
        "now": "2026-12-16T11:35:00",
        "prompt": "Get the directory of all users in this Slack workspace",
        "expected": {"tool": "list_users", "args": {}},
    },
    {
        "id": "tf011",
        "category": "direct_tool",
        "now": "2026-12-16T13:00:00",
        "prompt": "Search the knowledge base for the incident response runbook",
        "expected": {"tool": "search_knowledge_base", "args": {"query": "incident response runbook"}},
    },
    {
        "id": "tf012",
        "category": "direct_tool",
        "now": "2026-12-16T13:45:00",
        "prompt": "Knowledge base mein check karo ki rate limiter threshold kya set hai",
        "expected": {"tool": "search_knowledge_base", "args": {"query": "rate limiter threshold"}},
    },
    {
        "id": "tf013",
        "category": "direct_tool",
        "now": "2026-12-16T14:30:00",
        "prompt": "Find out from our internal docs how staging database backups are restored",
        "expected": {"tool": "search_knowledge_base", "args": {"query": "staging database backups restored"}},
    },
    {
        "id": "tf014",
        "category": "direct_tool",
        "now": "2026-12-16T15:10:00",
        "prompt": "Remember that our staging Postgres instance runs on port 5433",
        "expected": {"tool": "remember", "args": {"fact": "Our staging Postgres instance runs on port 5433", "category": "fact"}},
    },
    {
        "id": "tf015",
        "category": "direct_tool",
        "now": "2026-12-16T15:40:00",
        "prompt": "Yaad rakhna ki mujhe concise bullet-point summaries pasand hain",
        "expected": {"tool": "remember", "args": {"fact": "User prefers concise bullet-point summaries", "category": "preference"}},
    },
    {
        "id": "tf016",
        "category": "direct_tool",
        "now": "2026-12-16T16:05:00",
        "prompt": "Store this decision: we finalized Qdrant over Milvus for production vector search",
        "expected": {"tool": "remember", "args": {"fact": "Finalized Qdrant over Milvus for production vector search", "category": "decision"}},
    },
    {
        "id": "tf017",
        "category": "direct_tool",
        "now": "2026-12-16T16:50:00",
        "prompt": "Remember my commitment to deliver the latency benchmark report by Friday",
        "expected": {"tool": "remember", "args": {"fact": "Deliver the latency benchmark report by Friday", "category": "commitment"}},
    },
    {
        "id": "tf018",
        "category": "direct_tool",
        "now": "2026-12-16T17:15:00",
        "prompt": "Forget the stored note about the old Redis cluster endpoint",
        "expected": {"tool": "forget", "args": {"query": "old Redis cluster endpoint"}},
    },
    {
        "id": "tf019",
        "category": "direct_tool",
        "now": "2026-12-16T09:15:00",
        "prompt": "Remind me at 4:30 PM today to review the open pull requests",
        "expected": {"tool": "set_reminder", "args": {"message": "Review the open pull requests", "run_at_iso": "2026-12-16T16:30:00"}},
    },
    {
        "id": "tf020",
        "category": "direct_tool",
        "now": "2026-12-16T14:00:00",
        "prompt": "Kal subah 10 baje yaad dilana to submit the GPU quota request",
        "expected": {"tool": "set_reminder", "args": {"message": "Submit the GPU quota request", "run_at_iso": "2026-12-17T10:00:00"}},
    },
    {
        "id": "tf021",
        "category": "direct_tool",
        "now": "2026-12-16T11:20:00",
        "prompt": "Set a reminder in channel C09QWER1357 for tomorrow at 6:45 PM saying 'Demo rehearsal starts now'",
        "expected": {
            "tool": "set_reminder",
            "args": {"channel_id": "C09QWER1357", "message": "Demo rehearsal starts now", "run_at_iso": "2026-12-17T18:45:00"},
        },
    },
    {
        "id": "tf022",
        "category": "direct_tool",
        "now": "2026-12-18T16:00:00",
        "prompt": "Remind me next Monday at 9:00 AM to rotate staging API keys",
        "expected": {"tool": "set_reminder", "args": {"message": "Rotate staging API keys", "run_at_iso": "2026-12-21T09:00:00"}},
    },
    {
        "id": "tf023",
        "category": "direct_tool",
        "now": "2026-12-16T13:10:00",
        "prompt": "2 ghante baad remind karna to inspect batch inference logs",
        "expected": {"tool": "set_reminder", "args": {"message": "Inspect batch inference logs", "run_at_iso": "2026-12-16T15:10:00"}},
    },
    {
        "id": "tf024",
        "category": "direct_tool",
        "now": "2026-12-16T20:00:00",
        "prompt": "Set a reminder for 2026-12-25 at 8:00 AM: 'Holiday on-call handoff'",
        "expected": {"tool": "set_reminder", "args": {"message": "Holiday on-call handoff", "run_at_iso": "2026-12-25T08:00:00"}},
    },
    {
        "id": "tf025",
        "category": "direct_tool",
        "now": "2026-12-16T08:30:00",
        "prompt": "Post 'Daily standup updates?' in channel C08ZXCV8765 every weekday at 9:30 AM",
        "expected": {
            "tool": "schedule_recurring_message",
            "args": {"channel_id": "C08ZXCV8765", "message": "Daily standup updates?", "cron_expr": "30 9 * * 1-5"},
        },
    },
    {
        "id": "tf026",
        "category": "direct_tool",
        "now": "2026-12-16T10:15:00",
        "prompt": "Har Sunday shaam 7 baje channel C08ZXCV8765 mein 'Weekly sprint retrospective' bhej do",
        "expected": {
            "tool": "schedule_recurring_message",
            "args": {"channel_id": "C08ZXCV8765", "message": "Weekly sprint retrospective", "cron_expr": "0 19 * * 0"},
        },
    },
    {
        "id": "tf027",
        "category": "direct_tool",
        "now": "2026-12-16T11:45:00",
        "prompt": "Schedule a recurring message in C07MNBV4321 every Monday and Thursday at 11:15 AM saying 'Sync design docs'",
        "expected": {
            "tool": "schedule_recurring_message",
            "args": {"channel_id": "C07MNBV4321", "message": "Sync design docs", "cron_expr": "15 11 * * 1,4"},
        },
    },
    {
        "id": "tf028",
        "category": "direct_tool",
        "now": "2026-12-16T12:00:00",
        "prompt": "Every day at 6:00 PM post 'End of day status check' to C09QWER1357",
        "expected": {
            "tool": "schedule_recurring_message",
            "args": {"channel_id": "C09QWER1357", "message": "End of day status check", "cron_expr": "0 18 * * *"},
        },
    },
    {
        "id": "tf029",
        "category": "direct_tool",
        "now": "2026-12-16T13:30:00",
        "prompt": "Har mahine ki 1 tareekh ko subah 8:45 baje C09QWER1357 mein 'Monthly infra cost audit' schedule kar do",
        "expected": {
            "tool": "schedule_recurring_message",
            "args": {"channel_id": "C09QWER1357", "message": "Monthly infra cost audit", "cron_expr": "45 8 1 * *"},
        },
    },
    {
        "id": "tf030",
        "category": "direct_tool",
        "now": "2026-12-16T14:40:00",
        "prompt": "List all scheduled reminders and recurring jobs",
        "expected": {"tool": "list_reminders", "args": {}},
    },
    {
        "id": "tf031",
        "category": "direct_tool",
        "now": "2026-12-16T15:25:00",
        "prompt": "Abhi kaunse reminders aur cron jobs active hain dikhao",
        "expected": {"tool": "list_reminders", "args": {}},
    },
    {
        "id": "tf032",
        "category": "direct_tool",
        "now": "2026-12-16T16:10:00",
        "prompt": "Cancel scheduled job rem_884",
        "expected": {"tool": "cancel_reminder", "args": {"job_id": "rem_884"}},
    },
    {
        "id": "tf033",
        "category": "direct_tool",
        "now": "2026-12-16T17:05:00",
        "prompt": "Reminder job_319 ko cancel kar do",
        "expected": {"tool": "cancel_reminder", "args": {"job_id": "job_319"}},
    },
    {
        "id": "tf034",
        "category": "direct_tool",
        "now": "2026-12-16T18:20:00",
        "prompt": "Send 'QA sign-off complete for release 3.1' to C08ZXCV8765",
        "expected": {"tool": "send_message", "args": {"channel_id": "C08ZXCV8765", "text": "QA sign-off complete for release 3.1"}},
    },
    {
        "id": "tf035",
        "category": "direct_tool",
        "now": "2026-12-16T19:00:00",
        "prompt": "C07MNBV4321 ke last 20 messages fetch karo",
        "expected": {"tool": "get_channel_history", "args": {"channel_id": "C07MNBV4321", "limit": 20}},
    },

    # --- 2. lookup_first (10 cases: tf036 - tf045) ---
    {
        "id": "tf036",
        "category": "lookup_first",
        "now": "2026-12-16T09:25:00",
        "prompt": "Post 'Release freeze begins at noon' in #engineering",
        "expected": {"tool": "list_channels", "args": {}},
    },
    {
        "id": "tf037",
        "category": "lookup_first",
        "now": "2026-12-16T10:35:00",
        "prompt": "#alerts channel mein 'Database CPU crossed 85%' bhej do",
        "expected": {"tool": "list_channels", "args": {}},
    },
    {
        "id": "tf038",
        "category": "lookup_first",
        "now": "2026-12-16T11:15:00",
        "prompt": "Show the last 10 messages from #product-updates",
        "expected": {"tool": "list_channels", "args": {}},
    },
    {
        "id": "tf039",
        "category": "lookup_first",
        "now": "2026-12-16T12:10:00",
        "prompt": "#backend-dev ke recent messages padh ke batao",
        "expected": {"tool": "list_channels", "args": {}},
    },
    {
        "id": "tf040",
        "category": "lookup_first",
        "now": "2026-12-16T13:20:00",
        "prompt": "Schedule a daily message at 10:00 AM in #standup saying 'Share your blockers'",
        "expected": {"tool": "list_channels", "args": {}},
    },
    {
        "id": "tf041",
        "category": "lookup_first",
        "now": "2026-12-16T14:05:00",
        "prompt": "Send 'Can someone review my migration script?' to #infra-help",
        "expected": {"tool": "list_channels", "args": {}},
    },
    {
        "id": "tf042",
        "category": "lookup_first",
        "now": "2026-12-16T15:30:00",
        "prompt": "#general mein message daalo 'All-hands moved to 4 PM'",
        "expected": {"tool": "list_channels", "args": {}},
    },
    {
        "id": "tf043",
        "category": "lookup_first",
        "now": "2026-12-16T16:40:00",
        "prompt": "Check the latest 15 messages in #incidents",
        "expected": {"tool": "list_channels", "args": {}},
    },
    {
        "id": "tf044",
        "category": "lookup_first",
        "now": "2026-12-16T17:30:00",
        "prompt": "Set a reminder in #design for tomorrow at 11:00 AM saying 'Figma handoff due'",
        "expected": {"tool": "list_channels", "args": {}},
    },
    {
        "id": "tf045",
        "category": "lookup_first",
        "now": "2026-12-16T18:10:00",
        "prompt": "#ml-ops channel ko 'Nightly eval run triggered' send kar do",
        "expected": {"tool": "list_channels", "args": {}},
    },

    # --- 3. confusing_pairs (10 cases: tf046 - tf055) ---
    {
        "id": "tf046",
        "category": "confusing_pairs",
        "now": "2026-12-16T09:50:00",
        "prompt": "Forget what I saved earlier about using Heroku for hosting",
        "expected": {"tool": "forget", "args": {"query": "using Heroku for hosting"}},
    },
    {
        "id": "tf047",
        "category": "confusing_pairs",
        "now": "2026-12-16T10:00:00",
        "prompt": "Remember to ping Rohit at 4:00 PM today about the schema migration",
        "expected": {"tool": "set_reminder", "args": {"message": "Ping Rohit about the schema migration", "run_at_iso": "2026-12-16T16:00:00"}},
    },
    {
        "id": "tf048",
        "category": "confusing_pairs",
        "now": "2026-12-16T10:40:00",
        "prompt": "Remember that Rohit owns the schema migration service",
        "expected": {"tool": "remember", "args": {"fact": "Rohit owns the schema migration service", "category": "fact"}},
    },
    {
        "id": "tf049",
        "category": "confusing_pairs",
        "now": "2026-12-16T11:25:00",
        "prompt": "Who is in this workspace right now? Show all members",
        "expected": {"tool": "list_users", "args": {}},
    },
    {
        "id": "tf050",
        "category": "confusing_pairs",
        "now": "2026-12-16T12:15:00",
        "prompt": "Check our past architecture docs for why we chose Redis streams",
        "expected": {"tool": "search_knowledge_base", "args": {"query": "why we chose Redis streams"}},
    },
    {
        "id": "tf051",
        "category": "confusing_pairs",
        "now": "2026-12-16T13:05:00",
        "prompt": "Read the last 8 messages posted in channel C08ZXCV8765",
        "expected": {"tool": "get_channel_history", "args": {"channel_id": "C08ZXCV8765", "limit": 8}},
    },
    {
        "id": "tf052",
        "category": "confusing_pairs",
        "now": "2026-12-16T14:20:00",
        "prompt": "Har Friday 5 PM ko C08ZXCV8765 mein 'Submit timesheets' bhejte rehna",
        "expected": {
            "tool": "schedule_recurring_message",
            "args": {"channel_id": "C08ZXCV8765", "message": "Submit timesheets", "cron_expr": "0 17 * * 5"},
        },
    },
    {
        "id": "tf053",
        "category": "confusing_pairs",
        "now": "2026-12-16T11:00:00",
        "prompt": "Kal shaam 5 baje mujhe 'Submit timesheets' yaad dilana",
        "expected": {"tool": "set_reminder", "args": {"message": "Submit timesheets", "run_at_iso": "2026-12-17T17:00:00"}},
    },
    {
        "id": "tf054",
        "category": "confusing_pairs",
        "now": "2026-12-16T15:50:00",
        "prompt": "Delete the stored memory about my old Mumbai phone number",
        "expected": {"tool": "forget", "args": {"query": "old Mumbai phone number"}},
    },
    {
        "id": "tf055",
        "category": "confusing_pairs",
        "now": "2026-12-16T16:30:00",
        "prompt": "Show all active scheduled reminders and recurring jobs",
        "expected": {"tool": "list_reminders", "args": {}},
    },

    # --- 4. no_tool_ambiguous (15 cases: tf056 - tf070) ---
    {
        "id": "tf056",
        "category": "no_tool_ambiguous",
        "now": "2026-12-16T09:05:00",
        "prompt": "Send 'Deployment completed' to the channel",
        "expected": {"tool": None, "args": {}},
    },
    {
        "id": "tf057",
        "category": "no_tool_ambiguous",
        "now": "2026-12-16T10:10:00",
        "prompt": "Channel C07MNBV4321 mein ek message bhej do",
        "expected": {"tool": None, "args": {}},
    },
    {
        "id": "tf058",
        "category": "no_tool_ambiguous",
        "now": "2026-12-16T11:05:00",
        "prompt": "Remind me to call the vendor",
        "expected": {"tool": None, "args": {}},
    },
    {
        "id": "tf059",
        "category": "no_tool_ambiguous",
        "now": "2026-12-16T11:50:00",
        "prompt": "Kal subah 9 baje remind kar dena",
        "expected": {"tool": None, "args": {}},
    },
    {
        "id": "tf060",
        "category": "no_tool_ambiguous",
        "now": "2026-12-16T12:40:00",
        "prompt": "Schedule a recurring update in C08ZXCV8765 every Monday at 10 AM",
        "expected": {"tool": None, "args": {}},
    },
    {
        "id": "tf061",
        "category": "no_tool_ambiguous",
        "now": "2026-12-16T13:15:00",
        "prompt": "Cancel my reminder",
        "expected": {"tool": None, "args": {}},
    },
    {
        "id": "tf062",
        "category": "no_tool_ambiguous",
        "now": "2026-12-16T13:55:00",
        "prompt": "Search the knowledge base",
        "expected": {"tool": None, "args": {}},
    },
    {
        "id": "tf063",
        "category": "no_tool_ambiguous",
        "now": "2026-12-16T14:25:00",
        "prompt": "Remember this for me please",
        "expected": {"tool": None, "args": {}},
    },
    {
        "id": "tf064",
        "category": "no_tool_ambiguous",
        "now": "2026-12-16T15:05:00",
        "prompt": "Forget that thing I told you",
        "expected": {"tool": None, "args": {}},
    },
    {
        "id": "tf065",
        "category": "no_tool_ambiguous",
        "now": "2026-12-16T15:35:00",
        "prompt": "Hey, how are you doing today?",
        "expected": {"tool": None, "args": {}},
    },
    {
        "id": "tf066",
        "category": "no_tool_ambiguous",
        "now": "2026-12-16T16:15:00",
        "prompt": "Kya tum mujhe bata sakte ho cron expression kaise likhte hain?",
        "expected": {"tool": None, "args": {}},
    },
    {
        "id": "tf067",
        "category": "no_tool_ambiguous",
        "now": "2026-12-16T16:55:00",
        "prompt": "What is the difference between L1 and L2 regularization?",
        "expected": {"tool": None, "args": {}},
    },
    {
        "id": "tf068",
        "category": "no_tool_ambiguous",
        "now": "2026-12-16T17:40:00",
        "prompt": "Thanks a lot, that worked cleanly!",
        "expected": {"tool": None, "args": {}},
    },
    {
        "id": "tf069",
        "category": "no_tool_ambiguous",
        "now": "2026-12-16T18:25:00",
        "prompt": "Get the recent messages",
        "expected": {"tool": None, "args": {}},
    },
    {
        "id": "tf070",
        "category": "no_tool_ambiguous",
        "now": "2026-12-16T19:15:00",
        "prompt": "Post something nice for the team",
        "expected": {"tool": None, "args": {}},
    },
]


def load_prompts(path: Path) -> list[str]:
    if not path.exists():
        return []
    prompts = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompts.append(row.get("prompt") or row.get("user_message") or "")
    return [p for p in prompts if p]


def main() -> None:
    tools_list = json.loads((DATA_DIR / "tools.json").read_text())
    tool_map = {}
    for t in tools_list:
        fn = t["function"] if "function" in t else t
        tool_map[fn["name"]] = fn["parameters"]

    # Match exact schema keys of data/test.jsonl
    ref_sample = json.loads((DATA_DIR / "test.jsonl").read_text().splitlines()[0])
    prompt_key = "prompt" if "prompt" in ref_sample else "user_message"

    # Load all existing splits for zero-leakage check
    existing_prompts: list[tuple[str, str]] = []
    for split_name in ["train_v2.jsonl", "val.jsonl", "dev.jsonl", "test.jsonl"]:
        for p in load_prompts(DATA_DIR / split_name):
            existing_prompts.append((split_name, p))

    accepted_prompts: list[str] = []
    max_ext_sim = 0.0
    out_rows = []

    for case in RAW_CASES:
        prompt = case["prompt"]
        # 1. External leakage check (< 85)
        for split_name, ext_p in existing_prompts:
            sim = fuzz.token_sort_ratio(prompt.lower(), ext_p.lower())
            max_ext_sim = max(max_ext_sim, sim)
            assert sim < 85.0, f"Leakage ({sim:.1f}) on {case['id']} vs {split_name}: {prompt!r} ~ {ext_p!r}"

        # 2. Internal dedup check (< 90)
        for prev_p in accepted_prompts:
            sim = fuzz.token_sort_ratio(prompt.lower(), prev_p.lower())
            assert sim < 90.0, f"Internal near-dup ({sim:.1f}) on {case['id']}: {prompt!r}"
        accepted_prompts.append(prompt)

        # 3. Validate ISO timestamp on `now`
        datetime.fromisoformat(case["now"])

        # 4. Validate expected tool & args against tools.json
        exp_tool = case["expected"]["tool"]
        exp_args = case["expected"]["args"]
        if exp_tool is None:
            assert exp_args == {}, f"{case['id']}: tool=None must have empty args"
        else:
            assert exp_tool in tool_map, f"{case['id']}: unknown tool {exp_tool}"
            schema = tool_map[exp_tool]
            props = schema.get("properties", {})
            req = set(schema.get("required", []))
            assert req.issubset(exp_args.keys()), f"{case['id']}: missing required keys {req - set(exp_args.keys())}"
            assert set(exp_args.keys()).issubset(props.keys()), f"{case['id']}: extra keys {set(exp_args.keys()) - set(props.keys())}"
            if "run_at_iso" in exp_args:
                datetime.fromisoformat(exp_args["run_at_iso"])
            if "cron_expr" in exp_args:
                assert len(exp_args["cron_expr"].split()) == 5, f"{case['id']}: invalid cron_expr"

        row = {
            "id": case["id"],
            "category": case["category"],
            "now": case["now"],
            prompt_key: prompt,
            "expected": case["expected"],
        }
        out_rows.append(row)

    out_path = DATA_DIR / "test_fresh.jsonl"
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n")
    print(f"[OK] Wrote {len(out_rows)} validated prompts to {out_path}")
    print(f"[OK] Max token_sort_ratio vs train_v2/val/dev/test: {max_ext_sim:.1f} (< 85.0 threshold)")


if __name__ == "__main__":
    main()