import json
import os
import random
import sys
import time
from pathlib import Path
from groq import Groq, RateLimitError
from validate import ROOT, TOOLS, normalize_text, validate_row, is_near_duplicate

TEST_ROWS = [json.loads(l) for l in (ROOT / "data" / "test.jsonl").open() if l.strip()]
DEV_ROWS = [json.loads(l) for l in (ROOT / "data" / "dev.jsonl").open() if l.strip()]
PROTECTED_NORMS = [normalize_text(r["user"]) for r in TEST_ROWS + DEV_ROWS]

FULL_BUCKETS = {
    "direct_hinglish_en": (
        350,
        "Generate ~50% English and ~50% natural Romanized Hinglish prompts covering ALL 11 tools evenly (~30 per tool). "
        "Give extra care to list_users, list_reminders, cancel_reminder (with IDs like rem_a1b2c3d4 or cron_98ab12cd), "
        "schedule_recurring_message, forget, and remember so no tool is underrepresented. "
        "NEVER write raw function names like 'list_channels kar do'. "
        "For send_message and get_channel_history, ALWAYS provide an explicit Slack ID like C0CPP0Y5EER, C089DEV42AB, C071OPS99XY, or C092MKT11ZZ.",
    ),
    "explicit_id_vs_lookup": (
        150,
        "Generate contrastive pairs (~45% Hinglish, ~55% English): half with explicit channel IDs (e.g. C0CPP0Y5EER) calling send_message or get_channel_history, "
        "and half mentioning #channel names (#general, #deployments, #random, #backend, #alerts, #support) where expected tool MUST be list_channels with args {}.",
    ),
    "memory_vs_reminder": (
        150,
        "Generate contrastive examples (~45% Hinglish, ~55% English) distinguishing remember (saving preferences, decisions, commitments—NEVER append ', preference', ', decision', or ', commitment' to user text), "
        "forget (deleting stored memories/facts/notes—NEVER use the word 'reminder' in forget prompts), set_reminder (one-time future ISO-8601 timestamp computed accurately from 'now'), and schedule_recurring_message (5-field cron_expr).",
    ),
    "confusing_pairs_rag": (
        100,
        "Generate contrastive examples (~45% Hinglish, ~55% English) distinguishing get_channel_history (recent raw messages in an explicit channel ID) from "
        "search_knowledge_base (past decisions, deadlines, owners, or topics), plus list_users vs list_channels.",
    ),
    "no_tool_ambiguous": (
        100,
        "Generate examples (~45% Hinglish, ~55% English) where expected tool MUST be null and args {}: ONLY (1) casual greetings, thanks, or general technical/concepts Q&A (e.g. 'What is a cron job?'), "
        "and (2) incomplete/underspecified fragments missing required parameters (e.g. 'Send a message', 'Kal reminder set karo', 'Cancel my reminder', 'Remember this', 'Check recent messages'). "
        "NEVER generate complete actionable requests like 'list my reminders' or 'yaad rakhna ki...' in this bucket.",
    ),
}

GEN_SYSTEM = f"""You generate high-quality synthetic training examples for a Slack workspace tool-calling assistant.
Tool schemas:
{json.dumps(TOOLS)}

Return ONLY a JSON object {{"examples": [...]}} where every item has:
{{"now": "YYYY-MM-DDTHH:MM:SS", "user": "...", "expected": {{"tool": "<name or null>", "args": {{...}}}}}}

Strict rules:
1. Maintain ~45% natural Romanized Hinglish (mixed Hindi-English as typed on Slack, e.g., 'kal subah 9 baje', 'bhej do', 'dikhao', 'yaad rakhna') and ~55% English across every batch. Never write raw function names like 'list_channels kar do'.
2. If user gives a #channel name instead of a Slack ID (C0...), expected MUST be {{"tool": "list_channels", "args": {{}}}}.
3. Never invent fake channel_id values like "default" or "#general".
4. For 'remember', write natural user phrasing—NEVER append synthetic labels like ', preference', ', decision', or ', commitment' at the end of the user prompt.
5. For 'forget', only delete stored facts/preferences/notes—NEVER write prompts about deleting reminders (those belong to cancel_reminder).
6. If required info (channel, time, job_id, query, fact, text) is missing or prompt is general chat, expected MUST be {{"tool": null, "args": {{}}}}.
7. Convert relative times ('tomorrow', 'in 2 hours', 'kal shaam 6 baje') into exact YYYY-MM-DDTHH:MM:SS timestamps from that item's "now" value.
"""


def main():
    pilot_mode = "--pilot" in sys.argv
    out_file = ROOT / "data" / ("pilot_100.jsonl" if pilot_mode else "synth_clean.jsonl")
    buckets = {
        k: (20 if pilot_mode else cnt, desc)
        for k, (cnt, desc) in FULL_BUCKETS.items()
    }

    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    existing = [json.loads(l) for l in out_file.open() if l.strip()] if out_file.exists() else []
    train_norms = [normalize_text(r["user"]) for r in existing]
    counts = {b: sum(1 for r in existing if r["category"] == b) for b in buckets}
    reject_log: dict[str, int] = {}

    with out_file.open("a") as f:
        for bucket, (target, guidance) in buckets.items():
            while counts[bucket] < target:
                batch_n = min(15, target - counts[bucket] + 3)
                anchor_now = f"2026-12-{random.randint(10, 28):02d}T{random.randint(8, 21):02d}:{random.choice(['00', '15', '30', '45'])}:00"
                prompt = f"Category: {bucket}\nGuidance: {guidance}\nAnchor timestamps around {anchor_now}.\nGenerate {batch_n} diverse examples."
                try:
                    resp = client.chat.completions.create(
                        model="openai/gpt-oss-120b",
                        messages=[
                            {"role": "system", "content": GEN_SYSTEM},
                            {"role": "user", "content": prompt},
                        ],
                        response_format={"type": "json_object"},
                        temperature=0.8,
                    )
                    items = json.loads(resp.choices[0].message.content).get("examples", [])
                except RateLimitError:
                    print("Rate limited, sleeping 15s...")
                    time.sleep(15)
                    continue
                except Exception as e:
                    print("Batch error, retrying:", e)
                    time.sleep(2)
                    continue

                added = 0
                for ex in items:
                    if counts[bucket] >= target:
                        break
                    ok, reason = validate_row(ex)
                    if not ok:
                        reject_log[reason] = reject_log.get(reason, 0) + 1
                        continue
                    if is_near_duplicate(ex["user"], PROTECTED_NORMS, threshold=85):
                        reject_log["leakage_test_or_dev"] = reject_log.get("leakage_test_or_dev", 0) + 1
                        continue
                    if is_near_duplicate(ex["user"], train_norms, threshold=90):
                        reject_log["duplicate_in_train"] = reject_log.get("duplicate_in_train", 0) + 1
                        continue

                    row = {
                        "id": f"tr_{len(train_norms) + 1:04d}",
                        "category": bucket,
                        "now": ex["now"],
                        "user": ex["user"],
                        "expected": ex["expected"],
                    }
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    train_norms.append(normalize_text(ex["user"]))
                    counts[bucket] += 1
                    added += 1

                print(f"[{bucket}] {counts[bucket]}/{target} (+{added})")
                time.sleep(6)

    print("\nRejection summary:", json.dumps(reject_log, indent=2))


if __name__ == "__main__":
    main()