import json, random, re
from datetime import datetime, timedelta
from pathlib import Path
from rapidfuzz import fuzz

random.seed(2026)

CHANNELS = [
    "C01ALPHA11", "C02BETA22X", "C03CORE33Y", "C04DEPLOY4",
    "C05ALERTS5", "C06BACKND6", "C07FRONT77", "C08INFRA88"
]
BASE_DATES = [
    datetime(2026, 1, 14, 9, 10, 0), datetime(2026, 2, 19, 11, 25, 0),
    datetime(2026, 3, 8, 14, 0, 0),  datetime(2026, 4, 21, 10, 45, 0),
    datetime(2026, 5, 12, 16, 20, 0), datetime(2026, 6, 3, 8, 30, 0),
    datetime(2026, 7, 27, 13, 15, 0), datetime(2026, 8, 18, 15, 40, 0),
    datetime(2026, 9, 9, 10, 0, 0),  datetime(2026, 10, 29, 12, 5, 0),
    datetime(2026, 11, 16, 17, 10, 0),
]
TASKS = [
    "rotate API keys", "check staging logs", "submit sprint notes",
    "restart worker queue", "verify prod metrics", "review PR backlog",
    "update release doc", "sync with infra team", "run DB vacuum",
    "audit webhook secrets", "clear Redis cache", "check SSL expiry"
]

def norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9# ]", "", t.lower())).strip()

def gen_reminders(n=90):
    rows = []
    for i in range(n):
        now = random.choice(BASE_DATES) + timedelta(days=random.randint(0, 5))
        task, ch, use_ch, mode = random.choice(TASKS), random.choice(CHANNELS), (i % 3 == 0), i % 4
        if mode == 0:
            hr, mn = random.choice([15, 16, 17, 18, 19, 20]), random.choice([0, 15, 30, 45])
            target = now.replace(hour=hr, minute=mn, second=0)
            t_str = f"{hr - 12}:{mn:02d} PM"
            templates = [f"Remind channel {ch} today at {t_str} to {task}", f"Aaj {t_str} par {ch} me reminder laga do: {task}"] if use_ch else [f"Remind me today at {t_str} to {task}", f"Aaj shaam {t_str} par mujhe {task} yaad dilana", f"Set a reminder for today at {t_str}: {task}"]
        elif mode == 1:
            hrs = random.choice([1, 2, 3, 4, 5])
            target = now + timedelta(hours=hrs)
            templates = [f"Remind channel {ch} in {hrs} hours about {task}", f"{hrs} ghante baad {ch} ko {task} ke liye remind karna"] if use_ch else [f"Remind me in {hrs} hours to {task}", f"Abhi se {hrs} ghante baad {task} ka reminder set karo"]
        elif mode == 2:
            hr, mn = random.choice([9, 10, 11, 14, 17, 21]), random.choice([0, 30])
            target = (now + timedelta(days=1)).replace(hour=hr, minute=mn, second=0)
            period = "subah" if hr < 12 else ("dopahar" if hr < 16 else ("shaam" if hr < 20 else "raat"))
            h12, ampm = (hr if hr <= 12 else hr - 12), ("AM" if hr < 12 else "PM")
            t_hi = f"{h12}:{mn:02d}" if mn else f"{h12}"
            templates = [f"Remind {ch} tomorrow at {h12}:{mn:02d} {ampm} to {task}", f"Kal {period} {t_hi} baje {ch} me {task} ka reminder set karo"] if use_ch else [f"Remind me tomorrow at {h12}:{mn:02d} {ampm} to {task}", f"Kal {period} {t_hi} baje {task} yaad dila dena"]
        else:
            target_wd = random.choice([0, 1, 2, 3, 4])
            wd_name = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"][target_wd]
            days_ahead = (target_wd - now.weekday() + 7) % 7 or 7
            hr, mn = random.choice([10, 11, 15, 16]), random.choice([0, 15, 30])
            target = (now + timedelta(days=days_ahead)).replace(hour=hr, minute=mn, second=0)
            h12, ampm = (hr if hr <= 12 else hr - 12), ("AM" if hr < 12 else "PM")
            templates = [f"Remind channel {ch} next {wd_name} at {h12}:{mn:02d} {ampm} to {task}"] if use_ch else [f"Set a reminder for next {wd_name} at {h12}:{mn:02d} {ampm} to {task}", f"Agle {wd_name} {h12}:{mn:02d} {ampm} ko {task} ka reminder lagao"]
        args = {"run_at_iso": target.strftime("%Y-%m-%dT%H:%M:%S"), "message": task}
        if use_ch:
            args["channel_id"] = ch
        rows.append({"id": f"v2_rem_{i:03d}", "category": "direct_tool", "now": now.strftime("%Y-%m-%dT%H:%M:%S"), "user": random.choice(templates), "expected": {"tool": "set_reminder", "args": args}})
    return rows

def gen_recurring(n=90):
    msgs = ["Post daily standup notes", "Share build status", "Run smoke checks", "Update on-call handoff", "Check queue lag", "Review error budget", "Send sprint tracker", "Clean temp artifacts", "Verify backup job"]
    day_patterns = [("every day", "*", "roz"), ("every Monday", "1", "har Monday"), ("every Sunday", "0", "har Sunday"), ("every Saturday", "6", "har Saturday"), ("every Tuesday and Thursday", "2,4", "har Tuesday aur Thursday"), ("every Monday, Wednesday, and Friday", "1,3,5", "har Mon, Wed aur Fri"), ("on weekdays", "1-5", "weekdays par")]
    time_patterns = [(8, 15, "8:15 AM", "subah 8:15 baje"), (8, 30, "8:30 AM", "subah 8:30 baje"), (9, 45, "9:45 AM", "subah 9:45 baje"), (11, 0, "11:00 AM", "subah 11 baje"), (14, 30, "2:30 PM", "dopahar 2:30 baje"), (17, 15, "5:15 PM", "shaam 5:15 baje"), (19, 30, "7:30 PM", "shaam 7:30 baje"), (21, 0, "9:00 PM", "raat 9 baje"), (22, 30, "10:30 PM", "raat 10:30 baje")]
    rows = []
    for i in range(n):
        now, msg, ch, use_ch = random.choice(BASE_DATES), random.choice(msgs), random.choice(CHANNELS), (i % 2 == 0)
        en_day, cron_dow, hi_day = random.choice(day_patterns)
        hr, mn, en_time, hi_time = random.choice(time_patterns)
        templates = [f"Schedule a recurring message '{msg}' in {ch} {en_day} at {en_time}", f"{hi_day} {hi_time} {ch} me '{msg}' bhejna schedule karo"] if use_ch else [f"Schedule a recurring message '{msg}' {en_day} at {en_time}", f"{hi_day} {hi_time} '{msg}' ka recurring message set karo"]
        args = {"cron_expr": f"{mn} {hr} * * {cron_dow}", "message": msg}
        if use_ch:
            args["channel_id"] = ch
        rows.append({"id": f"v2_cron_{i:03d}", "category": "direct_tool", "now": now.strftime("%Y-%m-%dT%H:%M:%S"), "user": random.choice(templates), "expected": {"tool": "schedule_recurring_message", "args": args}})
    return rows

def gen_memory_contrast(n=70):
    items = [("Always use UTC timestamps in logs", "preference"), ("Prefer dark mode in all dashboards", "preference"), ("Keep alert summaries under 3 bullets", "preference"), ("My default region is ap-south-1", "preference"), ("We chose ClickHouse for analytics storage", "decision"), ("Migrated auth service from JWT to opaque tokens", "decision"), ("Selected Terraform over Pulumi for infra", "decision"), ("Froze schema changes until v2 release", "decision"), ("I will review incident postmortems every Friday", "commitment"), ("Will rotate database credentials every 30 days", "commitment"), ("I promised to update the runbook before launch", "commitment"), ("Primary staging cluster runs on Kubernetes 1.30", "fact"), ("Billing service SLA target is 99.95 percent", "fact"), ("On-call rotation switches every Wednesday", "fact")]
    forget_topics = ["old staging cluster IP", "deprecated Redis password note", "previous sprint deadline", "temporary feature flag rule", "outdated webhook URL", "old deployment freeze note", "legacy MongoDB connection note", "cancelled migration date"]
    rows = []
    for i in range(n):
        now = random.choice(BASE_DATES)
        if i % 2 == 0:
            fact, cat = random.choice(items)
            u = random.choice([f"Remember my {cat}: {fact}", f"Store this {cat} in memory: {fact}", f"Save this {cat}: {fact}", f"Yaad rakhna yeh {cat} hai: {fact}", f"Memory me save kar lo ({cat}): {fact}"])
            rows.append({"id": f"v2_mem_{i:03d}", "category": "confusing_pairs", "now": now.strftime("%Y-%m-%dT%H:%M:%S"), "user": u, "expected": {"tool": "remember", "args": {"fact": fact, "category": cat}}})
        else:
            topic = random.choice(forget_topics)
            u = random.choice([f"Forget what I saved about {topic}", f"Delete the memory regarding {topic}", f"Remove {topic} from long-term memory", f"Memory se {topic} hata do", f"{topic} wali baat bhool jao"])
            rows.append({"id": f"v2_mem_{i:03d}", "category": "confusing_pairs", "now": now.strftime("%Y-%m-%dT%H:%M:%S"), "user": u, "expected": {"tool": "forget", "args": {"query": topic}}})
    return rows

def gen_ambiguous_null(n=80):
    snippets = ["Deployment completed", "Hotfix is live", "Maintenance starting", "Build failed on main", "Server restart ho raha hai", "Release notes ready", "QA signoff pending", "DB backup done"]
    counts = [5, 8, 10, 12, 15, 20]
    times = ["Monday at 10 AM", "Friday at 5 PM", "Wednesday at 9:30 AM", "subah 10 baje", "shaam 6 baje"]
    rows = []
    for i in range(n):
        now, c, msg = random.choice(BASE_DATES), random.choice(CHANNELS), random.choice(snippets)
        cnt, tm = random.choice(counts), random.choice(times)
        pool = [
            f"Send '{msg}' right now",
            f"Post '{msg}' immediately",
            f"Abhi '{msg}' bhej do",
            f"Channel me '{msg}' post kar do",
            f"Fetch the last {cnt} messages please",
            f"Show recent {cnt} messages from the channel",
            f"Pichhle {cnt} messages dikhao",
            f"Remind the channel in 2 hours about {msg}",
            f"Schedule a recurring message '{msg}' every {tm}",
            f"Post something to {c}",
            f"Send a message to channel {c}",
            f"{c} me kuch bhej do",
            f"Schedule a recurring message in {c} every {tm}",
            f"Har {tm} {c} me ek message schedule karo",
            f"Set a reminder in {c} for tomorrow at 11 AM",
            f"Remind me to check {msg}",
            f"Mujhe kal {msg} check karne ka reminder laga do",
            f"Search workspace history for",
            f"Purani chats me search karo",
            f"Remember this note for later",
        ]
        rows.append({"id": f"v2_null_{i:03d}", "category": "no_tool_ambiguous", "now": now.strftime("%Y-%m-%dT%H:%M:%S"), "user": pool[i % len(pool)], "expected": {"tool": None, "args": {}}})
    return rows

def main():
    train_v1 = [json.loads(l) for l in open("data/train.jsonl") if l.strip()]
    dev_rows = [json.loads(l) for l in open("data/dev.jsonl") if l.strip()]
    test_rows = [json.loads(l) for l in open("data/test.jsonl") if l.strip()]
    valid_tools = {t["function"]["name"] for t in json.loads(open("data/tools.json").read())}

    heldout_norms = [norm_text(r["user"]) for r in dev_rows + test_rows]
    seen_norms = {norm_text(r["user"]) for r in train_v1}
    candidates = gen_reminders() + gen_recurring() + gen_memory_contrast() + gen_ambiguous_null()

    accepted = []
    for r in candidates:
        t = r["expected"]["tool"]
        assert t is None or t in valid_tools
        un = norm_text(r["user"])
        if un in seen_norms or any(fuzz.token_sort_ratio(un, h) >= 85 for h in heldout_norms):
            continue
        seen_norms.add(un)
        accepted.append(r)

    by_prefix = {"v2_rem_": [], "v2_cron_": [], "v2_mem_": [], "v2_null_": []}
    for r in accepted:
        for p in by_prefix:
            if r["id"].startswith(p):
                by_prefix[p].append(r)

    hard_200 = by_prefix["v2_rem_"][:60] + by_prefix["v2_cron_"][:60] + by_prefix["v2_mem_"][:40] + by_prefix["v2_null_"][:40]
    assert len(hard_200) == 200, f"Got {len(hard_200)}"

    train_v2 = train_v1 + hard_200
    random.shuffle(train_v2)
    Path("data/train_v2.jsonl").write_text("\n".join(json.dumps(r) for r in train_v2) + "\n")
    print(f"Saved {len(train_v2)} rows to data/train_v2.jsonl")

if __name__ == "__main__":
    main()
