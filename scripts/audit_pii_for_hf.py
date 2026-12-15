import json
import re
import sys
from pathlib import Path

DATA_DIR = Path("data")
FILES = ["train.jsonl", "train_v2.jsonl", "val.jsonl", "dev.jsonl", "test.jsonl", "tools.json"]

BLOCKLIST_PATTERNS = {
    "real_workspace_id": re.compile(r"\b(C0CPP0Y5EER|U0CPCTABJNB)\b"),
    "personal_identifier": re.compile(r"\b(garv|mehta|roorkee|ellenabad|rajiv|iitr|cartel-leader)\b", re.I),
    "secret_token": re.compile(r"(xox[baprs]-[A-Za-z0-9-]+|gsk_[A-Za-z0-9]+|hf_[A-Za-z0-9]+|ghp_[A-Za-z0-9]+)"),
    "email_address": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "phone_number": re.compile(r"(?:\+91[\s-]?)?[6-9]\d{9}\b"),
}

ID_SCAN_RE = re.compile(r"\b([CU][A-Z0-9]{8,})\b")

hits = []
all_ids = set()

for fname in FILES:
    fpath = DATA_DIR / fname
    if not fpath.exists():
        continue
    for line_no, line in enumerate(fpath.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        all_ids.update(ID_SCAN_RE.findall(line))
        for label, pat in BLOCKLIST_PATTERNS.items():
            for m in pat.finditer(line):
                hits.append((fname, line_no, label, m.group(0)))

print(f"Unique synthetic Slack IDs found across dataset ({len(all_ids)} total):")
print(" ", sorted(all_ids)[:20], ("..." if len(all_ids) > 20 else ""))

if hits:
    print(f"\n[FAIL] Found {len(hits)} sensitive/private matches! Scrub before uploading:")
    for h in hits[:25]:
        print(f"  - {h[0]}:{h[1]} [{h[2]}] -> {h[3]!r}")
    sys.exit(1)

print("\n[PASS] Zero real Slack IDs, personal names, emails, or secret tokens found.")
