import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from rapidfuzz import fuzz

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate import ROOT, normalize_text


def main():
    random.seed(42)
    synth_rows = [json.loads(l) for l in (ROOT / "data" / "synth_clean.jsonl").open() if l.strip()]
    dev_rows = [json.loads(l) for l in (ROOT / "data" / "dev.jsonl").open() if l.strip()]
    test_rows = [json.loads(l) for l in (ROOT / "data" / "test.jsonl").open() if l.strip()]

    # Re-index IDs cleanly (tr_0001 .. tr_0850)
    for idx, r in enumerate(synth_rows, start=1):
        r["id"] = f"tr_{idx:04d}"

    # Group by expected tool so every tool gets an exact 85/15 split
    by_tool: dict[str, list[dict]] = defaultdict(list)
    for r in synth_rows:
        by_tool[str(r["expected"]["tool"])].append(r)

    train_rows, val_rows = [], []
    for tool_name, group in sorted(by_tool.items()):
        random.shuffle(group) #shuffling examples within tool group
        n_val = max(1, round(len(group) * 0.15))
        val_rows.extend(group[:n_val])
        train_rows.extend(group[n_val:])

    random.shuffle(train_rows)
    random.shuffle(val_rows)

    # Anti-leakage verification across train, val, dev, and test
    train_norms = {normalize_text(r["user"]) for r in train_rows}
    val_norms = {normalize_text(r["user"]) for r in val_rows}
    protected_norms = [normalize_text(r["user"]) for r in dev_rows + test_rows]

    assert len(train_rows) + len(val_rows) == len(synth_rows), "Row count mismatch!"
    assert train_norms.isdisjoint(val_norms), "Exact overlap between train and val!"

    for r in train_rows + val_rows:
        norm = normalize_text(r["user"])
        for ref in protected_norms:
            score = fuzz.token_sort_ratio(norm, ref)
            assert score < 85, f"Leakage detected ({score}): {r['user']}"

    train_path = ROOT / "data" / "train.jsonl"
    val_path = ROOT / "data" / "val.jsonl"
    train_path.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n")
    val_path.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n")

    print(f"Split complete: train={len(train_rows)} ({len(train_rows)/len(synth_rows)*100:.1f}%) | val={len(val_rows)} ({len(val_rows)/len(synth_rows)*100:.1f}%)")
    print("Zero exact overlap and max similarity vs dev/test strictly less than 85 confirmed.")
    print("\nTrain tool counts:", dict(Counter(str(r["expected"]["tool"]) for r in train_rows)))
    print("Val tool counts:  ", dict(Counter(str(r["expected"]["tool"]) for r in val_rows)))


if __name__ == "__main__":
    main()