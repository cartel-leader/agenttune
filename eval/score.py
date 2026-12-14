import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

EXACT_KEYS = {
    "channel_id", "user_id", "category", "run_at_iso",
    "cron_expr", "limit", "reminder_id", "job_id", "fact_id"
}
TEXT_KEYS = {"query", "fact", "text", "message", "content"}


def parse_fg_output(raw: str):
    """Parse FunctionGemma output into (tool_name, args_dict) or (None, None)."""
    m = re.search(
        r"<start_function_call>call:([a-zA-Z0-9_]+)\{(.*?)\}(?:<end_function_call>|$)",
        raw,
        re.DOTALL,
    )
    if not m:
        return None, None

    tool_name = m.group(1)
    args_str = m.group(2).strip()
    if not args_str:
        return tool_name, {}

    stashed = []
    def _stash(match):
        stashed.append(json.dumps(match.group(1)))
        return f"__FG_STR_{len(stashed) - 1}__"

    s = re.sub(r"<escape>(.*?)<escape>", _stash, args_str, flags=re.DOTALL)
    s = re.sub(r'(^|[{,]\s*)([a-zA-Z_][a-zA-Z0-9_]*)\s*:', r'\1"\2":', s)
    for idx, val_json in enumerate(stashed):
        s = s.replace(f"__FG_STR_{idx}__", val_json)

    return tool_name, json.loads("{" + s + "}")


def token_f1(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9_]+", str(a).lower()))
    tb = set(re.findall(r"[a-z0-9_]+", str(b).lower()))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return (2.0 * len(ta & tb)) / (len(ta) + len(tb))


def args_match(pred_args: dict, exp_args: dict) -> tuple[bool, str]:
    if set(pred_args.keys()) != set(exp_args.keys()):
        return False, f"Key mismatch: got {sorted(pred_args.keys())}, expected {sorted(exp_args.keys())}"

    for k, exp_v in exp_args.items():
        pred_v = pred_args[k]
        if k in TEXT_KEYS and isinstance(exp_v, str) and isinstance(pred_v, str):
            score = token_f1(pred_v, exp_v)
            if score < 0.65:
                return False, f"Text mismatch on '{k}' (F1={score:.2f}): got {pred_v!r}, expected {exp_v!r}"
        else:
            if pred_v != exp_v:
                return False, f"Exact mismatch on '{k}': got {pred_v!r}, expected {exp_v!r}"
    return True, ""


def evaluate(gold_path: Path, pred_path: Path, tools_path: Path) -> dict:
    valid_tools = {t["function"]["name"] for t in json.loads(tools_path.read_text())}
    gold_rows = [json.loads(l) for l in gold_path.read_text().splitlines() if l.strip()]
    pred_map = {
        json.loads(l)["id"]: json.loads(l)
        for l in pred_path.read_text().splitlines()
        if l.strip()
    }

    passed = 0
    by_cat = defaultdict(lambda: [0, 0])
    failures = []

    for g in gold_rows:
        rid = g["id"]
        cat = g.get("category", "uncategorized")
        by_cat[cat][1] += 1

        if rid not in pred_map:
            failures.append({"id": rid, "category": cat, "reason": "missing_prediction"})
            continue

        raw = pred_map[rid]["raw_output"]
        try:
            pred_tool, pred_args = parse_fg_output(raw)
        except Exception as e:
            failures.append({"id": rid, "category": cat, "reason": f"parse_error: {e}"})
            continue

        if pred_tool is not None and pred_tool not in valid_tools:
            failures.append({"id": rid, "category": cat, "reason": f"unknown_tool: {pred_tool}"})
            continue

        exp_tool = g["expected"]["tool"]
        exp_args = g["expected"]["args"]

        if pred_tool != exp_tool:
            failures.append({
                "id": rid,
                "category": cat,
                "reason": f"tool_mismatch: expected {exp_tool!r}, got {pred_tool!r}"
            })
            continue

        if exp_tool is None:
            passed += 1
            by_cat[cat][0] += 1
            continue

        ok, msg = args_match(pred_args, exp_args)
        if ok:
            passed += 1
            by_cat[cat][0] += 1
        else:
            failures.append({"id": rid, "category": cat, "reason": msg})

    total = len(gold_rows)
    return {
        "overall": f"{passed}/{total} ({(passed / total * 100):.1f}%)",
        "by_category": {
            c: f"{ok}/{tot} ({(ok / tot * 100):.1f}%)" for c, (ok, tot) in by_cat.items()
        },
        "failures": failures,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, default=root / "data" / "test.jsonl")
    parser.add_argument("--pred", type=Path, default=root / "results" / "predictions.jsonl")
    parser.add_argument("--tools", type=Path, default=root / "data" / "tools.json")
    args = parser.parse_args()

    report = evaluate(args.gold, args.pred, args.tools)
    print(json.dumps(report, indent=2))
