import json
import re
import sys
from pathlib import Path

STRICT_ARGS = {"channel_id", "run_at_iso", "cron_expr", "job_id", "category"}
FLEXIBLE_ARGS = {"text", "message", "query", "fact"}
STOPWORDS = {"the", "a", "an", "to", "in", "on", "for", "of", "is", "are", "me", "my", "please", "karo", "hai", "ka", "ki", "ko"}


class OutputParseError(Exception):
    pass


def load_valid_tool_props(tools_path: Path) -> dict[str, set[str]]:
    """Map each tool name to its valid parameter keys from data/tools.json."""
    tools = json.loads(tools_path.read_text())
    return {
        t["function"]["name"]: set(t["function"]["parameters"].get("properties", {}).keys())
        for t in tools
    }


def parse_model_output(raw_output: str) -> dict:
    """
    Isolated parser so Groq / FunctionGemma formats can be swapped cleanly.
    Returns {"tool": str | None, "args": dict}. Raises OutputParseError on broken JSON.
    """
    text = raw_output.strip() 
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()

    # Plain conversational reply (no JSON object) -> treated as no-tool call
    if not text.startswith("{"):
        if "{" in text and "}" in text:
            # Looks like JSON mixed with text; extract outer braces
            text = text[text.find("{") : text.rfind("}") + 1]
        else:
            return {"tool": None, "args": {}}

    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise OutputParseError(f"Malformed JSON: {e}")

    if not isinstance(data, dict):
        raise OutputParseError("Output JSON is not an object")

    # Support both {"tool": ..., "args": ...} and OpenAI {"name": ..., "arguments": ...}
    tool_name = data.get("tool") if "tool" in data else data.get("name")
    args = data.get("args") if "args" in data else data.get("arguments", {})

    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError as e:
            raise OutputParseError(f"Malformed arguments JSON string: {e}")

    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise OutputParseError("Arguments must be a JSON object")

    return {"tool": tool_name, "args": args}


def _tokens(s: str) -> set[str]:
    words = set(re.findall(r"[a-z0-9_/-]+", s.lower()))
    return words - STOPWORDS or words


def compare_prediction(expected: dict, pred: dict, valid_props: dict[str, set[str]]) -> tuple[bool, str]:
    exp_tool = expected["tool"]
    exp_args = expected.get("args", {})
    pred_tool = pred["tool"]
    pred_args = pred["args"]

    # 1. No-tool cases
    if exp_tool is None:
        if pred_tool is not None:
            return False, f"false_positive_tool: called '{pred_tool}' when no tool expected"
        return True, "ok"
    

    # 2. Tool selection check
    if pred_tool is None:
        return False, f"missed_tool: expected '{exp_tool}', got plain text"
    if pred_tool != exp_tool:
        return False, f"wrong_tool: expected '{exp_tool}', got '{pred_tool}'"

    allowed_keys = valid_props.get(exp_tool, set())

    # 3. Reject hallucinated arguments not in tools.json
    for k in pred_args:
        if k not in allowed_keys:
            return False, f"hallucinated_arg: '{k}' is not valid for '{exp_tool}'"

    # 4. Check all expected arguments
    for k, exp_val in exp_args.items():
        if k not in pred_args:
            return False, f"missing_arg: '{k}'"
        pred_val = pred_args[k]

        if k in STRICT_ARGS:
            if str(pred_val).strip() != str(exp_val).strip():
                return False, f"wrong_strict_arg '{k}': expected '{exp_val}', got '{pred_val}'"
        elif k in FLEXIBLE_ARGS:
            if not isinstance(pred_val, str) or not pred_val.strip():
                return False, f"empty_flexible_arg: '{k}'"
            exp_toks = _tokens(str(exp_val))
            pred_toks = _tokens(pred_val)
            overlap = len(exp_toks & pred_toks) / max(len(exp_toks), 1)
            if overlap < 0.5:
                return False, f"weak_text_match '{k}': expected ~'{exp_val}', got '{pred_val}'"
        else:
            if pred_val != exp_val:
                return False, f"wrong_arg '{k}': expected '{exp_val}', got '{pred_val}'"

    return True, "ok"


def evaluate(test_path: Path, pred_path: Path, tools_path: Path) -> dict:
    valid_props = load_valid_tool_props(tools_path)
    tests = [json.loads(line) for line in test_path.read_text().splitlines() if line.strip()]
    preds_raw = [json.loads(line) for line in pred_path.read_text().splitlines() if line.strip()]
    pred_map = {p["id"]: p["raw_output"] for p in preds_raw}

    total = len(tests)
    passed = 0
    cat_stats: dict[str, list[int]] = {}
    failures = []

    for row in tests:
        rid = row["id"]
        cat = row["category"]
        cat_stats.setdefault(cat, [0, 0])[1] += 1

        if rid not in pred_map:
            failures.append({"id": rid, "category": cat, "reason": "missing_prediction"})
            continue

        try:
            parsed = parse_model_output(pred_map[rid])
        except OutputParseError as e:
            failures.append({"id": rid, "category": cat, "reason": str(e)})
            continue

        ok, reason = compare_prediction(row["expected"], parsed, valid_props)
        if ok:
            passed += 1
            cat_stats[cat][0] += 1
        else:
            failures.append({"id": rid, "category": cat, "reason": reason})

    return {
        "overall": f"{passed}/{total} ({(passed / total * 100):.1f}%)" if total else "0/0",
        "by_category": {c: f"{p}/{t}" for c, (p, t) in cat_stats.items()},
        "failures": failures,
    }


def run_self_test(tools_path: Path) -> None:
    """Step 8 gate: verify 100% pass on gold outputs and 100% catch on 10 broken outputs."""
    valid_props = load_valid_tool_props(tools_path)

    gold_cases = [
        ({"tool": "send_message", "args": {"channel_id": "C0CPP0Y5EER", "text": "Build passed!"}}, '{"tool": "send_message", "args": {"channel_id": "C0CPP0Y5EER", "text": "Build passed"}}'),
        ({"tool": "get_channel_history", "args": {"channel_id": "C0CPP0Y5EER"}}, '{"tool": "get_channel_history", "args": {"channel_id": "C0CPP0Y5EER", "limit": 5}}'),
        ({"tool": None, "args": {}}, "Which channel would you like me to send that to?"),
    ]
    for exp, raw in gold_cases:
        ok, reason = compare_prediction(exp, parse_model_output(raw), valid_props)
        assert ok, f"Gold case failed unexpectedly: {reason}"

    broken_cases = [
        ("wrong_tool", {"tool": "send_message", "args": {"channel_id": "C0CPP0Y5EER", "text": "hi"}}, '{"tool": "list_channels", "args": {}}'),
        ("false_positive", {"tool": None, "args": {}}, '{"tool": "list_channels", "args": {}}'),
        ("missed_tool", {"tool": "list_channels", "args": {}}, "Sure, let me check the channels for you."),
        ("missing_required_arg", {"tool": "send_message", "args": {"channel_id": "C0CPP0Y5EER", "text": "hi"}}, '{"tool": "send_message", "args": {"text": "hi"}}'),
        ("wrong_channel_id", {"tool": "send_message", "args": {"channel_id": "C0CPP0Y5EER", "text": "hi"}}, '{"tool": "send_message", "args": {"channel_id": "#test", "text": "hi"}}'),
        ("wrong_iso_time", {"tool": "set_reminder", "args": {"run_at_iso": "2026-12-13T09:00:00", "message": "push"}}, '{"tool": "set_reminder", "args": {"run_at_iso": "2026-12-14T09:00:00", "message": "push"}}'),
        ("wrong_cron", {"tool": "schedule_recurring_message", "args": {"cron_expr": "20 10 * * 1-5", "message": "standup"}}, '{"tool": "schedule_recurring_message", "args": {"cron_expr": "0 10 * * *", "message": "standup"}}'),
        ("hallucinated_arg", {"tool": "list_channels", "args": {}}, '{"tool": "list_channels", "args": {"include_archived": true}}'),
        ("missing_requested_limit", {"tool": "get_channel_history", "args": {"channel_id": "C0CPP0Y5EER", "limit": 10}}, '{"tool": "get_channel_history", "args": {"channel_id": "C0CPP0Y5EER"}}'),
    ]
    for label, exp, raw in broken_cases:
        ok, _ = compare_prediction(exp, parse_model_output(raw), valid_props)
        assert not ok, f"Scorer failed to catch broken case: {label}"

    # 10th broken case: malformed JSON
    try:
        parse_model_output('{"tool": "send_message", "args": {')
        raise AssertionError("Scorer failed to catch malformed JSON")
    except OutputParseError:
        pass

    print("SELF-TEST PASSED: 3/3 gold passed, 10/10 broken outputs caught.")

def parse_functiongemma_output(raw_output: str) -> dict:
    """Parse FunctionGemma's <start_function_call>call:name{k:<escape>v<escape>}<end_function_call>."""
    if "<start_function_call>" not in raw_output:
        return {"tool": None, "args": {}}

    blocks = re.findall(r"<start_function_call>(.*?)<end_function_call>", raw_output, flags=re.DOTALL)
    if not blocks:
        raise OutputParseError("Unclosed <start_function_call> block")
    if len(blocks) > 1:
        raise OutputParseError(f"multiple_tool_calls: emitted {len(blocks)} calls")

    call_body = blocks[0].strip()
    m = re.match(r"^call:([a-zA-Z0-9_]+)\{(.*)\}$", call_body, flags=re.DOTALL)
    if not m:
        raise OutputParseError(f"Malformed call syntax: {call_body}")

    tool_name, raw_args = m.group(1), m.group(2).strip()
    if not raw_args:
        return {"tool": tool_name, "args": {}}

    # Convert FunctionGemma key:<escape>val<escape> pairs into valid JSON
    escaped_str_pattern = r"([a-zA-Z0-9_]+):<escape>(.*?)<escape>"
    args: dict = {}
    pos = 0
    for item in re.finditer(r"([a-zA-Z0-9_]+):(?:<escape>(.*?)<escape>|([^,}]+))", raw_args, flags=re.DOTALL):
        key = item.group(1)
        if item.group(2) is not None:
            args[key] = item.group(2)
        else:
            val_raw = item.group(3).strip()
            try:
                args[key] = json.loads(val_raw)
            except json.JSONDecodeError:
                args[key] = val_raw
        pos = item.end()

    if not args and raw_args:
        raise OutputParseError(f"Could not parse arguments: {raw_args}")

    return {"tool": tool_name, "args": args}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, default=root / "data" / "test.jsonl")
    parser.add_argument("--pred", type=Path, default=root / "results" / "predictions.jsonl")
    parser.add_argument("--tools", type=Path, default=tools_file)
    args = parser.parse_args()
    report = evaluate(args.gold, args.pred, args.tools)