import json
import re
from datetime import datetime
from pathlib import Path
from jsonschema import validate as js_validate, ValidationError
from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parents[1]
TOOLS = json.loads((ROOT / "data" / "tools.json").read_text())
TOOL_SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9# ]", "", text.lower())).strip()


def validate_row(row: dict) -> tuple[bool, str]:
    if not isinstance(row, dict) or not {"now", "user", "expected"}.issubset(row.keys()):
        return False, "missing_top_keys"
    if not isinstance(row["user"], str) or len(row["user"].strip()) < 2:
        return False, "empty_user_prompt"

    try:
        datetime.fromisoformat(row["now"])
    except Exception:
        return False, "invalid_now_iso"

    exp = row["expected"]
    if not isinstance(exp, dict) or "tool" not in exp or "args" not in exp:
        return False, "malformed_expected"

    tool, args = exp["tool"], exp["args"]
    if not isinstance(args, dict):
        return False, "args_not_dict"

    if tool is None:
        if args != {}:
            return False, "non_empty_args_on_null"
        u_low = row["user"].lower().strip()
        # Block obvious valid tool commands mislabeled as null
        if re.search(r"\b(list (all |my )?(reminders|channels|users)|active reminders)\b", u_low):
            return False, "spec_violation:valid_list_command_marked_null"
        if re.search(r"\b(yaad rakhna ki|remember that)\b", u_low) and len(u_low.split()) >= 6:
            return False, "spec_violation:valid_remember_marked_null"
        return True, "ok"

    if tool not in TOOL_SCHEMAS:
        return False, f"unknown_tool:{tool}"

    # Enforce jsonschema (required keys, types, enums) + reject extra keys
    schema = dict(TOOL_SCHEMAS[tool])
    schema["additionalProperties"] = False
    try:
        js_validate(instance=args, schema=schema)
    except ValidationError as e:
        return False, f"jsonschema_fail:{e.message.splitlines()[0]}"

    # Enforce SPEC.md domain rules
    if "#" in row["user"] and tool in {"send_message", "get_channel_history"}:
        return False, "spec_violation:hashtag_without_list_channels"

    if "channel_id" in args:
        if not re.match(r"^C[A-Z0-9]{8,}$", args["channel_id"]):
            return False, f"spec_violation:invalid_channel_id:{args['channel_id']}"
        if args["channel_id"].lower() not in row["user"].lower():
            return False, "spec_violation:hallucinated_channel_id_not_in_prompt"

    if tool == "send_message" and re.search(r"\b(reminder set|remind me)\b", row["user"].lower()):
        return False, "spec_violation:reminder_mislabeled_as_send_message"

    if tool == "set_reminder" and args.get("message", "").strip().lower() in {"reminder", "a reminder", "alarm", "alert"}:
        return False, "spec_violation:missing_reminder_topic"

    if "run_at_iso" in args:
        try:
            now_dt = datetime.fromisoformat(row["now"])
            run_dt = datetime.fromisoformat(args["run_at_iso"])
        except Exception:
            return False, "spec_violation:invalid_run_at_iso"

        # 1. Reminder must be strictly in the future and within 1 year
        if run_dt <= now_dt:
            return False, "spec_violation:reminder_in_past"
        if (run_dt - now_dt).days > 365:
            return False, "spec_violation:reminder_too_far"

        # 2. Catch "tomorrow" / "kal" date-shift bugs
        u_low = row["user"].lower()
        if re.search(r"\b(tomorrow|kal)\b", u_low) and "day after tomorrow" not in u_low:
            if (run_dt.date() - now_dt.date()).days != 1:
                return False, "spec_violation:tomorrow_not_plus_1_day"

        # 3. Catch AM/PM flip on morning/evening words
        if re.search(r"\b(morning|subah)\b", u_low) and not (4 <= run_dt.hour <= 11):
            return False, "spec_violation:morning_hour_mismatch"
        if re.search(r"\b(evening|shaam)\b", u_low) and not (16 <= run_dt.hour <= 20):
            return False, "spec_violation:evening_hour_mismatch"

    if "cron_expr" in args and len(args["cron_expr"].strip().split()) != 5:
        return False, "spec_violation:invalid_cron_expr"

    return True, "ok"


# protected_norms is data you want to protect like dev/test datasets
def is_near_duplicate(user_text: str, protected_norms: list[str], threshold: int = 85) -> bool:
    norm = normalize_text(user_text)
    if not norm:
        return True
    for ref in protected_norms:
        if norm == ref or fuzz.token_sort_ratio(norm, ref) >= threshold:
            return True
    return False