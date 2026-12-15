import argparse
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from huggingface_hub import HfApi

DATA_DIR = Path("data")
DATA_FILES = ["train_v2.jsonl", "train.jsonl", "val.jsonl", "dev.jsonl", "test.jsonl", "tools.json"]

SCRUB_MAP = {
    "C0CPP0Y5EER": "C08SYNTH42X",
    "U0CPCTABJNB": "U08SYNTH99Y",
    "cartel-leader": "acme-dev-org",
}

BLOCKLIST_PATTERNS = {
    "real_workspace_id": re.compile(r"\b(C0CPP0Y5EER|U0CPCTABJNB)\b"),
    "personal_identifier": re.compile(r"\b(garv|mehta|roorkee|ellenabad|rajiv|iitr|cartel-leader)\b", re.I),
    "secret_token": re.compile(r"(xox[baprs]-[A-Za-z0-9-]+|gsk_[A-Za-z0-9]+|hf_[A-Za-z0-9]+|ghp_[A-Za-z0-9]+)"),
    "email_address": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "phone_number": re.compile(r"(?:\+91[\s-]?)?[6-9]\d{9}\b"),
}


def scan_dir(target_dir: Path):
    hits = []
    for fname in DATA_FILES:
        fpath = target_dir / fname
        if not fpath.exists():
            continue
        for line_no, line in enumerate(fpath.read_text().splitlines(), start=1):
            if not line.strip():
                continue
            for label, pat in BLOCKLIST_PATTERNS.items():
                for m in pat.finditer(line):
                    hits.append((fname, line_no, label, m.group(0)))
    return hits


parser = argparse.ArgumentParser()
parser.add_argument("--dataset-only", action="store_true", help="Skip model upload if already pushed")
args = parser.parse_args()

raw_hits = scan_dir(DATA_DIR)
summary = Counter((h[2], h[3]) for h in raw_hits)
print("Pre-scrub audit summary:", dict(summary))

STAGE_MODEL = Path("/tmp/hf_stage_model")
STAGE_DATA = Path("/tmp/hf_stage_dataset")
shutil.rmtree(STAGE_MODEL, ignore_errors=True)
shutil.rmtree(STAGE_DATA, ignore_errors=True)
STAGE_MODEL.mkdir(parents=True)
STAGE_DATA.mkdir(parents=True)

for fname in DATA_FILES:
    text = (DATA_DIR / fname).read_text()
    for real_id, synth_id in SCRUB_MAP.items():
        text = re.sub(rf"\b{re.escape(real_id)}\b", synth_id, text, flags=re.I)
    (STAGE_DATA / fname).write_text(text)

post_hits = scan_dir(STAGE_DATA)
if post_hits:
    print(f"\n[FAIL] {len(post_hits)} sensitive hits still remain after scrubbing:")
    for h in post_hits[:25]:
        print(f"  - {h[0]}:{h[1]} [{h[2]}] -> {h[3]!r}")
    sys.exit(1)

print("[PASS] Staged dataset verified clean (0 real Slack IDs, names, emails, or tokens).")

api = HfApi()
user = api.whoami()["name"]
MODEL_REPO = f"{user}/agenttune-functiongemma-270m-v2"
DATASET_REPO = f"{user}/agenttune-slack-tool-calling"

if not args.dataset_only:
    shutil.copytree("adapter_v2", STAGE_MODEL / "adapter_v2")
    shutil.copy2("artifacts/agenttune-functiongemma-270m-v2-q8_0.gguf", STAGE_MODEL / "agenttune-functiongemma-270m-v2-q8_0.gguf")
    shutil.copy2("Modelfile", STAGE_MODEL / "Modelfile")
    shutil.copy2(STAGE_DATA / "tools.json", STAGE_MODEL / "tools.json")
    if Path("results/quant_eval_summary.json").exists():
        shutil.copy2("results/quant_eval_summary.json", STAGE_MODEL / "quant_eval_summary.json")

    model_yaml = "\n".join([
        "---",
        "license: gemma",
        "base_model: google/functiongemma-270m-it",
        "datasets:",
        f"  - {DATASET_REPO}",
        "language:",
        "  - en",
        "  - hi",
        "tags:",
        "  - functiongemma",
        "  - function-calling",
        "  - tool-use",
        "  - lora",
        "  - gguf",
        "  - ollama",
        "  - slack-agent",
        "library_name: peft",
        "---",
    ])
    model_body = f"""
# AgentTune v2 (`FunctionGemma-270M` LoRA + `Q8_0` GGUF)

Fine-tuned [`google/functiongemma-270m-it`](https://huggingface.co/google/functiongemma-270m-it) (`r=16` LoRA, `3.80M` trainable parameters) for single-turn English and Romanized Hinglish Slack workspace tool routing across 11 tools.

## Benchmark Summary

| Split / Format | Accuracy | Notes |
| :--- | :---: | :--- |
| **Locked Test Set (`test.jsonl`, `n=110`)** | **82.7% (`91/110`)** | `+44.5 pts` over zero-shot base (`38.2%`); `86.4%` (`95/110`) functional match |
| **Dev Set — 16-bit PyTorch (`dev.jsonl`, `n=50`)** | **88.0% (`44/50`)** | `seed=42` checkpoint |
| **Dev Set — `Q8_0` GGUF (`dev.jsonl`, `n=50`)** | **90.0% (`45/50`)** | `~290 MB`, `141.4 tok/s` (`50.7 ms` per 8-token tool call) on Apple M2 Metal |

## Quickstart with Ollama (`Q8_0` GGUF)

```bash
huggingface-cli download {MODEL_REPO} agenttune-functiongemma-270m-v2-q8_0.gguf Modelfile --local-dir .
mkdir -p artifacts && mv agenttune-functiongemma-270m-v2-q8_0.gguf artifacts/
ollama create agenttune-v2 -f Modelfile
```

## License & Terms of Use

This model is a derivative fine-tune of **`google/functiongemma-270m-it`** and is governed by the **[Gemma Terms of Use](https://ai.google.dev/gemma/terms)**. By downloading or using these weights or GGUF artifacts, you agree to comply with Google's Gemma Terms of Use, including the Gemma Prohibited Use Policy.
"""
    (STAGE_MODEL / "README.md").write_text(model_yaml + "\n" + model_body)

    api.create_repo(repo_id=MODEL_REPO, repo_type="model", exist_ok=True)
    print(f"\nUploading model + Q8_0 GGUF to https://huggingface.co/{MODEL_REPO} ...")
    api.upload_folder(
        folder_path=str(STAGE_MODEL),
        repo_id=MODEL_REPO,
        repo_type="model",
        commit_message="Upload AgentTune v2 LoRA adapter, Q8_0 GGUF, Modelfile, and Gemma license card",
    )

dataset_yaml = "\n".join([
    "---",
    "license: apache-2.0",
    "language:",
    "  - en",
    "  - hi",
    "task_categories:",
    "  - text-generation",
    "tags:",
    "  - function-calling",
    "  - tool-use",
    "  - hinglish",
    "  - synthetic",
    "  - slack",
    "configs:",
    "  - config_name: default",
    "    data_files:",
    "      - split: train",
    "        path: train_v2.jsonl",
    "      - split: validation",
    "        path: val.jsonl",
    "      - split: dev",
    "        path: dev.jsonl",
    "      - split: test",
    "        path: test.jsonl",
    "---",
])
dataset_body = f"""
# AgentTune Slack Tool-Calling Dataset

Privacy-audited synthetic English and Romanized Hinglish dataset for training and evaluating tool-calling SLMs across 11 Slack workspace tools (`tools.json`). All channel IDs, user IDs, timestamps, and messages are 100% synthetic with zero real Slack workspace IDs or private user data.

## Splits

| File | Rows | Purpose |
| :--- | :---: | :--- |
| `train_v2.jsonl` | 922 | Main `v2` training set (`722` base synthetic + `200` error-targeted hard examples) |
| `train.jsonl` | 722 | `v1` baseline training split |
| `val.jsonl` | 128 | Validation loss checkpointing split |
| `dev.jsonl` | 50 | Stratified development and ablation benchmark |
| `test.jsonl` | 110 | Locked held-out test set (`rapidfuzz` anti-leakage threshold `< 85`) |

## Related Model

Fine-tuned weights and `Q8_0` GGUF: [`{MODEL_REPO}`](https://huggingface.co/{MODEL_REPO}) (licensed under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms)).
"""
(STAGE_DATA / "README.md").write_text(dataset_yaml + "\n" + dataset_body)

api.create_repo(repo_id=DATASET_REPO, repo_type="dataset", exist_ok=True)
print(f"Uploading scrubbed dataset to https://huggingface.co/datasets/{DATASET_REPO} ...")
api.upload_folder(
    folder_path=str(STAGE_DATA),
    repo_id=DATASET_REPO,
    repo_type="dataset",
    commit_message="Upload privacy-audited English/Hinglish Slack tool-calling dataset splits",
)

print("\n[DONE] Published successfully:")
print(f"  Model   : https://huggingface.co/{MODEL_REPO}")
print(f"  Dataset : https://huggingface.co/datasets/{DATASET_REPO}")
