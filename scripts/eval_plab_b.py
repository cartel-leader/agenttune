#!/usr/bin/env python3
"""Plan B Head-to-Head: Train v2 (r=16) and v3_r32 (r=32) on train_v2.jsonl (seed=42),
save merged 16-bit models for Step 2 GGUF export, and evaluate both once on data/test_fresh.jsonl."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
ARTIFACTS_DIR = ROOT / "artifacts"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

BASE_MODEL = "unsloth/functiongemma-270m-it"
SEED = 42


def build_dev_prompt(now_iso: str) -> str:
    return (
        "You are a model that can do function calling with the following functions.\n"
        f"Current datetime: {now_iso}\n"
        "Rules:\n"
        "- Use channel_id (e.g. CXXXXXXXXXX), never a #channel name. If only a #name is given, call list_channels first.\n"
        "- If required details (channel, time, query, or message text) are missing or ambiguous, do not call any tool—ask a clarifying question instead."
    )


def format_training_row(row: dict, tools: list[dict], tokenizer) -> dict:
    prompt_text = row.get("prompt") or row.get("user_message")
    exp = row["expected"]
    messages = [
        {"role": "developer", "content": build_dev_prompt(row["now"])},
        {"role": "user", "content": prompt_text},
    ]
    if exp["tool"] is None:
        messages.append({"role": "assistant", "content": "Could you clarify the missing details before I proceed?"})
    else:
        messages.append(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": exp["tool"], "arguments": exp["args"]},
                    }
                ],
            }
        )
    text = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text}


def train_and_eval(tag: str, rank: int, tools: list[dict]) -> dict:
    t0 = time.time()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=2048,
        load_in_4bit=False,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        random_state=SEED,
    )

    train_ds = load_dataset("json", data_files=str(DATA_DIR / "train_v2.jsonl"), split="train").map(
        lambda r: format_training_row(r, tools, tokenizer)
    )
    val_ds = load_dataset("json", data_files=str(DATA_DIR / "val.jsonl"), split="train").map(
        lambda r: format_training_row(r, tools, tokenizer)
    )

    out_dir = ARTIFACTS_DIR / f"ckpt_{tag}"
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        dataset_text_field="text",
        max_seq_length=2048,
        args=SFTConfig(
            output_dir=str(out_dir),
            per_device_train_batch_size=4,
            gradient_accumulation_steps=2,
            num_train_epochs=3,
            learning_rate=2e-4,
            lr_scheduler_type="cosine",
            warmup_ratio=0.06,
            optim="adamw_8bit",
            weight_decay=0.01,
            max_grad_norm=1.0,
            fp16=False,
            bf16=False,
            eval_strategy="steps",
            eval_steps=25,
            save_strategy="steps",
            save_steps=25,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            seed=SEED,
            logging_steps=25,
            report_to="none",
        ),
    )
    trainer.train()
    train_sec = round(time.time() - t0, 1)

    # Save merged 16-bit checkpoint immediately so Step 2 GGUF export needs zero retraining
    merged_dir = ARTIFACTS_DIR / f"merged_{tag}"
    model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")

    # Run deterministic inference on data/test_fresh.jsonl
    FastLanguageModel.for_inference(model)
    test_rows = [json.loads(l) for l in (DATA_DIR / "test_fresh.jsonl").read_text().splitlines() if l.strip()]
    pred_path = RESULTS_DIR / f"pred_{tag}_test_fresh.jsonl"
    preds = []

    for row in test_rows:
        prompt_text = row.get("prompt") or row.get("user_message")
        messages = [
            {"role": "developer", "content": build_dev_prompt(row["now"])},
            {"role": "user", "content": prompt_text},
        ]
        prompt_str = tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt_str, return_tensors="pt").to("cuda")
        t_inf = time.time()
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=160,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        lat_ms = round((time.time() - t_inf) * 1000.0, 1)
        gen_text = tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)
        for stop_tok in ["<end_of_turn>", "<eos>"]:
            if stop_tok in gen_text:
                gen_text = gen_text.split(stop_tok)[0]
        preds.append(
            {
                "id": row["id"],
                "category": row["category"],
                "raw_output": gen_text.strip(),
                "latency_ms": lat_ms,
            }
        )

    pred_path.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in preds) + "\n")

    # Score via existing eval/score.py
    score_cmd = [
        sys.executable,
        str(ROOT / "eval" / "score.py"),
        "--gold",
        str(DATA_DIR / "test_fresh.jsonl"),
        "--pred",
        str(pred_path),
    ]
    res = subprocess.run(score_cmd, capture_output=True, text=True, check=True)
    print(f"\n=== {tag} (r={rank}) | train_time={train_sec}s ===")
    print(res.stdout)
    return {"tag": tag, "rank": rank, "train_sec": train_sec, "score_stdout": res.stdout, "merged_dir": str(merged_dir)}


def main() -> None:
    tools = json.loads((DATA_DIR / "tools.json").read_text())
    summary = []
    for tag, rank in [("v2_r16", 16), ("v3_r32", 32)]:
        summary.append(train_and_eval(tag, rank, tools))
    (RESULTS_DIR / "plan_b_eval.json").write_text(json.dumps(summary, indent=2))
    print("[DONE] Saved Plan B results to results/plan_b_eval.json")


if __name__ == "__main__":
    main()