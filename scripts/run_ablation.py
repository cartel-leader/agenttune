import gc
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import unsloth
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only

import torch
from datasets import Dataset
from tqdm.auto import tqdm
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.score import evaluate  # noqa: E402

MAX_SEQ_LEN = 2048


def build_dev_prompt(now_str: str) -> str:
    return (
        "You are a model that can do function calling with the following functions.\n"
        f"Current datetime: {now_str}\n"
        "Rules:\n"
        "- Use channel_id (e.g. CXXXXXXXXXX), never a #channel name. If only a #name is given, call list_channels first.\n"
        "- If required details (channel, time, query, or message text) are missing or ambiguous, do not call any tool—ask a clarifying question instead."
    )


def stratified_sample(rows: list[dict], fraction: float, seed: int) -> list[dict]:
    if fraction >= 1.0:
        return list(rows)
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for r in rows:
        buckets[str(r["expected"]["tool"])].append(r)

    sampled = []
    for tool_key in sorted(buckets.keys()):
        group = list(buckets[tool_key])
        rng.shuffle(group)
        k = max(1, round(len(group) * fraction))
        sampled.extend(group[:k])
    rng.shuffle(sampled)
    return sampled


def format_row(row: dict, tokenizer, tools: list[dict]) -> dict:
    tool_name = row["expected"]["tool"]
    tool_args = row["expected"]["args"]

    if tool_name is not None:
        assistant_msg = {
            "role": "assistant",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": tool_name, "arguments": tool_args},
                }
            ],
        }
    else:
        u_low = row["user"].lower().strip()
        if any(w in u_low for w in ["hi", "hey", "hello", "thanks", "shukriya", "kaise ho", "kya haal"]):
            reply = "Hi! I can help you send Slack messages, check channel history, manage reminders, or save notes. What would you like to do?"
        else:
            reply = "Could you clarify the missing details (such as the specific channel, time, message, or item) so I can help with that?"
        assistant_msg = {"role": "assistant", "content": reply}

    msgs = [
        {"role": "developer", "content": build_dev_prompt(row["now"])},
        {"role": "user", "content": row["user"]},
        assistant_msg,
    ]
    text = tokenizer.apply_chat_template(
        msgs, tools=tools, tokenize=False, add_generation_prompt=False
    )
    if tokenizer.bos_token and text.startswith(tokenizer.bos_token):
        text = text[len(tokenizer.bos_token):]
    return {"text": text}


def run_single_seed(
    run_name: str,
    data_file: str,
    fraction: float,
    rank: int,
    seed: int,
    out_root: Path,
    lr: float = 2e-4,
    epochs: int = 3,
):
    assert torch.cuda.is_available(), 'No GPU! Switch Colab to Runtime -> Change runtime type -> T4 GPU.'
    run_dir = out_root / run_name / f"seed_{seed}"
    score_file = run_dir / "score_dev.json"
    if score_file.exists():
        cached = json.loads(score_file.read_text())
        print(f"[SKIP] {run_name} seed={seed} already done -> {cached['overall']}")
        return cached

    run_dir.mkdir(parents=True, exist_ok=True)
    tools = json.loads((ROOT / "data" / "tools.json").read_text())
    raw_train = [json.loads(l) for l in (ROOT / data_file).read_text().splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in (ROOT / "data" / "val.jsonl").read_text().splitlines() if l.strip()]
    dev_rows = [json.loads(l) for l in (ROOT / "data" / "dev.jsonl").read_text().splitlines() if l.strip()]

    train_rows = stratified_sample(raw_train, fraction=fraction, seed=seed)
    lora_alpha = rank * 2

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/functiongemma-270m-it",
        max_seq_length=MAX_SEQ_LEN,
        dtype=torch.float16,
        load_in_4bit=False,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=rank,
        lora_alpha=lora_alpha,
        lora_dropout=0,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=seed,
    )

    train_ds = Dataset.from_list([format_row(r, tokenizer, tools) for r in train_rows])
    val_ds = Dataset.from_list([format_row(r, tokenizer, tools) for r in val_rows])

    steps_per_epoch = max(1, (len(train_rows) + 7) // 8)
    warmup_steps = max(1, round(0.06 * steps_per_epoch * epochs))

    args = SFTConfig(
        output_dir=f"/tmp/abl_{run_name}_s{seed}",
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LEN,
        packing=False,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        num_train_epochs=epochs,
        learning_rate=lr,
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        weight_decay=0.01,
        max_grad_norm=1.0,
        fp16=True,
        bf16=False,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=25,
        save_strategy="no",
        seed=seed,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=args,
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<start_of_turn>user\n",
        response_part="<start_of_turn>model\n",
    )

    t_start = time.perf_counter()
    trainer.train()
    train_time_sec = round(time.perf_counter() - t_start, 1)

    (run_dir / "loss_history.json").write_text(
        json.dumps(trainer.state.log_history, indent=2)
    )

    FastLanguageModel.for_inference(model)
    model.generation_config.max_length = None

    stop_ids = [tokenizer.eos_token_id] if isinstance(tokenizer.eos_token_id, int) else list(tokenizer.eos_token_id)
    for tok in ["<end_function_call>", "<end_of_turn>"]:
        ids = tokenizer.encode(tok, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in stop_ids:
            stop_ids.append(ids[0])

    pred_path = run_dir / "pred_dev.jsonl"
    with pred_path.open("w") as f:
        for row in tqdm(dev_rows, desc=f"{run_name} s={seed}", leave=False):
            msgs = [
                {"role": "developer", "content": build_dev_prompt(row["now"])},
                {"role": "user", "content": row["user"]},
            ]
            pt = tokenizer.apply_chat_template(
                msgs, tools=tools, tokenize=False, add_generation_prompt=True
            )
            inp = tokenizer(pt, return_tensors="pt").to("cuda")
            t0 = time.perf_counter()
            out = model.generate(**inp, max_new_tokens=128, do_sample=False, eos_token_id=stop_ids)
            lat_ms = round((time.perf_counter() - t0) * 1000, 1)
            raw = tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=False)
            f.write(json.dumps({"id": row["id"], "raw_output": raw, "latency_ms": lat_ms}) + "\n")

    report = evaluate(ROOT / "data" / "dev.jsonl", pred_path, ROOT / "data" / "tools.json")
    score_file.write_text(json.dumps(report, indent=2))

    cfg = {
        "run_name": run_name,
        "data_file": data_file,
        "fraction": fraction,
        "train_rows": len(train_rows),
        "rank": rank,
        "lora_alpha": lora_alpha,
        "lr": lr,
        "epochs": epochs,
        "seed": seed,
        "train_time_sec": train_time_sec,
        "dev_overall": report["overall"],
    }
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"[DONE] {run_name} seed={seed} | time={train_time_sec}s | dev={report['overall']}")

    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()
    return report
