# AgentTune v1 — Fine-Tuning Configuration & Design Decisions

- **Base Model:** `unsloth/functiongemma-270m-it`
- **Hardware:** Google Colab Tesla T4 (15 GB VRAM)
- **Dataset:** `data/train.jsonl` (722 rows) | `data/val.jsonl` (128 rows) | Evaluation: `data/dev.jsonl` (held-out `data/test.jsonl` untouched)

---

## 1. LoRA Rank, Target Modules & Quantization

- **Decision:** 16-bit LoRA (`load_in_4bit=False`, `dtype=torch.float16`) with `r=16`, `lora_alpha=32`, `lora_dropout=0`, applied to all 7 linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
- **Reasoning:**
  - **Why `r=16` on a 270M model:** `functiongemma-270m-it` has ~270M parameters (~540 MB in fp16). Rank `r=16` adds ~3.8M trainable parameters (~1.4% of base), giving enough representational capacity to learn bilingual Hinglish phrasing, 11 tool schemas, `#channel` lookup-first routing, and abstention rules without memorizing our 722 training examples. Smaller ranks (`r=4` or `r=8`) risk underfitting multi-constraint routing, while higher ranks (`r=64`) increase overfitting risk on <1,000 rows.
  - **Why all linear layers + `lora_alpha=32`:** Adapting both attention (`q/k/v/o`) and MLP (`gate/up/down`) layers improves structured argument formatting (ISO timestamps, cron strings, channel IDs). Setting `lora_alpha = 2 * r` (`32`) provides a stable `2.0` scaling factor.
  - **Why 16-bit instead of 4-bit QLoRA:** A 270M model easily fits inside 15 GB T4 VRAM in fp16; 4-bit quantization offers no memory advantage here while introducing quantization noise that degrades precision on a small model.

## 2. Learning Rate, Precision & Epochs

- **Decision:** `learning_rate=2e-4`, cosine LR schedule with `warmup_ratio=0.06`, `num_train_epochs=3`, effective batch size `8` (`per_device_train_batch_size=4`, `gradient_accumulation_steps=2`), `optim="adamw_8bit"`, `weight_decay=0.01`, `max_grad_norm=1.0`, `fp16=True`, `bf16=False`, `max_seq_length=2048`.
- **Reasoning:**
  - **Why `lr=2e-4` and `3` epochs:** LoRA adapters start from zero-initialized `B` matrices and require ~10x higher learning rates than full fine-tuning (`1e-5`–`3e-5`). With 722 training rows and effective batch size 8 (~90 optimizer steps/epoch), 3 epochs (~270 steps total) allows clean convergence without excessive passes over synthetic patterns.
  - **Why `fp16=True` + `max_grad_norm=1.0`:** Tesla T4 (Compute Capability 7.5) lacks native hardware `bf16` support. Using `fp16=True` with gradient clipping (`max_grad_norm=1.0`) prevents fp16 gradient overflow/NaN loss spikes.
  - **Why `max_seq_length=2048`:** The 11 tool declarations in `data/tools.json` plus the `developer` prompt occupy ~850–950 tokens; `2048` guarantees zero silent truncation of the user turn or target tool call.

## 3. Validation Monitoring & Stopping Rule

- **Decision:** Evaluate on `data/val.jsonl` every `25` steps (`eval_strategy="steps"`, `eval_steps=25`, `save_steps=25`, `save_total_limit=2`) with `load_best_model_at_end=True` and `metric_for_best_model="eval_loss"`.
- **Reasoning:**
  - Evaluating every 25 steps checks validation loss roughly 3.5 times per epoch.
  - **Stopping / Rollback Criterion:** If `eval_loss` increases across **2 consecutive evaluation intervals (50 steps)** while `train_loss` keeps decreasing, the model has begun overfitting to training surface patterns. Training is stopped early (or automatically rolled back via `load_best_model_at_end=True` to the checkpoint with the lowest `eval_loss`).

## 4. `dev.jsonl` Acceptance Criteria for v1

- **Decision:** Accept `v1` as ready for final held-out `test.jsonl` evaluation if `data/dev.jsonl` achieves:
  - **Overall Exact Match Accuracy:** `>= 80.0%` (up from `38.2%` zero-shot base)
  - **Parse / Schema Errors:** `0` malformed tool calls and `0` hallucinated `channel_id`s
  - **Hard-Slice Floor:** `>= 75.0%` on both `lookup_first` (`#channel` → `list_channels`) and `no_tool_ambiguous` (clarification/abstention)
- **Reasoning:**
  - Our end-to-end project target on `test.jsonl` is `>= 85.0%`. Requiring `>= 80.0%` overall and `>= 75.0%` on the two failure-prone categories (`lookup_first` and `no_tool_ambiguous`) on `dev.jsonl` ensures genuine generalization. If `dev.jsonl` falls short on a specific slice, we can diagnose the failure mode and train `v2` with targeted data before ever touching `data/test.jsonl`.

---

## 5. Run Results (Fill After Training)

- **Best Checkpoint Step:** `<step>`
- **Final Train Loss:** `<train_loss>` | **Best Val Loss:** `<val_loss>`
- **20-Row Sanity Overfit Score:** `<X>/20`
- **`dev.jsonl` Overall Score:** `<X>/<N> (<Y>%)`
