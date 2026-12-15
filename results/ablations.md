# AgentTune Stage 5 — Controlled Ablations (`data/dev.jsonl`, 3 Seeds)

## Pre-Run Decisions
- **Baseline:** `v2` config (`train_v2.jsonl` = 922 rows, `r=16`, `lora_alpha=32`, `lr=2e-4`, `epochs=3`, `CXXXXXXXXXX` prompt).
- **Seeds:** `42`, `102`, `2026` (report `mean` and `min–max` range on `data/dev.jsonl`; `data/test.jsonl` stays strictly locked).
- **Real Improvement Threshold:** Mean delta `>= +4.0%` (`>= 2` rows on 50-row dev) with at least `2/3` seeds outperforming the `v2` 3-seed mean.
- **Dev Set Policy:** Keep `data/dev.jsonl` fixed at 50 rows to preserve exact comparability with `v1` and `v2`; control `2%/row` granularity noise via 3-seed averaging.

## Step 2: Pre-Run Hypotheses (Written Before Execution)

| Run Group | Variable Changed | Expected Dev Mean | Hypothesis (Why) |
|---|---|---|---|
| **Baseline (`v2`)** | `train_v2` (922), `r=16` | `~86%–88%` | Reference `v2` performance across 3 seeds. |
| **Ablation 1: No Targeted 200** | `data/train.jsonl` (722 rows, `CXXXXXXXXXX` prompt) | `~76%–80%` (`-8%` to `-10%`) | Without the 200 targeted rows, `remember` `category` (`6.1%` coverage) and abstention (`no_tool_ambiguous`) will drop back toward `v1`, proving targeted curation drives the gain. |
| **Ablation 2a: 25% Data** | `230` stratified rows from `train_v2` | `~68%–74%` (`-14%` to `-18%`) | ~20 rows per tool is too sparse for Hinglish + strict schema/abstention boundaries on a 270M model. |
| **Ablation 2b: 50% Data** | `461` stratified rows from `train_v2` | `~80%–84%` (`-4%` to `-6%`) | Core tool routing (`lookup_first`, basic calls) will saturate early, while tail edge cases (`confusing_pairs`, `no_tool_ambiguous`) will lag `100%` data. |
| **Ablation 3a: LoRA `r=8`** | `r=8, lora_alpha=16` | `~84%–88%` (`±2%`, noise) | 270M base model already knows Gemma tool tokens; `r=8` (~1.9M params) should capture nearly the same routing boundary as `r=16`. |
| **Ablation 3b: LoRA `r=32`** | `r=32, lora_alpha=64` | `~84%–88%` (`±2%`, noise) | Higher rank on only 922 rows adds parameter capacity without new supervision, risking slight overfitting on `no_tool_ambiguous` rather than improving calendar math. |

## Step 6: Results Table (To Be Populated After Runs)

| Run | Change vs `v2` | Overall Dev (Mean, Min–Max) | `direct_tool` | `lookup_first` | `confusing_pairs` | `no_tool_ambiguous` | Avg Train Time | Conclusion ("Kyu") |
|---|---|---|---|---|---|---|---|---|
| `v2_baseline` | None (922 rows, `r=16`) | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `abl_no_target200` | `train.jsonl` (722 rows) | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `abl_data_25pct` | `25%` `train_v2` (230 rows) | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `abl_data_50pct` | `50%` `train_v2` (461 rows) | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `abl_rank_8` | `r=8, alpha=16` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `abl_rank_32` | `r=32, alpha=64` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
