# Stage 5 — Controlled Ablations (`google/functiongemma-270m-it`)

All ablations were evaluated on the 50-example stratified dev set (`data/dev.jsonl`) across **3 fixed random seeds (`42`, `102`, `2026`)** using identical training hyperparameters (`3 epochs`, `batch_size=4`, `grad_accum=2`, `lr=2e-4`, cosine schedule, `max_seq_length=2048`, `bf16=False`, `load_in_4bit=False`).

## Summary Results (3-Seed Mean & Min–Max Range)

| Configuration | Dataset | Rows | LoRA Rank (`Trainable Params`) | Seed 42 | Seed 102 | Seed 2026 | Mean (Min–Max Range) | Δ vs. `v2_baseline` | Avg Train Time |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `v2_baseline` | `train_v2.jsonl` (100%) | 922 | `r=16` (`3.80M` / `1.40%`) | 86.0% (43/50) | 90.0% (45/50) | 86.0% (43/50) | **87.3%** (86.0%–90.0%) | — | 48.9 min |
| `abl_no_target200` | `train.jsonl` (100%) | 722 | `r=16` (`3.80M` / `1.40%`) | 72.0% (36/50) | 70.0% (35/50) | 72.0% (36/50) | **71.3%** (70.0%–72.0%) | **-16.0%** | 38.5 min |
| `abl_data_25pct` | `train_v2.jsonl` (25%) | 230 | `r=16` (`3.80M` / `1.40%`) | 60.0% (30/50) | 58.0% (29/50) | 60.0% (30/50) | **59.3%** (58.0%–60.0%) | **-28.0%** | 12.8 min |
| `abl_data_50pct` | `train_v2.jsonl` (50%) | 460 | `r=16` (`3.80M` / `1.40%`) | 76.0% (38/50) | 80.0% (40/50) | 80.0% (40/50) | **78.7%** (76.0%–80.0%) | **-8.7%** | 25.6 min |
| `abl_rank_8` | `train_v2.jsonl` (100%) | 922 | `r=8` (`1.90M` / `0.70%`) | 86.0% (43/50) | 88.0% (44/50) | 84.0% (42/50) | **86.0%** (84.0%–88.0%) | **-1.3%** | 51.9 min |
| `abl_rank_32` | `train_v2.jsonl` (100%) | 922 | `r=32` (`7.59M` / `2.75%`) | 90.0% (45/50) | 94.0% (47/50) | 94.0% (47/50) | **92.7%** (90.0%–94.0%) | **+5.3%** | 50.8 min |

## Key Findings & Methodological Caveats

1. **Error-Targeted Slice + Volume (`-16.0%` when removed):**
   Removing the 200 hard examples (`abl_no_target200`, 722 rows) drops 3-seed mean dev accuracy from **87.3% to 71.3%** with non-overlapping ranges (`86.0%–90.0%` vs. `70.0%–72.0%`).
   - *Caveats:* This ablation varies both targeted slice composition and total dataset volume (`922` vs. `722` rows), and prompt ID-leak scrubbing was not ablated separately. Additionally, because the 200 hard examples were authored after inspecting `v1` dev failures, dev accuracy benefits from slice alignment—consistent with `v2` settling at **82.7% strict (86.4% functional)** on the untouched 110-case `data/test.jsonl`.

2. **Data Scaling (`59.3% → 78.7% → 87.3%`):**
   Stratified subsampling of `train_v2.jsonl` shows monotonic gains with tight cross-seed variance (`±1%–2%`): `230` rows (`59.3%`) → `460` rows (`78.7%`, `+19.4%`) → `922` rows (`87.3%`, `+8.6%`).
   - *Caveat:* Because `num_train_epochs=3` was held constant across all runs, smaller subsets also received proportionally fewer optimizer steps (`87` steps at 25% and `174` steps at 50% vs. `348` steps at 100%), so the drop reflects both reduced data coverage and a smaller training step budget.

3. **LoRA Rank Capacity (`r=8` vs. `r=16` vs. `r=32`):**
   - **`r=8` (1.90M params):** Achieves **86.0%** (`-1.3%`, under 1 dev example behind `r=16`), showing half the adapter parameters already capture most of the 11-tool routing boundary.
   - **`r=32` (7.59M params):** Reaches **92.7%** (`90.0%–94.0%`), appearing **promising on dev**. However, on `n=50` dev examples, a `+5.3%` mean difference corresponds to ~2.7 examples and the seed ranges meet at `90.0%` (`86.0%–90.0%` vs. `90.0%–94.0%`).
   - **Test-Set Integrity Policy:** `v2` (`r=16`) remains our locked test benchmark (`82.7%` strict / `86.4%` functional on `data/test.jsonl`) to prevent post-hoc dev-to-test selection bias; `r=32` is documented as a candidate for future held-out evaluation.