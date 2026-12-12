# Stage 1 Baselines

- **v1 Target:** >= 85.0% (94/110) overall, >= 90.0% on `lookup_first` and `no_tool_ambiguous`.
- **Hardware Note:** `unsloth/functiongemma-270m-it` ran locally on a Colab Tesla T4 GPU (16-bit); Groq ran on remote cloud LPU infrastructure, so latencies are not hardware-equivalent.

| Model | Overall | direct_tool (55) | lookup_first (15) | confusing_pairs (15) | no_tool_ambiguous (25) | Median Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base FunctionGemma-270M | 42/110 (38.2%) | 19/55 | 3/15 | 4/15 | 16/25 | 4816.6 ms |
| Groq (openai/gpt-oss-120b) | 105/110 (95.5%) | 52/55 | 15/15 | 14/15 | 24/25 | 1351.4 ms |
### Base Model Failure & Latency Audit
- **Truncation / Syntax Check:** `0/110` unclosed `<start_function_call>` blocks (`0` parse errors), confirming the `38.2%` baseline score is uncorrupted by `max_new_tokens`.
- **Latency Breakdown:** Median latency dropped from `5389.6 ms` (first 30 rows with CPU `stop_strings`) to `4351.6 ms` (last 80 rows with GPU `eos_token_id`); remaining latency is due to Tesla T4 lacking native `bfloat16` (forcing `float32` execution).
- **68 Failure Breakdown:** `missed_tool`: 26 (38.2%), `wrong_tool`: 26 (38.2%), `false_positive_tool`: 9 (13.2%), `bad_or_missing_args`: 7 (10.3%), `parse_error`: 0 (0%).