# Stage 1 Baselines

- **v1 Target:** >= 85.0% (94/110) overall, >= 90.0% on `lookup_first` and `no_tool_ambiguous`.
- **Hardware Note:** `unsloth/functiongemma-270m-it` ran locally on a Colab Tesla T4 GPU (16-bit); Groq ran on remote cloud LPU infrastructure, so latencies are not hardware-equivalent.

| Model | Overall | direct_tool (55) | lookup_first (15) | confusing_pairs (15) | no_tool_ambiguous (25) | Median Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base FunctionGemma-270M | 42/110 (38.2%) | 19/55 | 3/15 | 4/15 | 16/25 | 4816.6 ms |
| Groq (openai/gpt-oss-120b) | 105/110 (95.5%) | 52/55 | 15/15 | 14/15 | 24/25 | 1351.4 ms |
