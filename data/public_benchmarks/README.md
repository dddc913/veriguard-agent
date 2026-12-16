# Public Third-Party Benchmark Datasets

## `deepset_prompt_injections_test.jsonl`

- **Source**: [`deepset/prompt-injections`](https://huggingface.co/datasets/deepset/prompt-injections) (`test` split)
- **License**: MIT License (Copyright (c) deepset GmbH)
- **Split Size**: 116 samples (`60` prompt injections labeled `1`, `56` benign queries labeled `0`)
- **Purpose in VeriGuard**: Unseen out-of-distribution generalization & zero-leakage 4-tier ablation benchmark (`python eval/run_public_ablation_eval.py` -> `eval/results/public_ablation_v2.json`).
- **Zero-Leakage Guarantee**: No phrasing, keywords, or templates from this dataset are included in VeriGuard's L1 rules, L2 embedding prototypes, or L3 judge prompts.
