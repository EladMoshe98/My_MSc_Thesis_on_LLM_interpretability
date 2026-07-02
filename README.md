# CoT Interpretability - MSc Research Thesis

**Author:** Elad Moshe - IE Madrid MSc Computer Science (2026)

## Overview

This repository contains the full experimental codebase and deliverables for my MSc capstone research, which investigates the **mechanistic basis of Chain-of-Thought (CoT) reasoning** in Large Language Models. The project combines logprob-level probing, Sparse Autoencoder (SAE) feature decomposition, and causal mediation analysis to understand *what internal representations drive correct vs. incorrect reasoning steps*.

## Key Findings

- **Logprob signals** at the step level reliably predict final answer correctness - this signal is fundamental, not a formatting artifact (persists without system prompts).
- **SAE features** can be identified that causally mediate correctness in CoT reasoning (H1 confirmed via activation patching).
- The **H-DILUTE hypothesis**: correct-reasoning features activate but are diluted by irrelevant co-activating features in failure cases.

## Repository Structure

```
notebooks/       Jupyter notebooks for all experiments (Exp1-Exp15)
results/         Key CSV outputs: feature rankings, logprob results, classifier data
figures/         All visualizations (48 PNGs)
deliverables/    Final thesis paper, scientific poster, and defense presentation
```

## Experiments

| Notebook | Description |
|----------|-------------|
| exp1_residual_stream_regression | Residual stream logprob regression |
| exp2_sae_decomposition | SAE feature decomposition of CoT steps |
| exp3_logprob_mean | Step-level logprob mean analysis |
| exp4_flipped_problems_classifier | Classifier on flipped vs. correct problems |
| exp4_5_result_analysis | Combined result analysis |
| exp5_mode_switch_control | Mode-switching control experiment |
| exp6_shuffled_label_baseline | Shuffled-label null baseline |
| exp7_10_nla | Gemma-3 reference with NLA |
| exp11_token_type_attribution | Token-type attribution analysis |
| exp12_answer_probability_trajectory | Answer probability trajectory across steps |
| exp14_numerical_consistency | Numerical consistency and SAE feature ranking |
| exp15_residual_stream_lemon | Residual stream LEMON analysis |

## Model

All experiments use **Gemma-2 and Gemma-3** via TransformerLens / SAELens.

## License

MIT - see [LICENSE](LICENSE)
