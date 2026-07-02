# Where is Correctness Encoded in an LLM during CoT?

**Probing correctness in the internal representations of large language models**

**Author:** Elad Moshe · IE Madrid MSc Computer Science (2026)
**Supervisors:** Prof. Luciano Dyballa · Prof. Andrea Cremaschi

## Overview

This repository contains the full experimental codebase and deliverables for my MSc capstone research, which investigates the **mechanistic basis of Chain-of-Thought (CoT) reasoning** in large language models. Across fourteen experiments on Gemma-2-2B-IT, the project combines linear probing of the residual stream, Sparse Autoencoder (SAE) feature decomposition, answer-probability trajectory tracking, and causal interventions (feature ablation, steering, and activation patching) to ask **where and how well correctness is encoded internally** — and whether current interpretability tools can read it.

## Key Findings

- **Correctness is encoded in the residual stream before the answer is written.** A logistic regression probe on Layer-18 activations at the last pre-answer token predicts CoT correctness with **AUROC = 0.801** (GSM8K, n = 400), and the signal *builds during the chain* (0.648 pre-reasoning → 0.801 post-reasoning within CoT).
- **Accuracy collapses under domain shift — the signal doesn't.** On 500 novel controlled arithmetic variants, CoT accuracy drops 42 pp (51% → 9.2%) while the probe holds at **AUROC = 0.833**. Solving a problem and internally registering whether it was solved are separable capabilities.
- **The signal is diffuse and escapes current interpretability tools under CoT.** The Gemma Scope SAE error term carries the full signal (AUROC 0.770, matching the raw residual) while the named feature vector carries substantially less (0.677), with R² = 0.014 reconstruction. Under NoCoT, by contrast, named features capture the signal well (0.777).
- **SAE-guided causal interventions are ineffective.** Ablating the top-10 degrader features flipped **0/30** incorrect answers; a 40-feature single-ablation sweep flipped **0/40**; activation patching at the division token changed nothing at any scale (0.25–1.5×). Correlational feature rankings do not translate into causal control.
- **CoT errors are systematic, not random.** On 100 structurally identical problems, 68% of errors trace to bad problem representation (e.g., wrong numerator), not arithmetic; a further group are floor-instead-of-ceiling off-by-one errors.
- **The rationalization account is not supported.** Wrong-answer chains do not commit to their answer earlier than correct chains (p = 0.471).
- **Late-chain suppression (preliminary, n = 18).** In 78% of clean incorrect chains, the gold-correct answer transiently reached a higher peak probability than the generated wrong answer — motivating future work on the representation-to-output transition.

## Repository Structure

```
notebooks/       Jupyter notebooks for all experiments (Exp1–Exp15)
results/         Key CSV outputs: probe results, SAE feature rankings, steering logs
figures/         All visualizations (48 PNGs)
deliverables/    Final thesis paper, scientific poster, and defense presentation
```

## Experiments

| Notebook | Description |
|----------|-------------|
| exp1_residual_stream_regression | Logistic regression probes on residual stream activations (Layers 6/12/18, Pos A/B) |
| exp2_sae_decomposition | SAE decomposition of the correctness signal (raw vs. reconstructed vs. features vs. error) |
| exp3_logprob_mean | Output-level log-probability baseline for correctness prediction |
| exp4_flipped_problems_classifier | CoT vs. NoCoT activation separation on flipped problems; PCA sub-cluster discovery |
| exp4_5_result_analysis | Follow-up analysis of PCA sub-clusters (relational vs. additive problem types) |
| exp5_mode_switch_control | Correct-only control: mode separation is not driven by correctness |
| exp6_shuffled_label_baseline | Shuffled-label permutation null for all probe results |
| exp7_10_nla | CoT vs. NoCoT accuracy across model scales; exploratory NLA analyses |
| exp11_token_type_attribution | Token-type attribution of the correctness signal across the chain |
| exp12_answer_probability_trajectory | Answer-digit probability trajectories; commitment timing and late-chain suppression |
| exp14_numerical_consistency | 100 controlled variants: behavioral consistency, failure-mode classification, SAE feature ranking, degrader steering, single-feature ablation, activation patching |
| exp15_residual_stream_lemon | Residual-stream probing on 500 controlled variants — generalization test |

## Data & Models

- **Primary model:** Gemma-2-2B-IT (26 layers, d_model = 2,304), via TransformerLens / SAELens
- **Behavioral reference:** Gemma-3-27B-IT (Experiment 7 accuracy comparison)
- **SAE:** Gemma Scope, Layer 12, 16,384 features
- **Datasets:** GSM8K (n = 400, test split, seed = 42) + purpose-built controlled arithmetic variants ("lemon-tree" template; n = 100 behavioral/causal study, n = 500 probing)
- **Metric:** AUROC via 5-fold stratified cross-validation

## License

MIT — see [LICENSE](LICENSE)
