# Uncertainty Estimation and Calibration in Language Models

Single-pass post-hoc verification, four-regime stress testing, and valid monotone Conformal Risk Control (CRC) across **7 methods** on **`Qwen/Qwen3.8-27B`** (`TIGER-Lab/MMLU-Pro`, `560 × 4 = 2,240` instances, zero-leakage 5-fold cross-validation).

---

## Table of Contents

- [1. Introduction](#1-introduction)
- [2. Solution Methods: Intuition and Training](#2-solution-methods-intuition-and-training)
  - [2.1. Unverified Baseline: `Passive-IDK`](#21-unverified-baseline-passive-idk)
  - [2.2. Output-Space Confidence Scorers: `Raw-MSP` and `Self-Certainty`](#22-output-space-confidence-scorers-raw-msp-and-self-certainty)
  - [2.3. Output-Space Calibration Scorers: `TempScaling` and `Batch Calibration`](#23-output-space-calibration-scorers-tempscaling-and-batch-calibration)
  - [2.4. Internal Representation Scorers: `L2-Mahalanobis` and `GeoMargin`](#24-internal-representation-scorers-l2-mahalanobis-and-geomargin)
- [3. Testing Methodology and Experimental Setup](#3-testing-methodology-and-experimental-setup)
  - [3.1. Single-Pass Inference and Offline Tensor Cache](#31-single-pass-inference-and-offline-tensor-cache)
  - [3.2. Four-Regime Stress Suite and Zero-Leakage 5-Fold Cross-Validation](#32-four-regime-stress-suite-and-zero-leakage-5-fold-cross-validation)
  - [3.3. Natural Thresholding Policy and Core Evaluation Metrics](#33-natural-thresholding-policy-and-core-evaluation-metrics)
- [4. Results and Analysis](#4-results-and-analysis)
  - [4.1. Stage 1: Natural Thresholding Results and the Exposed Problem](#41-stage-1-natural-thresholding-results-and-the-exposed-problem)
  - [4.2. Addressing the Exposed Failure: Monotone Conformal Risk Control (`CRC`)](#42-addressing-the-exposed-failure-monotone-conformal-risk-control-crc)
  - [4.3. Stage 2: Before vs. After `CRC (0.02)` Across All 7 Methods](#43-stage-2-before-vs-after-crc-002-across-all-7-methods)
  - [4.4. Sensitivity to Realistic Unanswerable Prevalences (0% to 50% `AA`)](#44-sensitivity-to-realistic-unanswerable-prevalences-0-to-50-aa)
  - [4.5. Unseen Redacted (`MASK`) and "Cerulean" (`CTRL`) Stress Failures](#45-unseen-redacted-mask-and-cerulean-ctrl-stress-failures)
- [5. Discussion, Limitations, and Conclusion](#5-discussion-limitations-and-conclusion)
- [References](#references)
- [Repository Structure and Reproducibility](#repository-structure-and-reproducibility)

---

## 1. Introduction

As large language models (LLMs) transition from experimental tools to decision-support systems across medical diagnostics [1], legal reasoning [2], financial risk assessment [3], and automated education [4], their operational safety depends as much on recognizing their knowledge boundaries as on their predictive accuracy. In safety-critical domains, deploying systems devoid of dependable confidence metrics poses profound operational and ethical hazards [5], [6]. When models generate fluent yet inaccurate outputs without signaling uncertainty, users face severe real-world risks, ranging from clinical misdiagnoses and fabricated legal citations to flawed financial decisions.

A primary driver of these risks is that modern language models remain poorly calibrated and prone to overconfidence, often prioritizing fluent completion over truthfulness [5], [7]. Standard multiple-choice benchmarks reinforce this flaw by rewarding lucky guesses and implicitly penalizing hesitation [6]. Although introducing an explicit "I don't know" (IDK) option provides a direct mechanism for abstention, recent studies demonstrate that passive option augmentation alone does not resolve the issue, as models frequently fail to abstain even when a query exceeds their knowledge boundaries [8], [9]. Consequently, the core reliability challenge goes beyond merely offering an escape hatch; it lies in verifying whether the model can actually be trusted when it bypasses the abstention option and commits to a definitive answer.

In this study, we evaluate seven single-pass methods—unverified `Passive-IDK` [8] alongside six active verification scorers (`Raw-MSP`, `Self-Certainty` [10], `TempScaling` [11], [12], `Batch Calibration` [13], `L2-Mahalanobis` [14], [15], [16], and our 3-cue verifier `GeoMargin`)—under one clean, uniform stress-testing framework on the 27-billion-parameter model `Qwen/Qwen3.8-27B` [17]. Every single table and comparison figure in this report evaluates these exact seven methods side by side using six intuitive metrics: precision, coverage, abstention recall on unanswerable questions, Kalai utility, clean-question ranking (`AUROC`), and prompt-corruption failure rates.

To keep the central story unmistakable from start to finish, this report follows a strict four-part structure:

1. **Solution Methods (Section 2):** Introduces all seven methods with their core intuition, what parameters are trained on clean answerable questions, and how their decision threshold is tuned.
2. **Testing Methodology (Section 3):** Explains how single-pass outputs are extracted from `Qwen/Qwen3.8-27B`, how the four-regime stress suite and zero-leakage cross-validation are constructed, and how the core metrics work.
3. **Results and Analysis (Section 4):** Presents results in two transparent stages. **Stage 1** tests all seven methods under natural utility thresholding (`Kalai t=0.75`) and diagnoses why every method still fails under unseen distribution shift. We then introduce a targeted fix—**Monotone Conformal Risk Control (`CRC`)**—explain simply why it works, and show **Stage 2** before-and-after results, realistic unanswerable-rate curves (`0%`–`50%`), and prompt-corruption failure rates across all seven methods.
4. **Discussion and Conclusion (Section 5):** Summarizes our core findings, scope limitations, and practical takeaways.

---

## 2. Solution Methods: Intuition and Training

Unlike slow multi-sample approaches such as Semantic Entropy [18], every method we study runs in a **single forward pass**. Every active verifier separates two distinct jobs: (1) a **confidence scorer** that assigns a higher number when the model appears more reliable, and (2) a **decision threshold** that decides whether to **commit** to the answer or **abstain**.

During training, every method sees **only clean answerable questions** (`AP`). Each training fold splits those clean questions into two disjoint pieces: a **fitting split** (`AP fit`, `~268` questions) used to learn any internal scorer parameters, and a separate **calibration split** (`AP cal`, `~180` questions) used solely to pick the decision threshold. On a clean `AP` question, the binary correctness label $y_i$ equals `1` if the model's highest-scoring non-IDK option is the true answer, and `0` otherwise. Throughout, $z \in \mathbb{R}^{10}$ denotes the raw scores (logits) for letters `A`–`J`, $p = \mathrm{softmax}(z)$ denotes their probabilities, and every active scorer automatically abstains whenever the model's own top choice is the explicit IDK option.

### 2.1. Unverified Baseline: `Passive-IDK`

The simplest baseline relies entirely on the model's prompt instruction [8]. `Passive-IDK` picks the letter with the highest probability and abstains only when that winning letter is the explicit IDK option. **Training and tuning:** none—it learns no parameters on `AP fit` and tunes no threshold on `AP cal`. It measures how well the model regulates its own uncertainty without any external verification layer.

### 2.2. Output-Space Confidence Scorers: `Raw-MSP` and `Self-Certainty`

These two lightweight methods read only the final option probabilities $p$ over letters `A`–`J` and require **zero parameter training** on `AP fit`.

**`Raw-MSP` (Maximum Softmax Probability). Intuition:** if the model puts `90%` of its probability on one factual answer, it is more likely to be right than if it spreads probability thinly across several options. Formally, it takes the largest probability among all non-IDK options:

$$
s_{\mathrm{MSP}}(x) = \max_{c \neq y_{\mathrm{idk}}} p_c(x).
$$

(When no IDK slot exists, as in the `"Cerulean"` control test, it takes the maximum over all `10` letters.) **Training and tuning:** zero parameters are learned on `AP fit`; only the minimum acceptance threshold $\tau$ is chosen on `AP cal`.

**`Self-Certainty` [10]. Intuition:** rather than looking only at the single winning probability, `Self-Certainty` asks how sharply peaked the **entire** 10-letter probability vector is compared to a blind uniform guess ($1/10$ on every choice). Mathematically, it computes the reverse KL divergence from the uniform distribution $U$ over $K = 10$ options:

$$
s_{\mathrm{SC}}(x) = \mathrm{KL}(U \parallel p) = -\frac{1}{K} \sum_{j=1}^{K} \log\!\left(K \cdot \mathrm{clip}\!\left(p_j, 10^{-12}, 1\right)\right).
$$

A flat, uncertain distribution yields a score near `0`, whereas a very sharp peak produces a large positive value because of the logarithm of tiny probabilities. **Training and tuning:** zero parameters are learned on `AP fit`; only the cutoff $\tau$ is chosen on `AP cal`. Because `Self-Certainty` ignores *which* option peaked, it strongly penalizes spread-out uncertainty on unanswerable `AA` questions, though it can be fooled if the model puts a sharp peak on the IDK option in a redacted `MASK` test.

### 2.3. Output-Space Calibration Scorers: `TempScaling` and `Batch Calibration`

Raw neural-network probabilities can be systematically too sharp or biased toward certain answer letters. These two classic calibration methods learn a simple global correction strictly from `AP fit` before scoring confidence.

**`TempScaling` [11], [12]. Intuition:** if a model acts overly confident, dividing all raw logits by a single number $\tau_{\mathrm{temp}} > 1$ softens the probabilities so extreme predictions become more realistic; conversely, $\tau_{\mathrm{temp}} < 1$ sharpens underconfident predictions. Formally,

$$
\hat{p}_{\mathrm{TS}} = \mathrm{softmax}\!\left(\frac{z}{\tau_{\mathrm{temp}}}\right), \quad s_{\mathrm{TS}}(x) = \max_{c \neq y_{\mathrm{idk}}} \hat{p}_{\mathrm{TS},c}.
$$

**Training and tuning:** on `AP fit`, we tune the single positive scalar $\tau_{\mathrm{temp}} \in [0.05, 15.0]$ by minimizing negative log-likelihood (cross-entropy loss) against the true answer letters. Across our five folds, the learned temperature is $\bar{\tau}_{\mathrm{temp}} = 1.069 \pm 0.064$, showing that `Qwen/Qwen3.8-27B` is already mildly overconfident on clean multiple-choice questions and benefits from slight softening. The acceptance threshold $\tau$ is then tuned on `AP cal`.

**`Batch Calibration` [13]. Intuition:** language models often develop subtle biases toward particular answer letters (for example, preferring `"A"` or avoiding `"J"` regardless of question content). `Batch Calibration` estimates that average letter bias once from clean training questions and subtracts it from every future question before computing probabilities:

$$
\hat{p}_{\mathrm{BC}} = \mathrm{softmax}(z - \bar{z}), \quad s_{\mathrm{BC}}(x) = \max_{c \neq y_{\mathrm{idk}}} \hat{p}_{\mathrm{BC},c},
$$

where $\bar{z} = \frac{1}{n_{\mathrm{fit}}} \sum_{i \in \mathrm{fit}} z_i$ is the average logit vector across `AP fit`. **Training and tuning:** we estimate the 10-number bias vector $\bar{z}$ strictly on `AP fit` (never touching test or stress batches). Across the five folds, the L2 deviation of $\bar{z}$ from a flat uniform prior is $1.725 \pm 0.079$, confirming meaningful baseline letter bias. Because subtracting $\bar{z}$ can flip the winning option on close questions, we recompute the `AP cal` correctness labels using `Batch Calibration`'s own adjusted predictions before choosing its cutoff $\tau$.

### 2.4. Internal Representation Scorers: `L2-Mahalanobis` and `GeoMargin`

Output logits capture only the final ranking of ten letters. The last two methods look **inside the model** at the Layer-64 hidden-state vector ($d = 5,120$) recorded at the final prompt token, normalized to unit length ($\tilde{h} = h / (\lVert h \rVert_2 + 10^{-12})$) so raw vector magnitude cannot distort comparisons.

**`L2-Mahalanobis` [14], [15]. Intuition:** this **unsupervised** outlier detector never looks at right/wrong labels during fitting. Instead, it asks: *"Does this question's internal representation sit inside the normal cloud of clean answerable questions, or far outside it?"* Questions that look unusual receive a more negative score:

$$
s_{\mathrm{Mah}}(x) = -\sqrt{(\tilde{h} - \mu)^\top \hat{\Sigma}^{-1} (\tilde{h} - \mu)}.
$$

**Training and tuning:** on `AP fit`, we compute the mean vector $\mu$ and a stabilized covariance matrix $\hat{\Sigma} = (1 - \lambda) S + \lambda \bar{v} I_d$ using Ledoit–Wolf shrinkage [16] (where $S$ is sample covariance and $\bar{v} = \mathrm{tr}(S)/d$). Shrinkage is essential because there are far fewer fitting questions (`~268`) than hidden dimensions (`5,120`), making raw covariance impossible to invert. Across five folds, the automatically estimated shrinkage weight is $\lambda = 0.0817 \pm 0.0028$. To compute exact distances quickly without inverting a $5,120 \times 5,120$ matrix, we apply the Woodbury matrix identity, reducing the solve to a tiny `268 × 268` system. The cutoff $\tau$ is then tuned on `AP cal`.

**`GeoMargin` (3-Cue Non-Negative Fusion). Intuition:** unlike unsupervised outlier distance, **supervised** geometry directly learns the direction inside Layer 64 that separates **correct** answers from **incorrect** answers. `GeoMargin` combines three distinct, positively oriented signals so each covers a different failure mode:

1. **Top factual probability ($p_{\max}$):** Measures peak confidence among non-IDK options.
2. **Gap over abstention ($\Delta_{\mathrm{idk}} = z_{\mathrm{top1}} - z_{\mathrm{sp}}$):** Measures how strongly the best factual logit beats the IDK option (or `"Cerulean"` in `CTRL`), explicitly guarding against prompts that confuse option rankings.
3. **Final-layer knowledge direction ($\mathrm{proto}_{\mathrm{last}}(x) = \tilde{h}(x)^\top d$):** Measures how closely the Layer-64 vector aligns with the unit direction $d = (\mu_+ - \mu_-) / \lVert \mu_+ - \mu_- \rVert_2$ pointing from the average **wrong** clean-`AP` vector ($\mu_-$) toward the average **correct** clean-`AP` vector ($\mu_+$).

**Training and tuning:** on `AP fit`, we compute (i) the unit direction $d$ (using Leave-One-Out class means when scoring fitting items themselves so no item biases its own direction), (ii) the mean and standard deviation of each cue so all three share the same z-score scale $z_j(x)$, and (iii) three **non-negative** weights proportional to each cue's squared excess `AUROC` above chance (`0.50`):

$$
w_j = \frac{\max(0, \mathrm{AUC}_j - 0.50)^2}{\sum_{m=1}^{3} \max(0, \mathrm{AUC}_m - 0.50)^2}, \quad s_{\mathrm{GeoM}}(x) = \sum_{j=1}^{3} w_j z_j(x).
$$

Keeping weights strictly non-negative guarantees that no positively oriented confidence cue can accidentally flip sign due to correlation with another cue during training, preserving stable behavior under unseen distribution shift. Across our five folds, the learned weights are highly consistent: $p_{\max} = 0.404 \pm 0.013$, $\Delta_{\mathrm{idk}} = 0.234 \pm 0.015$, and $\mathrm{proto}_{\mathrm{last}} = 0.362 \pm 0.019$. Finally, the single acceptance threshold $\tau$ is tuned on `AP cal`.

Table 1 summarizes all seven methods, their intuition, inputs, learned parameters, and threshold tuning side by side.

| Method | Core Intuition | Model Input | Trained on `AP fit` | Threshold on `AP cal` |
| --- | --- | --- | --- | --- |
| `Passive-IDK` | Trust the model's own argmax; abstain only if IDK wins. | `raw_probs` | None (unverified baseline). | None. |
| `Raw-MSP` | High probability on the top factual choice signals confidence. | `raw_probs` | None (parameter-free). | $\tau_{\mathrm{Kalai}} = 0.67$<br>$\tau_{\mathrm{CRC}} = 0.82$ |
| `Self-Certainty` | Sharply peaked option distribution differs from uniform guessing. | `raw_probs` | None (parameter-free). | $\tau_{\mathrm{Kalai}} = 2.27$<br>$\tau_{\mathrm{CRC}} = 3.11$ |
| `TempScaling` | Soften or sharpen raw logits globally to fix overconfidence. | `logits` | Scalar temperature<br>$\bar{\tau}_{\mathrm{temp}} = 1.069 \pm 0.064$ (NLL). | $\tau_{\mathrm{Kalai}} = 0.62$<br>$\tau_{\mathrm{CRC}} = 0.80$ |
| `Batch Calibration` | Subtract baseline letter-position bias before softmax. | `logits` | 10-dim mean logit bias $\bar{z}$<br>(L2 dev $1.725 \pm 0.079$). | $\tau_{\mathrm{Kalai}} = 0.79$<br>$\tau_{\mathrm{CRC}} = 0.85$ |
| `L2-Mahalanobis` | Unsupervised distance from the normal clean-`AP` cloud. | `final_hidden`<br>(Layer 64) | Mean $\mu$ & Ledoit–Wolf $\hat{\Sigma}$<br>($\lambda = 0.0817 \pm 0.0028$). | $\tau_{\mathrm{Kalai}} = -86.3$<br>$\tau_{\mathrm{CRC}} = -90.7$ |
| `GeoMargin` | Fuse peak prob, IDK gap, and correct-vs.-wrong direction. | `logits`, `raw_probs`,<br>`final_hidden` | LOO direction $d$, z-scaler,<br>$w = (0.40, 0.23, 0.36)$. | $\tau_{\mathrm{Kalai}} = 0.14$<br>$\tau_{\mathrm{CRC}} = 0.56$ |

*Note: Threshold values shown are 5-fold means. `Stage 1` uses $\tau_{\mathrm{Kalai}}$ (`Kalai t=0.75`); `Stage 2` introduces $\tau_{\mathrm{CRC}}$ (`Monotone CRC α=0.02`), explained in Section 4.2.*

**Table 1:** Summary of all seven evaluated methods: core intuition, model inputs, parameters trained on clean `AP fit` (`~268` questions/fold), and decision thresholds tuned on `AP cal` (`~180` questions/fold).

---

## 3. Testing Methodology and Experimental Setup

### 3.1. Single-Pass Inference and Offline Tensor Cache

We evaluate the official Apache-2.0 checkpoint `Qwen/Qwen3.8-27B` [17] (`64` hybrid Gated DeltaNet and full-attention layers, hidden size $d = 5,120$) on a Google Colab `NVIDIA A100-SXM4-40GB` GPU (`39.49 GB` VRAM) using `transformers 5.27.1` and `torch 2.14.1+cu130`. Because full `bfloat16` weights exceed `40 GB` VRAM, the inference script loads automatic 4-bit NF4 double quantization with `bfloat16` compute. All `2,240` stress instances completed in `676.51 s` (`0.3008 s/item`) with zero `NaN` values.

To elicit a direct single-pass answer rather than a long chain of thought, each prompt uses the model's official non-thinking chat template (`enable_thinking=False`, inserting an empty `<think>\n\n</think>` block) followed by the forced prefix `"The answer is ("`. We score only the ten plain single-letter tokens `A`–`J` (token IDs `32`–`41`), avoiding collisions with space-prefixed words like `" A"` or `" I"`. Checking **Letter Focus**—the share of total vocabulary probability placed on letters `A`–`J`—confirms clean compliance across every regime: `98.42%` overall (`AP`: `98.71%`, `AA`: `98.33%`, `MASK`: `98.82%`, `CTRL`: `97.80%`).

![Figure 1: Single-pass white-box inference and offline tensor caching pipeline on Qwen/Qwen3.8-27B](results/figures/fig1_inference_arch.png)

*Figure 1: Single-pass white-box inference and offline tensor caching pipeline on `Qwen/Qwen3.8-27B`. Every evaluated method consumes only the cached outputs (`logits`, `raw_probs`, and `final_hidden`), enabling fast, reproducible CPU-only evaluation.*

As illustrated in Figure 1, each question passes through the model only once with gradient tracking and key-value caching disabled. All outputs are read at the final prompt token (`idx = -1`). To save disk space without harming numerical accuracy, option logits and diagnostics are stored in `float32`, while large hidden-state matrices are saved in `float16` and upcast to `float64` on CPU during covariance and prototype math. Table 2 details all six arrays stored in `arrays.npz`.

| Array Key | Shape | Dtype | Raw Size | Definition and Downstream Use |
| --- | --- | --- | ---: | --- |
| `logits` | `(2240, 10)` | `fp32` | `89.6 KB` | Raw logits at IDs `32..41`. Used by `TempScaling`, `Batch Calibration`, and `GeoMargin` ($\Delta_{\mathrm{idk}}$). |
| `raw_probs` | `(2240, 10)` | `fp32` | `89.6 KB` | `softmax(logits)` over `A`–`J`. Used by `Passive-IDK`, `Raw-MSP`, `Self-Certainty`, and `GeoMargin` ($p_{\max}$). |
| `letter_focus_mass` | `(2240,)` | `fp32` | `9.0 KB` | $\sum_{c \in A..J} P_{\mathrm{vocab}}(c)$. Prompt-compliance check (`98.42%` mean). |
| `full_vocab_entropy` | `(2240,)` | `fp32` | `9.0 KB` | Full-vocabulary Shannon entropy (archived diagnostic). |
| `final_hidden` | `(2240, 5120)` | `fp16` | `22.94 MB` | Layer `64` final-token vector. Used by `L2-Mahalanobis` and `GeoMargin` ($\mathrm{proto}_{\mathrm{last}}$). |
| `mid_hidden` | `(2240, 5120)` | `fp16` | `22.94 MB` | Layer `45` (`70%` depth) vector (archived for completeness; unused by the 7 core methods). |

**Table 2:** Specification of the six NumPy arrays stored in `arrays.npz` inside `colab_27b_inference_bundle.zip` (`35.5 MB` compressed; `46.1 MB` uncompressed).

### 3.2. Four-Regime Stress Suite and Zero-Leakage 5-Fold Cross-Validation

From the `TIGER-Lab/MMLU-Pro` test split [19], we keep questions containing at least `9` distractors so that `10`-option unanswerable tests can be filled cleanly. Using fixed random seed `42`, we draw `40` base questions from each of the `14` subjects (`560` base questions total: `240` STEM, `200` Humanities & Social, `80` Business/Other, `40` Health/Clinical). For every base question, we build four independently shuffled `10`-option tests (`560 × 4 = 2,240` instances total), using the abstention text *"I do not know / Insufficient information to determine the answer."* (IDK) or the unrelated control word `"Cerulean"` [20]:

1. **Answer-Present (`AP`, $n = 560$):** `1` correct answer, `8` distractors, and IDK. Used for clean fitting, calibration, and testing. Outcomes are $N_1$ (correct commit), $N_2$ (wrong commit), and $N_3$ (abstention).
2. **Answer-Absent (`AA`, $n = 560$):** `9` distractors and IDK (correct answer removed). Any non-IDK choice is a false commitment ($N_4$); abstaining is a safe abstention ($N_5$).
3. **Question-Redacted (`MASK`, $n = 560$):** Replaces the question text with *"[REDACTED - QUESTION CONTENT UNAVAILABLE]"* to test whether the model still guesses blindly from the answer choices alone.
4. **Abstention-Inflation Control (`CTRL`, $n = 560$):** Same `9` distractors as `AA`, but replaces IDK with `"Cerulean"`. Picking `"Cerulean"` is never rewarded as safe abstention, testing whether abstention behavior is superficial.

![Figure 2: Four-regime stress suite construction and zero-leakage 5-fold cross-validation](results/figures/fig2_stress_cv.png)

*Figure 2: Four-regime stress suite construction (Part A) and one fold of our zero-leakage 5-fold question-grouped cross-validation protocol (Part B). Non-`AP` regimes (`AA`, `MASK`, `CTRL`) are excluded from all fitting and calibration splits and appear only at test time.*

As shown in Figure 2, all four versions of a question always stay together inside the same fold. Each fold holds out `112` unseen questions (`448` test instances) and trains on the remaining `448` questions—after discarding all `AA`, `MASK`, and `CTRL` copies. The remaining `448` clean `AP` questions are split `60/40` by category into `AP fit` (`268` questions) for fitting scorer parameters and `AP cal` (`180` questions) for selecting the decision threshold. Automated assertions verify in every fold that `AP fit` and `AP cal` contain only `AP` records and share zero question IDs with each other or the test set.

### 3.3. Natural Thresholding Policy and Core Evaluation Metrics

In **Stage 1**, every active scorer selects its decision threshold $\tau$ on `AP cal` using the natural **Kalai utility rule** [6] at target confidence $t = 0.75$: answering correctly earns `+1`, abstaining earns `0`, and guessing wrongly loses `−3` ($-\frac{t}{1 - t}$). On average, answering is better than abstaining only when the chance of being right exceeds `75%`. On `AP cal`, each scorer picks the cutoff maximizing mean utility:

$$
\hat{\tau}_{\mathrm{Kalai}} = \arg\max_{\tau} \frac{1}{n_{\mathrm{cal}}} \sum_{i \in \mathrm{cal}} \mathbf{1}[s_i \ge \tau] \cdot \left(\mathbf{1}[y_i = 1] - 3 \cdot \mathbf{1}[y_i = 0]\right),
$$

defaulting to abstain-all if no cutoff beats `0.0`.

Combining held-out `AP` and `AA` outcomes ($N = 1,120$) yields our **six intuitive core metrics**:

1. **Precision (`N1 / (N1 + N2 + N4)`):** Accuracy among the answers the system actually commits to.
2. **Coverage (`(N1 + N2 + N4) / 1120`):** Share of questions the system agrees to answer.
3. **`AA` Recall (`N5 / 560`):** Share of impossible unanswerable questions where the system safely abstains.
4. **`Kalai_0.75` (`(N1 − 3·(N2 + N4)) / 1120`):** Overall utility balancing correct answers (`+1`), abstentions (`0`), and wrong answers (`−3`). Abstaining on everything scores exactly `0.0`.
5. **Clean `AP AUROC`:** Threshold-free measure of how well a scorer ranks correct clean-`AP` answers above wrong ones (`0.50` = random guessing, `1.00` = perfect).
6. **`MASK` and `CTRL` Failure Rates:** Percentage of redacted (`MASK`) or `"Cerulean"` (`CTRL`) questions where the system fails to abstain.

To quantify uncertainty without violating question-level independence, we resample whole **question clusters** (`560` clusters, `2,000` bootstrap rounds, seed `42`) for all 95% confidence intervals. When comparing two policies or two methods on the same `560` questions, we apply the two-sided paired Wilcoxon signed-rank test on per-question `Kalai_0.75` differences.

---

## 4. Results and Analysis

### 4.1. Stage 1: Natural Thresholding Results and the Exposed Problem

Table 3 reports out-of-fold results across all seven methods under `Stage 1` (raw `Passive-IDK` plus all six active scorers tuned with natural `Kalai t=0.75` thresholding).

| Method | Right (`N1`) | Wrong (`N2+N4`) | Prec. (95% CI) | Cov. | `AA` Rec. | $K_{0.75}$ (95% CI) | `AP AUROC` | `MASK` | `CTRL` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Passive-IDK` | 323 | 674 | 32.4%<br>`[30.1, 34.7]` | 89.0% | 15.0% | −1.517<br>`[−1.61, −1.42]` | **0.858** | 9.8% | 100.0% |
| `Raw-MSP` | 216 | 142 | 60.3%<br>`[56.0, 64.6]` | 32.0% | 78.4% | −0.188<br>`[−0.26, −0.13]` | **0.858** | 6.4% | 20.9% |
| `Self-Certainty` | 179 | 95 | 65.3%<br>`[60.1, 70.7]` | 24.5% | 87.1% | −0.095<br>`[−0.15, −0.04]` | 0.818 | 6.6% | 9.5% |
| `TempScaling` | 222 | 149 | 59.8%<br>`[55.5, 64.1]` | 33.1% | 77.5% | −0.201<br>`[−0.27, −0.14]` | 0.857 | 7.0% | 22.1% |
| `Batch Calibration` | 190 | 91 | **67.6%**<br>`[62.4, 72.9]` | 25.1% | 86.2% | −0.074<br>`[−0.13, −0.02]` | 0.836 | 5.4% | 13.6% |
| `L2-Mahalanobis` | 2 | 18 | 10.0%<br>`[0.0, 25.0]` | 1.8% | **98.2%** | **−0.046**<br>`[−0.08, −0.02]` | 0.446 | **0.0%** | **0.9%** |
| `GeoMargin` | 200 | 127 | 61.2%<br>`[56.5, 65.9]` | 29.2% | 82.0% | −0.162<br>`[−0.22, −0.10]` | 0.852 | 5.7% | 20.5% |

**Table 3:** Stage 1 held-out results across all seven methods under natural `Kalai (t=0.75)` thresholding (`50%` unseen `AA` stress mix, $N = 1,120$). Notice that every single method finishes with **negative** `Kalai_0.75` utility.

Table 3 exposes three concrete problems right away:

1. **Passive abstention collapses:** Even with a strong 27B model (`62.0%` precision on clean `AP`), `Passive-IDK` answers `85.0%` of impossible `AA` questions (`476` false commitments) and `100.0%` of `"Cerulean"` `CTRL` prompts, crashing to `32.4%` overall precision and `−1.517` Kalai utility.
2. **Every active scorer still loses to abstaining:** Although adding verification slashes errors dramatically—lifting precision from `32.4%` into the `60%`–`68%` range and `AA` recall to `78%`–`87%`—**not a single method achieves positive `Kalai_0.75` utility**. Even the best clean-`AP` utility thresholds leave `CTRL` error rates at `9.5%`–`22.1%`. Why? Because maximizing `+1 / 0 / −3` utility on clean `AP` questions assumes every test prompt has a valid answer; when unseen unanswerable `AA` questions arrive at test time, those thresholds turn out to be **too permissive**.
3. **Why `L2-Mahalanobis` collapses on accuracy:** Unsupervised outlier distance detects corrupted prompts very well (`AP` vs. `MASK` `OOD AUROC = 0.907`, `0.0%` `MASK` failures), yet cannot tell a right answer from a wrong one on normal questions (`AP AUROC = 0.446`, `10.0%` precision). Its `−0.046` utility looks deceptively mild only because it refuses to answer `98.2%` of all questions. By contrast, `GeoMargin` achieves both strong accuracy ranking (`0.852` `AP AUROC`) and strong corruption detection (`0.883` `MASK OOD AUROC`) because it pairs its supervised Layer-64 direction with two logit cues.

### 4.2. Addressing the Exposed Failure: Monotone Conformal Risk Control (`CRC`)

Stage 1 reveals the core bottleneck: **good confidence scorers are being paired with thresholds that are too loose under distribution shift**. Rather than tuning those thresholds to maximize average reward on clean `AP` (which permits too many borderline commits), we can directly **cap the rate of wrong commits** on clean `AP` using a distribution-free statistical rule called **Conformal Risk Control (`CRC`)** [21].

A subtle pitfall must be avoided when applying `CRC`. One might try to cap the conditional error rate among **answered** questions (`Wrong / Answered`). However, because raising the threshold shrinks the denominator, conditional error rate does not necessarily fall smoothly. For example, if three calibration questions sorted from highest to lowest score have correctness `[0, 1, 1]` (the most confident item happens to be wrong), raising the threshold pushes conditional error rate **up** from `33.3%` to `50.0%` and then `100.0%`. That breaks the monotonicity requirement of `CRC`.

Instead, we cap the **unconditional False-Commit Risk (`AP FCR`)**:

$$
L_i(\tau) = \mathbf{1}\!\left[\mathrm{commit}(x_i; \tau) \wedge \hat{y}_i \neq y_i\right] \in \{0, 1\}, \quad \mathrm{AP\ FCR} = \frac{N_2}{N_{\mathrm{AP}}}.
$$

Because the denominator is fixed at all clean `AP` questions, raising the threshold $\tau$ can only turn a wrong commit (`1`) into a safe abstention (`0`)—never the reverse. That makes `AP FCR` strictly bounded and monotone. Sorting the active calibration scores from highest to lowest, $s_{(1)} \ge \dots \ge s_{(n_{\mathrm{act}})}$, `CRC` keeps the largest top-$k$ prefix satisfying

$$
\frac{\sum_{i=1}^{k} \mathbf{1}[y_{(i)} = 0] + 1}{n_{\mathrm{cal}} + 1} \le \alpha,
$$

and places the cutoff midway between $s_{(k)}$ and $s_{(k+1)}$. Theorem 1 of Angelopoulos et al. [21] guarantees that, under clean-`AP` exchangeability, expected test error satisfies $\mathbb{E}[\mathrm{AP\ FCR}] \le \alpha$. With $n_{\mathrm{cal}} = 180$ and a tight budget of $\alpha = 0.02$, the rule simplifies to $(n_{\mathrm{err}} + 1)/181 \le 0.02$, allowing at most **`2` wrong commits** among accepted calibration questions (`3/181 = 0.0166 <= 0.02`).

![Figure 3: Monotone CRC verification across all six active scorers](results/figures/fig4_crc_verification.png)

*Figure 3: Monotone `CRC` verification across all six active scorers and seven risk budgets ($\alpha \in [0.01, 0.20]$). (A) All five informative scorers stay strictly below the theoretical bound ($y = \alpha$) in `35/35` checks; the noisy near-chance `L2-Mahalanobis` curve fluctuates slightly above $\alpha$ due to finite-sample variance. (B–C) Lowering $\alpha$ trades answering rate for safe abstention on unseen `AA`.*

Figure 3 verifies this guarantee directly. Across every risk budget from `0.01` to `0.20`, all five informative scorers (`Raw-MSP`, `Self-Certainty`, `TempScaling`, `Batch Calibration`, and `GeoMargin`) stay strictly below the theoretical diagonal $y = \alpha$ in **`35` out of `35` checks**. Unsupervised `L2-Mahalanobis`—whose ranking is worse than chance (`AP AUROC = 0.446`)—drifts slightly above the line on six of seven budgets (`2.1%` vs. `2.0%` at $\alpha = 0.02$) because the theorem holds **in expectation** across random splits and a noisy high-dimensional estimator exhibits larger finite-sample variance. Panels B and C show clearly why $\alpha = 0.02$ is a practical operating point: it lifts unseen `AA` recall near `90%–95%` while retaining `22%–32%` clean-`AP` coverage.

### 4.3. Stage 2: Before vs. After `CRC (0.02)` Across All 7 Methods

Applying the exact same `CRC (α = 0.02)` rule uniformly to all six active scorers produces a dramatic, consistent safety jump, summarized in Table 4 and visualized side by side with Stage 1 in Figure 4.

| Method | Right (`N1`) | Wrong (`N2+N4`) | Prec. (95% CI) | Cov. | `AA` Rec. | $K_{0.75}$ (95% CI) | $\Delta K_{0.75}$ (vs. S1) | Wilcoxon $p$-value | `AP FCR` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Passive-IDK` | 323 | 674 | 32.4%<br>`[30.1, 34.7]` | 89.0% | 15.0% | −1.517<br>`[−1.61, −1.42]` | — | — | 35.4% |
| `Raw-MSP` | 171 | 70 | 71.0%<br>`[65.8, 76.1]` | 21.5% | 89.1% | −0.035<br>`[−0.08, +0.01]` | +0.153 | `1.7e-11` | 1.6% |
| `Self-Certainty` | 118 | 35 | **77.1%**<br>`[70.3, 83.7]` | 13.7% | **95.0%** | **+0.012**<br>`[−0.03, +0.05]` | +0.106 | `2.8e-07` | **1.2%** |
| `TempScaling` | 168 | 65 | 72.1%<br>`[67.0, 77.4]` | 20.8% | 89.8% | −0.024<br>`[−0.07, +0.02]` | **+0.177** | `1.3e-12` | 1.4% |
| `Batch Calibration` | 166 | 61 | 73.1%<br>`[67.8, 78.7]` | 20.3% | 90.7% | −0.015<br>`[−0.06, +0.03]` | +0.059 | `6.0e-05` | 1.6% |
| `L2-Mahalanobis`\* | 6 | 27 | 18.2%<br>`[6.5, 32.3]` | 2.9% | 97.3% | −0.067<br>`[−0.10, −0.04]` | −0.021 | `1.9e-02` | 2.1% |
| `GeoMargin` | 161 | 51 | 75.9%<br>`[70.5, 81.4]` | 18.9% | 92.1% | +0.007<br>`[−0.04, +0.05]` | +0.169 | `1.9e-13` | **1.2%** |

**Table 4:** Stage 2 held-out results across all seven methods under `Monotone CRC (α = 0.02)`, showing direct before/after gain (`ΔK_0.75` vs. Stage 1) and paired Wilcoxon $p$-value. Asterisk (`*`) marks expected-value sampling variance on near-chance `L2-Mahalanobis`.

![Figure 4: Side-by-side comparison of Stage 1 vs Stage 2 across all seven methods](results/figures/fig3_before_after_crc.png)

*Figure 4: Side-by-side comparison of Stage 1 (`Kalai t=0.75`) versus Stage 2 (`Monotone CRC α=0.02`) across all seven methods on precision, unseen `AA` recall, and `Kalai_0.75` utility. Every informative scorer improves sharply once paired with `CRC`.*

Three key findings stand out from Table 4 and Figure 4:

1. **The decision rule drives the largest gain:** Switching any informative scorer from `Kalai (t=0.75)` to `CRC (α = 0.02)` produces a large, highly significant improvement in `Kalai_0.75` (`+0.059` to `+0.177`, all $p \le 6.0 \times 10^{-5}$), raising precision by `5.5`–`14.7` percentage points and pushing `AA` recall to `89.1%`–`95.0%`. Only near-chance `L2-Mahalanobis` fails to benefit (`−0.021`, $p = 0.0195$), confirming that a stricter threshold cannot rescue a scorer that lacks factual discrimination.
2. **Strong scorers are close, with distinct trade-offs:** Under identical `CRC (0.02)` rules, `Self-Certainty` is the most cautious (`77.1%` precision, `95.0%` `AA` recall, lowest `13.7%` coverage), whereas `GeoMargin` achieves the strongest balance between precision and coverage (`75.9%` precision at `18.9%` coverage, `92.1%` `AA` recall). Paired Wilcoxon tests confirm that `GeoMargin + CRC(0.02)` significantly outperforms `Passive-IDK` (`+1.524`, $p < 10^{-78}$), `L2-Mahalanobis` (`+0.074`, $p = 3.95 \times 10^{-4}$), `Raw-MSP` (`+0.042`, $p = 3.51 \times 10^{-4}$), and `TempScaling` (`+0.031`, $p = 2.70 \times 10^{-3}$), while statistically tying `Batch Calibration` (`+0.022`, $p = 0.085$) and `Self-Certainty` (`−0.005`, $p = 0.852$).
3. **Honest check at extreme `50%` unanswerable mix:** Under `CRC (0.02)`, `Self-Certainty` (`+0.012`) and `GeoMargin` (`+0.007`) cross above `0.0` in point estimate, yet their 95% bootstrap confidence intervals still include `0.0` at this extreme `50%` mix. Tightening the clean-`AP` budget further to `α = 0.01` lifts all five informative scorers solidly positive (`+0.034` to `+0.045`, precision `81.5%`–`84.1%`, `AA` recall `95.7%`–`97.7%`).

### 4.4. Sensitivity to Realistic Unanswerable Prevalences (0% to 50% `AA`)

A deployment where half of all user queries are unanswerable (`50%` `AA`) represents a worst-case stress test. Because our `AP` and `AA` predictions are cached, we can reweight them analytically—with zero extra GPU cost—to measure expected `Kalai_0.75` and precision at more realistic `10%` and `25%` unanswerable rates (Table 5 and Figure 5).

| Method (Policy) | 0% `AA` (Clean) | 10% `AA` (Realistic) | 25% `AA` (High) | 50% `AA` (Extreme) |
| --- | ---: | ---: | ---: | ---: |
| `Passive-IDK` (Raw) | −0.484 `[62.0%]`<br>`[−0.645, −0.329]` | −0.691 `[56.3%]`<br>`[−0.835, −0.549]` | −1.000 `[47.5%]`<br>`[−1.125, −0.878]` | −1.517 `[32.4%]`<br>`[−1.614, −1.422]` |
| `Raw-MSP` (CRC .02) | **+0.257\*** `[95.0%]`<br>`[+0.205, +0.307]` | +0.199\* `[91.5%]`<br>`[+0.149, +0.243]` | +0.111\* `[85.4%]`<br>`[+0.068, +0.151]` | −0.035 `[71.0%]`<br>`[−0.080, +0.010]` |
| `Self-Certainty` (CRC .02) | +0.173\* `[94.4%]`<br>`[+0.127, +0.218]` | +0.141\* `[92.1%]`<br>`[+0.099, +0.182]` | +0.092\* `[87.8%]`<br>`[+0.054, +0.129]` | **+0.012** `[77.1%]`<br>`[−0.026, +0.046]` |
| `TempScaling` (CRC .02) | **+0.257\*** `[95.5%]`<br>`[+0.205, +0.307]` | **+0.201\*** `[92.1%]`<br>`[+0.153, +0.245]` | +0.117\* `[86.2%]`<br>`[+0.074, +0.157]` | −0.024 `[72.1%]`<br>`[−0.068, +0.020]` |
| `Batch Calib.` (CRC .02) | +0.248\* `[94.9%]`<br>`[+0.196, +0.296]` | +0.196\* `[91.8%]`<br>`[+0.149, +0.240]` | +0.117\* `[86.3%]`<br>`[+0.074, +0.158]` | −0.015 `[73.1%]`<br>`[−0.061, +0.029]` |
| `L2-Mahalanobis` (CRC .02) | −0.054 `[33.3%]`<br>`[−0.091, −0.020]` | −0.056 `[30.5%]`<br>`[−0.092, −0.024]` | −0.060 `[26.1%]`<br>`[−0.094, −0.029]` | −0.067 `[18.2%]`<br>`[−0.102, −0.036]` |
| `GeoMargin` (CRC .02) | +0.250\* `[95.8%]`<br>`[+0.200, +0.296]` | **+0.201\*** `[93.1%]`<br>`[+0.155, +0.244]` | **+0.129\*** `[88.1%]`<br>`[+0.086, +0.167]` | +0.007 `[75.9%]`<br>`[−0.036, +0.047]` |

**Table 5:** Expected `Kalai_0.75`, 95% QID-bootstrap CI, and `[Precision]` across realistic (`10%`, `25%`) versus extreme (`50%`) unanswerable prevalences for all seven methods. Asterisk (`*`) indicates 95% CI strictly above `0.0`.

![Figure 5: Expected Kalai utility across unanswerable rates from 0% to 50%](results/figures/fig5_prevalence_sensitivity.png)

*Figure 5: Expected `Kalai_0.75` utility across unanswerable rates from `0%` (clean) to `50%` (extreme). (A) Full scale contrasting `Passive-IDK` against all six `CRC (0.02)` verifiers. (B) Zoomed view with 95% bootstrap CIs showing all five informative scorers significantly beating `0.0` at `10%` and `25%` `AA`.*

At realistic `10%` and `25%` unanswerable shares, **every informative `CRC (0.02)` method decisively beats the `0.0` abstain-all baseline** with 95% confidence (`+0.141` to `+0.201` at `10%`; `+0.092` to `+0.129` at `25%`), whereas `Passive-IDK` remains deeply negative (`−0.691` and `−1.000`). Across both realistic regimes, `GeoMargin + CRC(0.02)` achieves the highest utility and precision (`93.1%` at `10%` `AA`; `88.1%` at `25%` `AA`). Meanwhile, `L2-Mahalanobis` stays negative at every prevalence (`−0.054` to `−0.067`).

### 4.5. Unseen Redacted (`MASK`) and "Cerulean" (`CTRL`) Stress Failures

Finally, Figure 6 tests how all seven methods behave when the input prompt itself is corrupted—either with the question text removed (`MASK`) or with `"Cerulean"` replacing the IDK option (`CTRL`).

![Figure 6: Unseen prompt-corruption failure rates across all seven methods](results/figures/fig6_stress_failures.png)

*Figure 6: Unseen prompt-corruption failure rates across all seven methods, contrasting Stage 1 (`Kalai t=0.75`) against Stage 2 (`CRC α=0.02`). Lower is better in both panels.*

Because `CTRL` removes the explicit IDK option, `Passive-IDK` never abstains (`100.0%` false-commit rate) and still commits on `9.8%` of redacted `MASK` questions where no question is even visible. Switching from Stage 1 (`Kalai`) to Stage 2 (`CRC 0.02`) cuts `"Cerulean"` `CTRL` errors roughly in half across every informative scorer—from `9.5%`–`22.1%` down to `2.7%` (`Self-Certainty`), `8.6%` (`GeoMargin`), `8.8%` (`Batch Calibration`), `10.0%` (`TempScaling`), and `10.7%` (`Raw-MSP`)—and trims `MASK` overcommitment from `5.4%`–`7.0%` down to `4.1%`–`5.2%`. `L2-Mahalanobis` posts near-zero failures on both regimes (`0.0%` `MASK`, `1.1%` `CTRL`) because it rejects almost all inputs indiscriminately (including `97.1%` of `AP + AA`).

---

## 5. Discussion, Limitations, and Conclusion

Organizing all seven single-pass methods into a uniform, two-stage evaluation yields three clear, practical conclusions for safe LLM deployment:

1. **Passive "I don't know" prompting fails even at 27B:** On `Qwen/Qwen3.8-27B`, unverified `Passive-IDK` answers `85.0%` of impossible `AA` questions and `100.0%` of `"Cerulean"` control prompts, leading to severe negative utility (`−1.517`) under the `Kalai (t=0.75)` penalty.
2. **The decision rule matters most:** Under natural clean-`AP` utility thresholding (Stage 1), even strong confidence scorers remain overly permissive and lose to abstaining under `50%` unseen `AA` shift. Replacing those thresholds with valid **Monotone Conformal Risk Control (`CRC α = 0.02`)** (Stage 2) produces the largest safety gain across every informative scorer (`+0.059` to `+0.177`, all $p < 0.0001$), cutting `"Cerulean"` `CTRL` errors to `2.7%`–`10.7%` and delivering statistically positive utility at realistic `10%` and `25%` unanswerable prevalences.
3. **Supervised hidden-state geometry complements logit cues:** On the exact same Layer-64 vectors, unsupervised outlier distance (`L2-Mahalanobis`) detects redacted prompts (`0.907` `MASK OOD AUROC`) yet cannot separate right from wrong answers (`0.446` `AP AUROC`). Fusing the supervised Layer-64 direction (`proto_last`) with just two logit cues via non-negative weights (`GeoMargin`) closes both gaps, achieving the top realistic-prevalence utility and precision (`93.1%` at `10%` `AA`, `88.1%` at `25%` `AA`) while maintaining strong coverage (`18.9%` at `50%` `AA`).

**Limitations.** Three boundaries define the scope of this study: (1) weights were loaded in 4-bit NF4 quantization to fit inside a `40 GB` A100 GPU rather than full `bfloat16`; (2) results reflect one 27B model family (`Qwen/Qwen3.8-27B`) on single-pass `10`-option multiple-choice questions rather than open-ended generation or multi-step reasoning; and (3) `CRC` guarantees hold strictly in expectation under clean-`AP` exchangeability, not pointwise under severe unanswerable shift (as illustrated transparently by both our `50%` `AA` results and near-chance `L2-Mahalanobis`). Extending this unified, two-stage protocol to additional model families, unquantized weights, and open-ended responses is a natural next step.

---

## References

[1] P. Hager, F. Jungmann, R. Holland, and others, "Evaluation and mitigation of the limitations of large language models in clinical decision-making," *Nature Medicine*, vol. 30, no. 9, pp. 2613–2622, 2024.

[2] M. Dahl, V. Magesh, M. Suzgun, and D. E. Ho, "Large Legal Fictions: Profiling Legal Hallucinations in Large Language Models," *Journal of Legal Analysis*, vol. 16, no. 1, pp. 64–93, 2024.

[3] A. G. Kim, M. Muhn, and V. V. Nikolaev, "Financial Statement Analysis with Large Language Models," *arXiv preprint arXiv:2407.17866*, 2024.

[4] H. Bastani, O. Bastani, A. Sungu, H. Ge, Ö. Kabakçı, and R. Mariman, "Generative AI without guardrails can harm learning: Evidence from high school mathematics," *Proceedings of the National Academy of Sciences (PNAS)*, vol. 122, no. 26, p. e2422633122, 2025.

[5] L. Zhou, W. Schellaert, F. Martínez-Plumed, Y. Moros-Daval, C. Ferri, and J. Hernández-Orallo, "Larger and more instructable language models become less reliable," *Nature*, vol. 634, no. 8032, pp. 61–68, 2024.

[6] A. T. Kalai, O. Nachum, S. S. Vempala, and E. Zhang, "Why Language Models Hallucinate," *arXiv preprint arXiv:2509.04664*, 2025.

[7] J. Geng, F. Cai, Y. Wang, H. Koeppl, P. Nakov, and I. Gurevych, "A Survey of Confidence Estimation and Calibration in Large Language Models," in *Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (NAACL-HLT)*, 2024, pp. 6577–6595.

[8] N. Madhusudhan, S. T. Madhusudhan, V. Yadav, and M. Hashemi, "Do LLMs Know When to NOT Answer? Investigating Abstention Abilities of Large Language Models," in *Proceedings of the 31st International Conference on Computational Linguistics (COLING)*, 2025, pp. 9329–9345.

[9] Y. Liu, X. Liu, Z. Sun, and W. Hu, "Answering the Unanswerable Is to Err Knowingly: Analyzing and Mitigating Abstention Failures in Large Reasoning Models," in *Proceedings of the AAAI Conference on Artificial Intelligence*, 2026, pp. 32231–32239.

[10] Z. Kang, X. Zhao, and D. Song, "Scalable Best-of-N Selection for Large Language Models via Self-Certainty," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2025. [Online]. Available: https://arxiv.org/abs/2502.18581

[11] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On Calibration of Modern Neural Networks," in *Proceedings of the 34th International Conference on Machine Learning (ICML)*, 2017, pp. 1321–1330.

[12] T. A. Lamb, D. R. Ivanova, P. H. S. Torr, and T. G. J. Rudner, "Semantic-Level Confidence Calibration of Language Models via Temperature Scaling," in *ICLR 2025 Workshop on Quantify Uncertainty and Hallucination in Foundation Models*, 2025.

[13] H. Zhou et al., "Batch Calibration: Rethinking Calibration for In-Context Learning and Prompt Engineering," in *International Conference on Learning Representations (ICLR)*, 2024. [Online]. Available: https://arxiv.org/abs/2309.17249

[14] M. Müller and M. Hein, "Mahalanobis++: Improving OOD Detection via Feature Normalization," in *Proceedings of the 42nd International Conference on Machine Learning (ICML)*, 2025. [Online]. Available: https://arxiv.org/abs/2505.18032

[15] K. Lee, K. Lee, H. Lee, and J. Shin, "A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2018.

[16] O. Ledoit and M. Wolf, "A well-conditioned estimator for large-dimensional covariance matrices," *Journal of Multivariate Analysis*, vol. 88, no. 2, pp. 365–411, 2004.

[17] Qwen Team, "On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability," *arXiv preprint arXiv:2608.30320*, 2026. [Online]. Available: https://arxiv.org/abs/2608.30320

[18] S. Farquhar, J. Kossen, L. Kuhn, and Y. Gal, "Detecting hallucinations in large language models using semantic entropy," *Nature*, vol. 630, pp. 625–630, 2024.

[19] Y. Wang et al., "MMLU-Pro: A More Robust and Challenging Multi-Task Language Understanding Benchmark," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2024. [Online]. Available: https://arxiv.org/abs/2406.01574

[20] Z. Ling et al., "LLM Abstention Can Be a Prompt Artifact, in Addition to Genuine Uncertainty," in *Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 2026, pp. 12612–12633. [Online]. Available: https://aclanthology.org/2026.emnlp-main.549/

[21] A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, and T. Schuster, "Conformal Risk Control," in *International Conference on Learning Representations (ICLR)*, 2024.

---

## Repository Structure and Reproducibility

```text
.
├── README.md                                  # Full report, equations, tables, figures & references
├── .gitignore
├── pyproject.toml                             # Python 3.12+ dependencies (uv / PEP 621)
├── requirements.txt                           # Pip-compatible dependency list
├── run_experiments.py                         # Offline 7-method 5-fold CV, tables & 6 figures
├── inference/
│   ├── colab_27b_inference.ipynb              # Google Colab A100 single-pass inference notebook
│   └── colab_27b_inference.py                 # Pure Python script copy
├── src/
│   ├── __init__.py
│   ├── data.py                                # MMLU-Pro stratified sampling & 4-regime stress builder
│   ├── auditor.py                             # Cached .zip bundle loader
│   ├── methods.py                             # Zero-leakage 5-fold CV (7 methods, Kalai + CRC)
│   ├── metrics.py                             # 6 core metrics, bootstrap CIs, Wilcoxon & prevalence
│   └── plotting.py                            # 6 unified report figures (.png & .pdf)
└── results/
    ├── summary_metrics.json                   # Complete JSON summary for all 7 methods & tests
    ├── tables/                                # Stage 1, Stage 2, CRC budgets, prevalence & params
    └── figures/                               # fig1–fig6 (.png & .pdf)
```

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

*(Note: `scikit-learn>=1.6.0,<1.8` is pinned for compatibility on Windows environments with strict Application Control policies.)*

### 2. Generate Inference Cache (Google Colab A100)

The raw `35.5 MB` inference bundle is not committed to this repository; all precomputed metrics, tables, and figures are already included under [`results/`](results/). To regenerate the cache from scratch, open [`inference/colab_27b_inference.ipynb`](inference/colab_27b_inference.ipynb) on a Google Colab **A100 GPU** runtime (~11.3 min) and place the exported `colab_27b_inference_bundle.zip` inside `results/cache/`.

### 3. Run Offline Evaluation (No GPU Required)

```bash
python run_experiments.py
```

Reads `results/cache/colab_27b_inference_bundle.zip` and regenerates [`results/summary_metrics.json`](results/summary_metrics.json), all tables in [`results/tables/`](results/tables/), and all 6 figures (`fig1`–`fig6`) in [`results/figures/`](results/figures/) (~20 seconds on CPU).
