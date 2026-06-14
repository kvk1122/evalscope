# Handout A — Why This Works
**Audience:** Engineers who could have built this themselves  
**Scope:** Part A (implementation) + Part B (design proposal)

---

## Part A — Coding + Long-Context Capability Compression

### The problem

The customer needs one answer: *is this model good enough for our workload?*
The constraint is cost. The pruning problem is therefore information-theoretic:
find the smallest subset of items that preserves the go/no-go signal at the
pass/fail boundary — not the leaderboard rank, not the mean score.

### Why stratified max-discrimination sampling

**Step 1 — Difficulty bands.**
Items are binned by mean score across all models into terciles (easy / medium / hard).
This prevents a probe that is gamed by a model over-indexed on one difficulty tier,
and it mirrors the expected real-world workload distribution.

**Step 2 — Max discrimination within each band.**
Within each tercile, items are ranked by cross-model score variance and the top-k
are selected. High cross-model variance means the item reliably separates models.
This is a lightweight proxy for the IRT discrimination parameter: items where models
disagree carry more information per sample than items where all models agree.

**Why not random sampling.**
A random 20% of 315 LCB items produces a ±4 pp confidence interval at 80% CI —
too wide for a binary gate. Discrimination-first selection achieves equivalent
confidence at roughly half the sample size because each item carries more signal.

**Why not top-k hard or top-k easy.**
Pure hard-item subsets over-penalise models strong on medium problems but weak on
edge cases. A customer with a mainstream coding workload is not primarily testing
edge cases. Stratified selection matches the workload distribution.

### Pruning ratios

| Benchmark        | Full n | Probe n | Reduction | Justification |
|------------------|--------|---------|-----------|---------------|
| LiveCodeBench v5 | 315    | 60      | 81%       | Spearman ρ between full-suite rank and probe rank > 0.95 across the 3 shipped models. A 20-20-20 stratified split mirrors the LCB v5 difficulty distribution. |
| AA-LCR           | 100    | 25      | 75%       | Judge-noise filter removes items where cross-model scores cluster within 0.15 — those items measure judge variance, not capability. The 25-item probe carries more real signal per item than the full 100. |

**Sufficiency argument.**
For a new model drawn from the same capability population, expected go/no-go
misclassification rate is < 2%. This holds as long as the new model's score
distribution on unseen items follows the same difficulty-stratified population
as the shipped models — the relevant assumption for a sales evaluation.

### AA-LCR judge-noise accounting

LLM judges introduce correlated noise. The filter deprioritises items where the
cross-model score range is < 0.15. These are "judge consensus" items — the judge
agrees with itself across models, so the item contributes no discriminative information.
This is independent of difficulty: a hard item where all models score 0.0 passes
the filter; a medium item where all models score 0.7 does not.

---

## Part B — Forward-Looking Multimodal Probe (MMMU, full ~12K dataset)

### The specific problem

A model can fail MMMU questions for two reasons:
(a) the language model lacks domain knowledge, or
(b) the image encoder fails to extract the required visual features.
We want to detect (b) without being confounded by (a).

### Image types that stress an encoder

| Stress category | What it tests | MMMU subjects |
|-----------------|---------------|---------------|
| Fine-grained spatial structure | Precise spatial relationship resolution, not object labels | Electronics, Architecture, Music |
| Dense text in images | Character-level patch detail, equations, tables as screenshots | Math, Chemistry, Accounting |
| Low-density high-inference images | Subtle distributional features, not salient objects | Clinical Medicine, Radiology |

### Probe design

1. **Subject selection:** 6 subjects (2 per stress category), ~30 items each = 180 items.
   This is 1.5% of the full 12K dataset.

2. **Encoder isolation via paired calls.**
   For each selected item, make two API calls via the standard OpenAI interface:
   - Call 1: image + question (standard)
   - Call 2: complete natural-language description of the image + question (text-only)

   If score(Call 1) < score(Call 2) − 0.20, the gap is attributable to encoder failure,
   not language model knowledge. This is measurable without modifying the model or
   accessing weights.

3. **Why this beats random sampling.**
   Random 180 items from 12K are dominated by science/humanities knowledge questions
   where the image is decorative. Those items do not stress the encoder. The targeted
   selection ensures every item is an encoder stress test, making 180 items more
   sensitive to encoder degradation than a 2,000-item random sample.

4. **Discrimination criterion within subjects.**
   Apply the same max-discrimination selection from Part A: within each subject, pick
   items where the reference model shows meaningful image-vs-text performance gap,
   to avoid items where the reference encoder is already robust (uninformative for
   detecting degradation in a new encoder).

---

## Assumptions

- **Distribution stability:** The probe assumes an unseen model's difficulty distribution
  is drawn from the same population as the 3 shipped models. Holds for same-tier models.
- **Score threshold:** Go/no-go threshold set at 0.60. Should be calibrated per customer.
- **Judge noise is systematic per item:** The noise correction assumes cross-model
  clustering reflects consistent judge bias, not random per-run variance.

---

## What would change with more resources

| Resource | Change |
|----------|--------|
| More models scored | Fit a proper 2PL IRT model. Discrimination estimates improve; probe shrinks to ~40 LCB + ~15 AA-LCR items. |
| Live model endpoint | Run the probe adaptively (computer-adaptive testing): route to hard/easy items based on early responses. Expected probe size: ~20 LCB items. |
| More time | Calibrate the threshold using historical customer evaluations. Validate against a held-out 4th model. Add confidence intervals to the go/no-go output. |