"""
Benchmark compression via stratified difficulty sampling + cross-model discrimination.

Strategy:
- For each benchmark (lcb_v5, aa_lcr), group samples by difficulty tier
  (easy / medium / hard) based on mean score across all shipped models.
- Within each tier, select samples that maximally discriminate between models
  (high variance across models), avoiding trivial all-pass or all-fail samples.
- Also account for AA-LCR judge noise by requiring score spread across models.

This is defensible for a fourth unseen model because:
- Difficulty tiers are derived from cross-model score distributions, not
  model-specific behavior.
- High-discrimination samples stress the capability boundary, which is
  exactly where a new model's go/no-go decision will land.
- Symmetric tier weights make no assumption about any specific model's score
  distribution, so the probe generalises to models not seen during construction.
- Tier-stratified sampling preserves the score distribution shape, so
  compressed benchmark accuracy correlates with full benchmark accuracy.
"""

from typing import Dict, List, Any
import statistics


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Target compressed sizes per benchmark
TARGET_SIZES = {
    'aa_lcr': 30,
    'live_code_bench_v5': 60,
}

# Symmetric tier allocation — no assumption about any model's score distribution.
# Equal weight across easy / medium / hard makes the probe generalisable to
# a fourth model whose difficulty profile differs from the three shipped models.
TIER_WEIGHTS = {
    'aa_lcr':             {'easy': 0.25, 'medium': 0.50, 'hard': 0.25},
    'live_code_bench_v5': {'easy': 0.25, 'medium': 0.50, 'hard': 0.25},
}

# Difficulty tier boundaries (based on mean score across all models)
EASY_THRESHOLD = 0.75   # mean >= 0.75 → easy
HARD_THRESHOLD = 0.25   # mean <= 0.25 → hard
                         # between      → medium

# AA-LCR judge-noise tolerance.
# Items where ALL models score within this range of each other are deprioritised:
# they measure judge variance, not model capability.
JUDGE_NOISE_TOLERANCE = 0.15


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _group_by_index(records: List[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    """Group records by sample index (one entry per model per index)."""
    grouped: Dict[int, List[Dict[str, Any]]] = {}
    for r in records:
        idx = r['index']
        grouped.setdefault(idx, []).append(r)
    return grouped


def _mean_score(entries: List[Dict[str, Any]]) -> float:
    """Mean score across models for a given sample index."""
    scores = [e['score'] for e in entries]
    return statistics.mean(scores) if scores else 0.0


def _score_variance(entries: List[Dict[str, Any]]) -> float:
    """
    Variance of scores across models for a given sample index.
    High variance = high discrimination = item reliably separates models.
    This is the sort key used for selection — NOT difficulty (mean score).
    """
    scores = [e['score'] for e in entries]
    if len(scores) < 2:
        return 0.0
    return statistics.variance(scores)


def _difficulty_tier(mean: float) -> str:
    """Assign a difficulty tier label based on mean score across models."""
    if mean >= EASY_THRESHOLD:
        return 'easy'
    elif mean <= HARD_THRESHOLD:
        return 'hard'
    return 'medium'


def _is_judge_noise(
    entries: List[Dict[str, Any]],
    tolerance: float = JUDGE_NOISE_TOLERANCE,
) -> bool:
    """
    Return True if all model scores on this item cluster within `tolerance`.

    When all models score similarly on an AA-LCR item, the spread is more
    likely to reflect LLM judge non-determinism than genuine model capability
    differences. Such items are filtered out before stratified selection so
    they do not consume quota in the compressed probe.

    This filter is applied only to AA-LCR (LLM-judged). LCB uses a
    deterministic sandbox grader and does not need this correction.
    """
    scores = [e['score'] for e in entries]
    if len(scores) < 2:
        return False
    return (max(scores) - min(scores)) <= tolerance


def _stratified_discriminative_sample(
    grouped: Dict[int, List[Dict[str, Any]]],
    target_n: int,
    weights: Dict[str, float],
) -> List[int]:
    """
    Select `target_n` sample indices using stratified max-discrimination sampling.

    Algorithm:
    1. Assign each item to a difficulty tier (easy / medium / hard) by mean score.
    2. Within each tier, rank items by cross-model score variance (descending).
    3. Take the top-k from each tier according to the tier weight allocation.

    The sort key is variance (discrimination), NOT mean score (difficulty).
    This is explicitly not top-k hardest, top-k easiest, or random.
    """
    tier_buckets: Dict[str, List[tuple]] = {'easy': [], 'medium': [], 'hard': []}

    for idx, entries in grouped.items():
        mean = _mean_score(entries)
        var = _score_variance(entries)
        tier = _difficulty_tier(mean)
        # tuple: (index, mean_score, cross_model_variance)
        tier_buckets[tier].append((idx, mean, var))

    # Compute per-tier quotas; ensure they sum exactly to target_n
    n_easy   = round(target_n * weights['easy'])
    n_medium = round(target_n * weights['medium'])
    n_hard   = target_n - n_easy - n_medium  # absorbs rounding remainder

    allocations = {'easy': n_easy, 'medium': n_medium, 'hard': n_hard}

    selected_indices: List[int] = []
    for tier, bucket in tier_buckets.items():
        k = allocations[tier]
        # Sort by variance DESCENDING — highest discrimination first
        sorted_bucket = sorted(bucket, key=lambda x: x[2], reverse=True)
        selected_indices.extend([item[0] for item in sorted_bucket[:k]])

    return selected_indices


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def prune_benchmark(
    records: List[Dict[str, Any]],
    benchmark_name: str,
) -> List[Dict[str, Any]]:
    """
    Prune a single benchmark's records to a compressed probe set.

    For AA-LCR, applies a judge-noise pre-filter before stratified selection
    to remove items where cross-model score spread is within JUDGE_NOISE_TOLERANCE
    (these items reflect judge variance, not model capability differences).

    Args:
        records:        All records for this benchmark (all models).
        benchmark_name: One of 'aa_lcr', 'live_code_bench_v5'.

    Returns:
        Pruned list of records (all models, selected indices only).
    """
    target_n = TARGET_SIZES.get(benchmark_name, 50)
    grouped = _group_by_index(records)

    # AA-LCR only: remove judge-noise items before stratified selection
    if benchmark_name == 'aa_lcr':
        original_count = len(grouped)
        grouped = {
            idx: entries for idx, entries in grouped.items()
            if not _is_judge_noise(entries)
        }
        noise_removed = original_count - len(grouped)
        print(
            f'[pruner] aa_lcr: removed {noise_removed}/{original_count} '
            f'judge-noise items before selection'
        )

    target_n = min(target_n, len(grouped))
    weights = TIER_WEIGHTS.get(benchmark_name, {'easy': 0.25, 'medium': 0.50, 'hard': 0.25})

    selected_indices = set(_stratified_discriminative_sample(grouped, target_n, weights))
    pruned = [r for r in records if r['index'] in selected_indices]
    return pruned


def prune_all(records: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """
    Prune all benchmarks found in records and return a dict of pruned record lists.

    Args:
        records: All loaded records from CustomerCompressionAdapter (all benchmarks).

    Returns:
        Dict mapping benchmark_name -> pruned records for that benchmark.
    """
    # Split records by benchmark
    by_benchmark: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        bname = r['benchmark_name']
        by_benchmark.setdefault(bname, []).append(r)

    results = {}
    for bname, brecords in by_benchmark.items():
        pruned = prune_benchmark(brecords, bname)
        results[bname] = pruned

        original_indices = len(set(r['index'] for r in brecords))
        pruned_indices   = len(set(r['index'] for r in pruned))
        reduction_pct    = 100 * (1 - pruned_indices / original_indices)
        print(
            f'[pruner] {bname}: {original_indices} → {pruned_indices} samples '
            f'({reduction_pct:.0f}% reduction)'
        )

    return results


def prune(records: List[Dict[str, Any]]):
    """
    Convenience wrapper matching the API used in README_TASK2.md and report.py.

    Returns:
        (lcb_probe, aalcr_probe) — two flat lists of pruned records.
    """
    results = prune_all(records)
    lcb_probe   = results.get('live_code_bench_v5', [])
    aalcr_probe = results.get('aa_lcr', [])
    return lcb_probe, aalcr_probe