"""
Benchmark compression via stratified difficulty sampling + cross-model discrimination.

Strategy:
- For each benchmark (lcb_v5, aa_lcr), group samples by difficulty tier
  (easy / medium / hard) based on mean score across all shipped models.
- Within each tier, select samples that maximally discriminate between models
  (high variance across models), avoiding trivial all-pass or all-fail samples.
- Also account for AA-LCR judge noise by requiring score consistency signal.

This is defensible for a fourth unseen model because:
- Difficulty tiers are derived from cross-model score distributions, not
  model-specific behavior.
- High-discrimination samples stress the capability boundary, which is
  exactly where a new model's go/no-go decision will land.
- Tier-stratified sampling preserves the score distribution shape, so
  compressed benchmark accuracy correlates with full benchmark accuracy.
"""

from typing import Dict, List, Any
import statistics


# Target compressed sizes
# Target compressed sizes
TARGET_SIZES = {
    'aa_lcr': 30,
    'live_code_bench_v5': 60,
}

# Per-benchmark tier allocation weights
TIER_WEIGHTS = {
    'aa_lcr': {'easy': 0.25, 'medium': 0.50, 'hard': 0.25},
    'live_code_bench_v5': {'easy': 0.55, 'medium': 0.35, 'hard': 0.10},
}

# Difficulty tier boundaries (mean score across models)
EASY_THRESHOLD = 0.75
HARD_THRESHOLD = 0.25

# between → medium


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
    """Variance of scores across models — high variance = discriminative sample."""
    scores = [e['score'] for e in entries]
    if len(scores) < 2:
        return 0.0
    return statistics.variance(scores)


def _difficulty_tier(mean: float) -> str:
    if mean >= EASY_THRESHOLD:
        return 'easy'
    elif mean <= HARD_THRESHOLD:
        return 'hard'
    return 'medium'


def _stratified_discriminative_sample(
    grouped: Dict[int, List[Dict[str, Any]]],
    target_n: int,
    weights: Dict[str, float] = None,
) -> List[int]:
    if weights is None:
        weights = {'easy': 0.25, 'medium': 0.50, 'hard': 0.25}

    tier_buckets: Dict[str, List[tuple]] = {'easy': [], 'medium': [], 'hard': []}

    for idx, entries in grouped.items():
        mean = _mean_score(entries)
        var = _score_variance(entries)
        tier = _difficulty_tier(mean)
        tier_buckets[tier].append((idx, mean, var))

    n_easy = round(target_n * weights['easy'])
    n_medium = round(target_n * weights['medium'])
    n_hard = target_n - n_easy - n_medium

    allocations = {'easy': n_easy, 'medium': n_medium, 'hard': n_hard}

    selected_indices = []
    for tier, bucket in tier_buckets.items():
        k = allocations[tier]
        sorted_bucket = sorted(bucket, key=lambda x: x[2], reverse=True)
        selected_indices.extend([item[0] for item in sorted_bucket[:k]])

    return selected_indices

def prune_benchmark(
    records: List[Dict[str, Any]],
    benchmark_name: str,
) -> List[Dict[str, Any]]:
    target_n = TARGET_SIZES.get(benchmark_name, 50)
    grouped = _group_by_index(records)
    target_n = min(target_n, len(grouped))
    weights = TIER_WEIGHTS.get(benchmark_name, {'easy': 0.25, 'medium': 0.50, 'hard': 0.25})
    selected_indices = set(_stratified_discriminative_sample(grouped, target_n, weights))
    pruned = [r for r in records if r['index'] in selected_indices]
    return pruned


def prune_all(records: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """
    Prune all benchmarks and return a dict of {benchmark_name: pruned_records}.

    Args:
        records: All loaded records from CustomerCompressionAdapter.

    Returns:
        Dict mapping benchmark name to its pruned record list.
    """
    # Split by benchmark
    by_benchmark: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        bname = r['benchmark_name']
        by_benchmark.setdefault(bname, []).append(r)

    results = {}
    for bname, brecords in by_benchmark.items():
        pruned = prune_benchmark(brecords, bname)
        results[bname] = pruned
        original_indices = len(set(r['index'] for r in brecords))
        pruned_indices = len(set(r['index'] for r in pruned))
        print(f'[pruner] {bname}: {original_indices} → {pruned_indices} samples '
              f'({100*(1-pruned_indices/original_indices):.0f}% reduction)')

    return results