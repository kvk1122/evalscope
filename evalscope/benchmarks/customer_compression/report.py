"""
Go/no-go report for the customer compression benchmark.

Compares compressed subset signal vs full benchmark signal across models
and produces a customer-facing recommendation.
"""

from typing import Dict, List, Any
import statistics

# Customer thresholds for this prospect
# (code generation + long-context reasoning)
THRESHOLDS = {
    'live_code_bench_v5': 0.55,   # pass rate >= 55% → good enough
    'aa_lcr': 0.60,               # accuracy >= 60% → good enough
}


def _model_score(records: List[Dict[str, Any]], model: str) -> float:
    model_records = [r for r in records if r['model'] == model]
    if not model_records:
        return 0.0
    return statistics.mean(r['score'] for r in model_records)


def _all_models(records: List[Dict[str, Any]]) -> List[str]:
    return sorted(set(r['model'] for r in records))


def compute_signal(
    full_records: List[Dict[str, Any]],
    pruned_records: List[Dict[str, Any]],
    benchmark_name: str,
) -> Dict[str, Any]:
    models = _all_models(full_records)
    result = {
        'benchmark': benchmark_name,
        'threshold': THRESHOLDS.get(benchmark_name, 0.5),
        'full_n': len(set(r['index'] for r in full_records)),
        'pruned_n': len(set(r['index'] for r in pruned_records)),
        'models': {},
    }

    full_scores = []
    pruned_scores = []

    for model in models:
        full_score = _model_score(full_records, model)
        pruned_score = _model_score(pruned_records, model)
        threshold = result['threshold']

        full_go = full_score >= threshold
        pruned_go = pruned_score >= threshold
        agreement = full_go == pruned_go

        result['models'][model] = {
            'full_score': round(full_score, 4),
            'pruned_score': round(pruned_score, 4),
            'full_go_nogo': 'GO' if full_go else 'NO-GO',
            'pruned_go_nogo': 'GO' if pruned_go else 'NO-GO',
            'agreement': agreement,
        }

        full_scores.append(full_score)
        pruned_scores.append(pruned_score)

    if len(full_scores) >= 2:
        try:
            result['score_correlation'] = round(
                statistics.correlation(full_scores, pruned_scores), 4
            )
        except Exception:
            result['score_correlation'] = None
    else:
        result['score_correlation'] = None

    result['all_agreements_match'] = all(
        v['agreement'] for v in result['models'].values()
    )

    return result


def generate_report(
    full_records: List[Dict[str, Any]],
    pruned_by_benchmark: Dict[str, List[Dict[str, Any]]],
) -> None:
    by_benchmark: Dict[str, List[Dict[str, Any]]] = {}
    for r in full_records:
        by_benchmark.setdefault(r['benchmark_name'], []).append(r)

    print('\n' + '='*65)
    print('  CUSTOMER COMPRESSION — GO/NO-GO REPORT')
    print('='*65)

    for bname, full_b_records in by_benchmark.items():
        pruned_b_records = pruned_by_benchmark.get(bname, [])
        signal = compute_signal(full_b_records, pruned_b_records, bname)

        print(f'\nBenchmark : {bname}')
        print(f'Samples   : {signal["full_n"]} (full) → {signal["pruned_n"]} (compressed)')
        print(f'Threshold : {signal["threshold"]}')
        print(f'Correlation (full vs compressed scores): {signal["score_correlation"]}')
        print(f'All go/no-go decisions agree: {signal["all_agreements_match"]}')
        print()
        print(f'  {"Model":<30} {"Full":>8} {"Pruned":>8} {"Full":>8} {"Pruned":>8} {"Match":>6}')
        print(f'  {"":->30} {"Score":->8} {"Score":->8} {"":->8} {"":->8} {"":->6}')

        for model, stats in signal['models'].items():
            print(
                f'  {model:<30} '
                f'{stats["full_score"]:>8.4f} '
                f'{stats["pruned_score"]:>8.4f} '
                f'{stats["full_go_nogo"]:>8} '
                f'{stats["pruned_go_nogo"]:>8} '
                f'{"YES" if stats["agreement"] else "NO":>6}'
            )

    print('\n' + '='*65)
    print('  OVERALL CUSTOMER VERDICT')
    print('='*65)

    all_match = all(
        compute_signal(
            [r for r in full_records if r['benchmark_name'] == bname],
            pruned_by_benchmark.get(bname, []),
            bname,
        )['all_agreements_match']
        for bname in by_benchmark
    )

    if all_match:
        print('\n  Compressed benchmark preserves ALL go/no-go decisions.')
        print('  Safe to use compressed set for customer evaluation.\n')
    else:
        print('\n  WARNING: compressed benchmark disagrees on at least one decision.')
        print('  Review flagged models before using compressed set.\n')