from pathlib import Path
import json
from typing import List, Dict, Any

from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter
from evalscope.api.dataset import Sample
from evalscope.api.registry import register_benchmark
from evalscope.constants import Tags


BENCHMARK_FILE_PREFIXES = {
    'aa_lcr': 'aa_lcr',
    'live_code_bench_v5': 'live_code_bench_v5',
}


def _extract_text_output(model_output: dict) -> str:
    """Pull the plain text reply out of the nested model_output structure."""
    try:
        for choice in model_output.get('choices', []):
            for block in choice.get('message', {}).get('content', []):
                if block.get('type') == 'text':
                    return block.get('text', '')
    except Exception:
        pass
    return ''


def _extract_score(sample_score: dict) -> float:
    """Return the main numeric score from a review row."""
    try:
        value = sample_score['score']['value']
        main_name = sample_score['score'].get('main_score_name')
        if main_name and main_name in value:
            return float(value[main_name])
        for v in value.values():
            return float(v)
    except Exception:
        pass
    return 0.0


def _load_benchmark(pred_path: Path, review_path: Path, benchmark_name: str, model: str) -> List[Dict[str, Any]]:
    """Load and join predictions + reviews for one (benchmark, model) file pair."""
    reviews: Dict[int, dict] = {}
    with open(review_path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            reviews[row['index']] = row

    records = []
    with open(pred_path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            pred = json.loads(line)
            idx = pred['index']
            review = reviews.get(idx, {})
            sample_score = review.get('sample_score', {})

            records.append({
                'index': idx,
                'benchmark_name': benchmark_name,
                'model': model,
                'prompt': pred.get('metadata', {}).get('question', '') if pred.get('metadata') else '',
                'data_source_urls': pred.get('metadata', {}).get('data_source_urls', []) if pred.get('metadata') else [],
                'model_output_text': _extract_text_output(pred.get('model_output', {})),
                'usage': pred.get('model_output', {}).get('usage', {}),
                'extracted_prediction': sample_score.get('score', {}).get('extracted_prediction', ''),
                'score': _extract_score(sample_score),
                'main_score_name': sample_score.get('score', {}).get('main_score_name', ''),
                'score_value': sample_score.get('score', {}).get('value', {}),
                '_raw_pred': pred,
                '_raw_review': review,
            })

    return records


@register_benchmark(
    BenchmarkMeta(
        name='customer_compression',
        pretty_name='Customer Compression',
        tags=[Tags.REASONING, Tags.LONG_CONTEXT],
        description='Compressed customer-facing benchmark over LCB v5 and AA-LCR using precomputed predictions and reviews.',
        dataset_id='local/customer_compression',
        metric_list=['compressed_signal'],
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        extra_params={
            'data_root': {
                'type': 'str',
                'description': 'Root directory containing Evals/Part 1 predictions and reviews',
                'value': None,
            },
        },
    )
)
class CustomerCompressionAdapter(DefaultDataAdapter):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.data_root = self.extra_params.get('data_root')

    @classmethod
    def from_data_root(cls, data_root: str):
        """Convenience constructor for local testing without full EvalScope config."""
        obj = cls.__new__(cls)
        obj.data_root = data_root
        return obj

    def load(self):
        data_root = getattr(self, 'data_root', None)
        assert data_root, '`data_root` must be set'

        part1 = Path(data_root) / 'Evals' / 'Part 1'
        pred_dir = part1 / 'predictions'
        review_dir = part1 / 'reviews'

        all_records: List[Dict[str, Any]] = []

        for pred_file in sorted(pred_dir.glob('*.jsonl')):
            stem = pred_file.stem
            parts = stem.split('__', 1)
            if len(parts) != 2:
                continue
            benchmark_name, model = parts[0], parts[1]

            review_file = review_dir / pred_file.name
            if not review_file.exists():
                print(f'[CustomerCompressionAdapter] WARNING: no review file for {pred_file.name}, skipping')
                continue

            records = _load_benchmark(pred_file, review_file, benchmark_name, model)
            all_records.extend(records)

        self._records = all_records
        return all_records

    def record_to_sample(self, record):
        return Sample(
            input=record.get('prompt', ''),
            target=str(record.get('score', '')),
            metadata=record,
            subset_key=record['benchmark_name'],
        )