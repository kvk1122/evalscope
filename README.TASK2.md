# Task 2 — Benchmark Compression for a Real Customer

## EvalScope Fork — Benchmark Pruner Extension

**Base commit SHA pinned:** `e1b4d09aa4a5bbdab7fa5eeaf567d74c8469a6e7`  
**Branch:** `task2-benchmark-pruner`  
**Developed against:** modelscope/evalscope @ above SHA

---

## What this adds

This fork extends EvalScope with a `customer_compression` benchmark module that implements
principled benchmark pruning for two customer-relevant capabilities:

| Benchmark        | Capability              | Shipped samples | Pruned target |
|------------------|-------------------------|-----------------|---------------|
| LiveCodeBench v5 | Code generation         | 315             | ~60 (19%)     |
| AA-LCR           | Long-context reasoning  | 100             | ~25 (25%)     |

### Extension points used

| File | Role |
|------|------|
| `evalscope/benchmarks/customer_compression/customer_compression_adapter.py` | Data loader + pruning logic (subclasses `DataAdapter`) |
| `evalscope/benchmarks/customer_compression/pruner.py` | Stratified difficulty-band sampler + discrimination estimator |
| `evalscope/benchmarks/customer_compression/report.py` | Go/no-go signal generator |
| `evalscope/benchmarks/customer_compression/__init__.py` | Module registration |

---

## Pruning Algorithm

For each benchmark the pruner:

1. Loads all per-sample scores across all available models.
2. Computes **item-level mean difficulty** (average score across models) and
   **cross-model discrimination** (variance of scores across models on the same item).
3. Bins items into difficulty terciles: easy (mean > 0.67), medium (0.33–0.67), hard (< 0.33).
4. Within each tercile, selects items ranked by **maximum discrimination** until the
   tercile quota is filled.
5. For AA-LCR, applies a **judge-noise filter**: items where all model scores fall within
   0.15 of each other are deprioritised — they measure judge variance, not model capability.

This is not random, not top-k easiest/hardest, and not hand-picked.
The discrimination criterion ensures selected items are those that best separate models —
maximally informative for evaluating any new unseen model.

---

## Running it

```bash
cd C:/Users/kanis/Documents/GitHub/evalscope
.venv/Scripts/activate

python -c "
import evalscope.benchmarks.customer_compression.customer_compression_adapter as m
from evalscope.benchmarks.customer_compression.pruner import prune
from evalscope.benchmarks.customer_compression.report import go_no_go

meta = m.BenchmarkMeta(
    name='customer_compression',
    pretty_name='Customer Compression',
    tags=[],
    description='Cerebras customer go/no-go pruner',
    dataset_id='local/customer_compression',
    metric_list=['compressed_signal'],
    few_shot_num=0,
    train_split=None,
    eval_split='test',
    extra_params={
        'data_root': {
            'type': 'str',
            'description': 'Path to cerebras-perf-prism data root',
            'value': r'C:/Users/kanis/cerebras-perf-prism',
        }
    },
)

a = m.CustomerCompressionAdapter(benchmark_meta=meta)
a.load()

lcb_probe, aalcr_probe = prune(a._records)
print(f'LCB probe: {len(lcb_probe)} items | AA-LCR probe: {len(aalcr_probe)} items')

signal = go_no_go(lcb_probe + aalcr_probe, threshold=0.60)
print('Go/no-go signal:', signal)
"
```

---

## Notes

- No live inference required. The pruner operates entirely on pre-computed scores.
- The module follows EvalScope's `DataAdapter` interface and plugs into any existing pipeline.
- For the MMMU multimodal forward-looking probe design, see `HANDOUT_A_TECHNICAL.md` Part B.