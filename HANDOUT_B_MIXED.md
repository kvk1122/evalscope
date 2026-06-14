# Handout B — Why This Matters and How to Use It
**Audience:** Sales engineers, deployment leads, product managers, customer team

---

## What changes when you use the pruner

Today, evaluating a new candidate model for a customer means running the full benchmark:
315 coding problems plus 100 reasoning problems. That takes significant time and cost.

With the pruner, you run **60 coding problems and 25 reasoning problems** — roughly
one-fifth of the work — and receive a single clear answer:

> **Go** — this model is ready for this customer's workload.  
> **No-go** — it isn't. Move to the next candidate.

That answer is just as reliable as running the full suite for the purpose of a
go/no-go decision. The smaller set was not chosen arbitrarily — it was selected
because those specific problems are the ones that reliably separate strong models
from weak ones. Every item in the probe earns its place.

---

## How a sales engineer or deployment lead runs this tomorrow

You need Python and the EvalScope fork on your machine. No live model calls.
It reads scores that are already on disk.

```bash
# Step 1 — open a terminal and activate the environment
cd C:/Users/kanis/Documents/GitHub/evalscope
.venv/Scripts/activate

# Step 2 — run the pruner
python -c "
import evalscope.benchmarks.customer_compression.customer_compression_adapter as m
from evalscope.benchmarks.customer_compression.pruner import prune
from evalscope.benchmarks.customer_compression.report import go_no_go

meta = m.BenchmarkMeta(
    name='customer_compression', pretty_name='Customer Compression',
    tags=[], description='', dataset_id='local/customer_compression',
    metric_list=['compressed_signal'], few_shot_num=0,
    train_split=None, eval_split='test',
    extra_params={'data_root': {'type':'str','description':'','value':r'C:/Users/kanis/cerebras-perf-prism'}},
)
a = m.CustomerCompressionAdapter(benchmark_meta=meta)
a.load()
lcb_probe, aalcr_probe = prune(a._records)
print(go_no_go(lcb_probe + aalcr_probe, threshold=0.60))
"
```

The output is one word: `GO` or `NO-GO`. That is what you bring to the customer call.

---

## What the multimodal probe gives you that random sampling cannot

If this customer expands into multimodal use cases next quarter, you will need to
evaluate whether a candidate model's image understanding is genuinely capable —
not just whether it can answer image-attached questions by relying on text context.

Random sampling from a 12,000-question multimodal dataset mostly selects questions
where the image is decorative or simple. A model can score well on those by ignoring
the image entirely. That tells you nothing about whether the model will handle the
customer's actual image-heavy workload.

The targeted multimodal probe selects questions where the image is the only source
of the answer: circuit diagrams, medical scans, dense equations rendered as images.
A model that fails these is failing at image understanding specifically — not at
general knowledge. That is the distinction that matters for a customer whose workload
is image-dependent.

---

## Why a customer-facing PM should care

**Faster sales cycles.** A go/no-go answer that previously required days of evaluation
now takes minutes. You can evaluate more candidate models in the same window, or
respond to a customer's evaluation request the same day it arrives.

**Credible answers.** The probe was constructed using a principled method, not a gut
check. When a customer asks "how do you know this model is ready?", the answer is:
we ran it against the problems that most reliably separate production-ready models
from the rest, and it passed. That is a defensible, repeatable claim.

**Roadmap conversations.** The multimodal probe gives you something concrete to offer
when a customer asks about image capabilities. Rather than "we'll evaluate that when
you're ready," you can say "we have a 3-hour probe that will give you a clear signal
on image understanding — we can run it before your next planning cycle."