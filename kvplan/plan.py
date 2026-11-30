"""Capacity math."""
from dataclasses import dataclass, asdict
from typing import Optional

from .presets import DTYPES, GPU, Model

GB = 1e9


@dataclass
class Plan:
    model: str
    gpu: str
    tp: int
    weights_gb_per_gpu: float
    kv_bytes_per_token: float
    kv_gb_per_seq: float
    usable_gb_per_gpu: float
    kv_budget_gb_per_gpu: float
    max_concurrent_seqs: int
    max_tokens_in_cache: int
    fits: bool
    decode_tok_s_single: float
    decode_tok_s_batch: float

    def to_dict(self):
        return asdict(self)


def plan(model: Model, gpu: GPU, *, context: int = 8192, tp: int = 1,
         weight_dtype: str = "bf16", kv_dtype: str = "bf16",
         mem_util: float = 0.90, overhead_gb: float = 2.0,
         batch: Optional[int] = None) -> Plan:
    """Estimate memory and bandwidth-bound decode throughput.

    * Weights are sharded evenly over ``tp`` GPUs (tensor parallel).
    * KV cache is sharded over ``tp`` too (heads split across ranks).
    * ``overhead_gb`` covers activations, CUDA graphs and allocator slack.
    * Decode is modelled as memory-bandwidth bound: every step streams the
      *active* weights plus the KV cache of every sequence in the batch.
    """
    if tp < 1:
        raise ValueError("tp must be >= 1")
    wb, kb = DTYPES[weight_dtype], DTYPES[kv_dtype]
    weights_total = model.params_b * 1e9 * wb
    weights_gpu = weights_total / tp
    kv_tok = model.kv_elems_per_token() * kb
    kv_seq = kv_tok * context
    usable = gpu.mem_gb * GB * mem_util
    budget_gpu = usable - weights_gpu - overhead_gb * GB
    budget_total = max(0.0, budget_gpu) * tp
    max_seqs = int(budget_total // kv_seq) if kv_seq else 0
    max_tokens = int(budget_total // kv_tok) if kv_tok else 0
    fits = budget_gpu > 0 and max_seqs >= 1

    bw = gpu.bw_tbs * 1e12 * tp
    active_bytes = model.active * 1e9 * wb
    # single stream at half-full context on average
    single = bw / (active_bytes + kv_seq / 2) if fits else 0.0
    b = batch if batch is not None else max_seqs
    b = max(0, min(b, max_seqs))
    batched = (b * bw / (active_bytes + b * kv_seq / 2)) if fits and b else 0.0

    return Plan(model.name, gpu.name, tp, round(weights_gpu / GB, 2), kv_tok,
                round(kv_seq / GB, 3), round(usable / GB, 2),
                round(max(0.0, budget_gpu) / GB, 2), max_seqs, max_tokens, fits,
                round(single, 1), round(batched, 1))


def min_gpus(model: Model, gpu: GPU, *, seqs: int, context: int, **kw) -> Optional[int]:
    """Smallest power-of-two TP degree that serves ``seqs`` concurrent sequences."""
    tp = 1
    while tp <= 64:
        if plan(model, gpu, context=context, tp=tp, **kw).max_concurrent_seqs >= seqs:
            return tp
        tp *= 2
    return None
