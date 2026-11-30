import argparse
import json
import sys

from .plan import min_gpus, plan
from .presets import DTYPES, GPUS, MODELS, Model


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="kvplan", description="LLM inference capacity planner.")
    p.add_argument("model", nargs="?", help="preset name (see --list)")
    p.add_argument("--gpu", default="h100", choices=sorted(GPUS))
    p.add_argument("--tp", type=int, default=1, help="tensor-parallel GPUs")
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--weights", default="bf16", choices=sorted(DTYPES))
    p.add_argument("--kv", default="bf16", choices=sorted(DTYPES))
    p.add_argument("--mem-util", type=float, default=0.90)
    p.add_argument("--target-seqs", type=int, help="find the minimum GPUs for this concurrency")
    p.add_argument("--custom", help='JSON model, e.g. {"name":"x","params_b":3,"layers":28,"kv_heads":8,"head_dim":128}')
    p.add_argument("--json", action="store_true")
    p.add_argument("--list", action="store_true")
    a = p.parse_args(argv)

    if a.list:
        print("models:", ", ".join(MODELS)); print("gpus:  ", ", ".join(GPUS))
        return 0
    if a.custom:
        model = Model(**json.loads(a.custom))
    elif a.model in MODELS:
        model = MODELS[a.model]
    else:
        p.error("give a preset model name or --custom (try --list)")
    gpu = GPUS[a.gpu]
    kw = dict(weight_dtype=a.weights, kv_dtype=a.kv, mem_util=a.mem_util)
    if a.target_seqs:
        n = min_gpus(model, gpu, seqs=a.target_seqs, context=a.context, **kw)
        print(f"{model.name}: need {n} x {gpu.name} for {a.target_seqs} seqs @ {a.context} ctx"
              if n else "does not fit within 64 GPUs")
        return 0 if n else 1
    r = plan(model, gpu, context=a.context, tp=a.tp, **kw)
    if a.json:
        print(json.dumps(r.to_dict(), indent=2)); return 0
    print(f"{r.model} on {r.tp} x {r.gpu}  (weights {a.weights}, kv {a.kv}, ctx {a.context})")
    print(f"  weights / GPU        {r.weights_gb_per_gpu:>10} GB")
    print(f"  KV per token         {r.kv_bytes_per_token / 1024:>10.1f} KiB")
    print(f"  KV per sequence      {r.kv_gb_per_seq:>10} GB")
    print(f"  KV budget / GPU      {r.kv_budget_gb_per_gpu:>10} GB")
    print(f"  max concurrent seqs  {r.max_concurrent_seqs:>10}")
    print(f"  tokens in cache      {r.max_tokens_in_cache:>10,}")
    if r.fits:
        print(f"  decode, 1 stream    ~{r.decode_tok_s_single:>9} tok/s")
        print(f"  decode, full batch  ~{r.decode_tok_s_batch:>9} tok/s (aggregate)")
    else:
        print("  DOES NOT FIT: raise --tp, quantize (--weights fp8/int4) or cut --context")
    return 0 if r.fits else 1


if __name__ == "__main__":
    sys.exit(main())
