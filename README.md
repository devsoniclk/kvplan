# kvplan

**How many GPUs do I need to serve this LLM, and how many users will fit?** `kvplan` answers that in one command.

Most "will it fit" calculators only count model weights. In production, the **KV cache** is what decides concurrency and cost: a single 128k-token Llama-3.1-70B conversation holds about 42 GB of KV cache. `kvplan` models:

- **Weights** for any dtype (bf16 / fp8 / int8 / int4 / fp4), sharded across tensor-parallel GPUs
- **KV cache** per token and per sequence, aware of the architecture: MHA, **GQA**, and DeepSeek's **MLA** latent cache, which is about 57× smaller than equivalent MHA
- **Max concurrent sequences** and total cached tokens, after a realistic `gpu_memory_utilization` and runtime overhead
- **Decode throughput**, estimated from memory bandwidth (single stream and full batch). For MoE models it uses *active* parameters.
- **Minimum GPU count** for a target concurrency

It has zero dependencies and is pure Python 3.9+. It ships with presets for Llama 3.1 (8B/70B/405B), Mistral 7B, Qwen 2.5, DeepSeek-V3 and the RTX 4090, L40S, A100, H100, H200, B200 and MI300X.

## Install

```bash
pip install git+https://github.com/devsoniclk/kvplan
```

## Examples

```console
$ kvplan llama-3.1-70b --gpu h100 --tp 4
llama-3.1-70b on 4 x h100  (weights bf16, kv bf16, ctx 8192)
  weights / GPU             35.3 GB
  KV per token             320.0 KiB
  KV per sequence           2.684 GB
  KV budget / GPU            34.7 GB
  max concurrent seqs          51
  ...

$ kvplan llama-3.1-405b --gpu h100 --weights fp8 --target-seqs 8
llama-3.1-405b: need 8 x h100 for 8 seqs @ 8192 ctx

$ kvplan --custom '{"name":"my-3b","params_b":3.2,"layers":28,"kv_heads":8,"head_dim":128}' --gpu rtx4090 --context 32768
```

Use `--json` for machine output and `--list` for the presets.

```python
from kvplan import plan, MODELS, GPUS
r = plan(MODELS["deepseek-v3"], GPUS["h200"], tp=8, weight_dtype="fp8", context=65536)
print(r.max_concurrent_seqs, r.decode_tok_s_batch)
```

## The formulas

```
KV bytes/token (MHA/GQA) = 2 · layers · kv_heads · head_dim · bytes(kv_dtype)
KV bytes/token (MLA)     = layers · (kv_lora_rank + rope_dim) · bytes(kv_dtype)
KV budget per GPU        = mem · util − weights/tp − overhead
decode tok/s (batch B)   ≈ B · bandwidth·tp / (active_weight_bytes + B · KV_seq/2)
```

Throughput is an upper bound from the roofline model. Real engines (vLLM, SGLang, TensorRT-LLM) typically reach 50–80% of it. Use the numbers for sizing and cost comparison, not as SLAs.

## Roadmap

- [ ] Prefill (compute-bound) time-to-first-token estimate
- [ ] Pipeline parallel and expert parallel for MoE
- [ ] Prefix caching / paged-attention block fragmentation
- [ ] $/1M tokens using cloud GPU prices
- [ ] Auto-import any Hugging Face `config.json`

## License

MIT

## Tests

```bash
python3 -m unittest discover -s tests
```
