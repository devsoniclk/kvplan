"""Model architectures and accelerators.

Model numbers come from the public config.json of each checkpoint. GPU
figures are vendor spec-sheet HBM capacity (GB) and bandwidth (TB/s).
"""
from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class Model:
    name: str
    params_b: float            # total parameters, billions
    layers: int
    kv_heads: int = 0          # GQA/MHA key-value heads
    head_dim: int = 0
    mla_dim: int = 0           # MLA: kv_lora_rank + qk_rope_head_dim (cached latent per layer)
    active_params_b: Optional[float] = None   # MoE: params touched per token
    max_context: int = 131072

    def kv_elems_per_token(self) -> int:
        if self.mla_dim:
            return self.layers * self.mla_dim
        return 2 * self.layers * self.kv_heads * self.head_dim

    @property
    def active(self) -> float:
        return self.active_params_b or self.params_b


@dataclass(frozen=True)
class GPU:
    name: str
    mem_gb: float
    bw_tbs: float


MODELS: Dict[str, Model] = {m.name: m for m in [
    Model("llama-3.1-8b", 8.03, 32, 8, 128),
    Model("llama-3.1-70b", 70.6, 80, 8, 128),
    Model("llama-3.1-405b", 405.8, 126, 8, 128),
    Model("mistral-7b", 7.24, 32, 8, 128, max_context=32768),
    Model("qwen2.5-7b", 7.62, 28, 4, 128),
    Model("qwen2.5-72b", 72.7, 80, 8, 128),
    Model("deepseek-v3", 671.0, 61, mla_dim=512 + 64, active_params_b=37.0, max_context=163840),
]}

GPUS: Dict[str, GPU] = {g.name: g for g in [
    GPU("rtx4090", 24, 1.008),
    GPU("l40s", 48, 0.864),
    GPU("a100-80g", 80, 2.039),
    GPU("h100", 80, 3.35),
    GPU("h200", 141, 4.8),
    GPU("b200", 180, 8.0),
    GPU("mi300x", 192, 5.3),
]}

# bytes per element
DTYPES: Dict[str, float] = {
    "fp32": 4, "bf16": 2, "fp16": 2, "fp8": 1, "int8": 1, "int4": 0.5, "fp4": 0.5,
}
