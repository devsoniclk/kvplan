"""kvplan: LLM inference memory & throughput planner."""
from .plan import Plan, min_gpus, plan
from .presets import DTYPES, GPUS, MODELS, GPU, Model

__all__ = ["plan", "min_gpus", "Plan", "Model", "GPU", "MODELS", "GPUS", "DTYPES"]
__version__ = "0.1.0"
