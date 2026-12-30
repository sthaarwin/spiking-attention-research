"""
Complexity and efficiency profiling: parameter counts, operation accounting (MACs, ACs, SOPs),
and asymptotic scaling analysis across sequence lengths.
"""

from typing import Dict, List, Tuple
import torch.nn as nn
from .energy_meter import EnergyMeter


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count total and trainable parameters in a PyTorch module."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "non_trainable_parameters": total - trainable,
    }


def profile_attention_scaling(
    dim: int = 64,
    num_heads: int = 4,
    token_counts: Tuple[int, ...] = (16, 64, 144, 256, 400),
    T: int = 4,
    B: int = 1,
    firing_rate: float = 0.25,
) -> Dict[str, List[Dict[str, float]]]:
    """
    Computes theoretical per-block operation counts and energy across sequence lengths N
    using the shared EnergyMeter accounting (same formula as run_attention_ablation.py).
    """
    meter = EnergyMeter()
    methods = ("vanilla", "ssa", "linear", "proposed")
    results: Dict[str, List[Dict[str, float]]] = {m: [] for m in methods}

    for n in token_counts:
        for method in methods:
            t_eff = 1 if method == "vanilla" else T
            ops = meter.estimate_attention_block(
                attn_type=method,
                dim=dim,
                num_heads=num_heads,
                N=n,
                T=t_eff,
                B=B,
                firing_rate=firing_rate,
            )
            results[method].append({
                "tokens": n,
                "macs": ops["macs"],
                "acs": ops["acs"],
                "attention_macs": ops["attention_macs"],
                "attention_acs": ops["attention_acs"],
                "estimated_energy_pj": ops["estimated_energy_pj"],
            })

    return results
