"""
Theoretical energy accounting for ANN and spiking neural networks.

Energy model follows Horowitz (2014), 45nm CMOS:
    - AC (accumulate) per active spike-driven addition: 0.9 pJ
    - MAC (multiply-accumulate) per dense floating-point op: 4.6 pJ

In spike-driven layers, binary spike inputs {0, 1} turn matrix products into
additions (ACs) triggered only on active spikes:
    Active ACs = firing_rate * total_synaptic_ops

Note on proposed TGSA: S_K^T @ S_V sums binary spikes into integer matrix KV,
and S_Q @ KV adds those integer KV entries whenever S_Q fires. Both are priced
at e_ac_pj (ideal integer-accumulate hardware model; no floating-point MACs).
"""

from typing import Dict


class EnergyMeter:
    def __init__(self, e_mac_pj: float = 4.6, e_ac_pj: float = 0.9):
        self.e_mac_pj = e_mac_pj
        self.e_ac_pj = e_ac_pj

    def calculate_sops(self, spikes, fan_out: int) -> int:
        """Total active synaptic operations = number of spikes * fan-out."""
        return int(spikes.sum().item()) * fan_out

    def estimate_energy_pj(self, sops: int, flops: int) -> float:
        """Theoretical energy in picojoules."""
        return sops * self.e_ac_pj + flops * self.e_mac_pj

    def estimate_attention_block(
        self,
        attn_type: str,
        dim: int,
        num_heads: int,
        N: int,
        T: int = 4,
        B: int = 1,
        firing_rate: float = 1.0,
    ) -> Dict[str, float]:
        """Single source of truth for per-block attention ops and energy."""
        head_dim = dim // num_heads
        proj_ops = T * B * N * (4 * dim * dim)

        if attn_type in ("vanilla", "standard_vit", "softmax"):
            projection_macs = proj_ops
            projection_acs = 0
            attention_macs = T * B * num_heads * (2 * N * N * head_dim)
            attention_acs = 0
        elif attn_type in ("ssa", "spikformer"):
            projection_macs = 0
            projection_acs = int(proj_ops * firing_rate)
            # S_Q @ S_K^T is binary spike accumulation; Attn @ S_V uses float attn map.
            attention_acs = int(T * B * num_heads * (N * N * head_dim) * firing_rate)
            attention_macs = T * B * num_heads * (N * N * head_dim)
        elif attn_type in ("linear", "associative"):
            projection_macs = 0
            projection_acs = int(proj_ops * firing_rate)
            # Linear control uses float K^T V and Q(KV) without intermediate spiking.
            attention_macs = T * B * num_heads * (2 * N * (head_dim ** 2))
            attention_acs = 0
        elif attn_type in ("proposed", "tgsa"):
            projection_macs = 0
            projection_acs = int(proj_ops * firing_rate)
            # S_K^T @ S_V + S_Q @ KV: triggered only on active spikes (integer ACs).
            attention_macs = 0
            attention_acs = int(T * B * num_heads * (2 * N * (head_dim ** 2)) * firing_rate)
        else:
            raise ValueError(f"Unknown attn_type '{attn_type}'.")

        total_macs = projection_macs + attention_macs
        total_acs = projection_acs + attention_acs
        energy_pj = self.estimate_energy_pj(sops=total_acs, flops=total_macs)
        return {
            "projection_macs": projection_macs,
            "projection_acs": projection_acs,
            "attention_macs": attention_macs,
            "attention_acs": attention_acs,
            "macs": total_macs,
            "acs": total_acs,
            "estimated_energy_pj": energy_pj,
        }

    def estimate_model_energy(
        self,
        attn_type: str,
        img_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        num_classes: int = 10,
        embed_dim: int = 64,
        depth: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        T: int = 4,
        B: int = 1,
        firing_rate: float = 1.0,
        use_conv_stem: bool = False,
    ) -> Dict[str, float]:
        """Full-model MACs, ACs, and energy in pJ/uJ using the shared per-block formula."""
        is_ann = attn_type in ("vanilla", "standard_vit", "softmax")
        N = (img_size // patch_size) ** 2
        if use_conv_stem and patch_size == 4:
            stem_dim = embed_dim // 2
            h1 = img_size // 2
            h2 = img_size // 4
            # Conv1 runs once on continuous RGB pixels (dense MACs).
            patch_macs = B * h1 * h1 * (9 * in_channels * stem_dim)
            stem2_ops = T * B * h2 * h2 * (9 * stem_dim * embed_dim)
            if is_ann:
                patch_macs += stem2_ops
                stem_acs = 0
            else:
                # Conv2 receives binary spikes from stem_lif (pure ACs).
                stem_acs = int(stem2_ops * firing_rate)
        else:
            patch_macs = B * N * (patch_size * patch_size * in_channels * embed_dim)
            stem_acs = 0
        hidden_dim = int(embed_dim * mlp_ratio)
        mlp_ops_per_block = T * B * N * (2 * embed_dim * hidden_dim)
        classifier_macs = B * embed_dim * num_classes

        block = self.estimate_attention_block(
            attn_type=attn_type,
            dim=embed_dim,
            num_heads=num_heads,
            N=N,
            T=T,
            B=B,
            firing_rate=firing_rate,
        )

        if is_ann:
            mlp_macs = depth * mlp_ops_per_block
            mlp_acs = 0
        else:
            mlp_macs = 0
            mlp_acs = int(depth * mlp_ops_per_block * firing_rate)

        total_macs = patch_macs + depth * block["macs"] + mlp_macs + classifier_macs
        total_acs = stem_acs + depth * block["acs"] + mlp_acs
        energy_pj = self.estimate_energy_pj(sops=total_acs, flops=total_macs)
        return {
            "total_macs": total_macs,
            "total_acs": total_acs,
            "energy_pj": energy_pj,
            "energy_uj": energy_pj / 1e6,
        }
