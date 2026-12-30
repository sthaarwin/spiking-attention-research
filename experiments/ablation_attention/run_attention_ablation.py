"""
Automated Attention Mechanism Ablation Runner:
Compares:
1. Standard ANN Vision Transformer (Dense Floating-Point Reference)
2. Spikformer SSA (Primary SNN Baseline)
3. Linear Spike Attention (Negative Control)
4. Proposed Multiplication-Free Threshold-Gated Linear Spiking Attention

Produces:
- Side-by-side comparison table (CSV, JSON, Markdown)
- Figure 3 (Training & Validation Curves)
- Figure 6 (Operation Breakdown)
- Accuracy vs. Energy Pareto Tradeoff Plot
"""

import argparse
import csv
import json
import os
import subprocess
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, REPO_ROOT)

from utils.energy_meter import EnergyMeter
from utils.visualize import (
    plot_accuracy_comparison,
    plot_loss_comparison,
    plot_accuracy_energy_pareto,
)


CIFAR10_MODELS = [
    {"name": "Standard_ViT", "attn_type": "standard_vit", "config": os.path.join(REPO_ROOT, "configs/vit_standard.yaml")},
    {"name": "Spikformer_SSA", "attn_type": "ssa", "config": os.path.join(REPO_ROOT, "configs/cifar10_baseline.yaml")},
    {"name": "Linear_Attention", "attn_type": "linear", "config": os.path.join(REPO_ROOT, "configs/cifar10_baseline.yaml")},
    {"name": "Proposed_Method", "attn_type": "proposed", "config": os.path.join(REPO_ROOT, "configs/cifar10_proposed.yaml")},
]

CIFAR100_MODELS = [
    {"name": "Standard_ViT", "attn_type": "standard_vit", "config": os.path.join(REPO_ROOT, "configs/cifar100_standard_vit.yaml")},
    {"name": "Spikformer_SSA", "attn_type": "ssa", "config": os.path.join(REPO_ROOT, "configs/cifar100_ssa.yaml")},
    {"name": "Linear_Attention", "attn_type": "linear", "config": os.path.join(REPO_ROOT, "configs/cifar100_linear.yaml")},
    {"name": "Proposed_Method", "attn_type": "proposed", "config": os.path.join(REPO_ROOT, "configs/cifar100_proposed.yaml")},
]


def parse_args():
    parser = argparse.ArgumentParser(description="Run Attention Mechanism Ablation")
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "cifar100"], help="Dataset name")
    parser.add_argument("--epochs", type=int, default=50, help="Epochs per model")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--synthetic", action="store_true", help="Run fast synthetic smoke test")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.output_dir is None:
        args.output_dir = "results/ablation_attention_cifar100" if args.dataset == "cifar100" else "results/ablation_attention"
    os.makedirs(args.output_dir, exist_ok=True)
    meter = EnergyMeter()

    models = CIFAR100_MODELS if args.dataset == "cifar100" else CIFAR10_MODELS
    num_classes = 100 if args.dataset == "cifar100" else 10

    all_histories = {}
    summary_rows = []
    pareto_data = {}

    print("=" * 80)
    print(f"STARTING ATTENTION MECHANISM ABLATION EXPERIMENT ({args.dataset.upper()})")
    print("=" * 80)

    for spec in models:
        name = spec["name"]
        attn_type = spec["attn_type"]
        config_path = spec["config"]

        model_out = os.path.join(args.output_dir, name)
        cmd = [
            sys.executable,
            os.path.join(REPO_ROOT, "train.py"),
            "--config", config_path,
            "--attn_type", attn_type,
            "--dataset", args.dataset,
            "--epochs", str(args.epochs),
            "--batch_size", str(args.batch_size),
            "--output_dir", model_out,
        ]
        if args.synthetic:
            cmd.append("--synthetic")

        print(f"\n>>> Running training for {name} ({attn_type})...")
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)

        # Load metrics and saved run config (never hardcode model dimensions)
        metrics_file = os.path.join(model_out, "train_metrics.json")
        with open(metrics_file, "r") as f:
            data = json.load(f)

        meta_file = os.path.join(model_out, "run_metadata.json")
        with open(meta_file, "r") as f:
            model_cfg = json.load(f)["config"]["model"]

        best_acc = data["best_val_acc"]
        all_histories[name] = data["history"]

        firing_rate = 0.0
        if "firing_stats" in data["history"][-1]:
            firing_rate = data["history"][-1]["firing_stats"].get("mean_firing_rate", 0.0)

        t_eff = 1 if attn_type == "standard_vit" else model_cfg.get("T", 4)
        energy_info = meter.estimate_model_energy(
            attn_type=attn_type,
            img_size=model_cfg.get("img_size", 32),
            patch_size=model_cfg.get("patch_size", 4),
            in_channels=model_cfg.get("in_channels", 3),
            num_classes=model_cfg.get("num_classes", num_classes),
            embed_dim=model_cfg.get("embed_dim", 64),
            depth=model_cfg.get("depth", 2),
            num_heads=model_cfg.get("num_heads", 4),
            mlp_ratio=model_cfg.get("mlp_ratio", 4.0),
            T=t_eff,
            B=1,
            firing_rate=firing_rate,
            use_conv_stem=model_cfg.get("use_conv_stem", False),
        )
        total_macs = energy_info["total_macs"]
        total_acs = energy_info["total_acs"]
        energy_uj = energy_info["energy_uj"]

        summary_rows.append({
            "Model": name,
            "Type": "ANN (Dense)" if attn_type == "standard_vit" else "SNN (Spiking)",
            "Top-1 Acc (%)": round(best_acc * 100, 2),
            "Total MACs": total_macs,
            "Total ACs": total_acs,
            "Firing Rate": round(firing_rate, 4) if attn_type != "standard_vit" else "N/A",
            "Energy (uJ/sample)": round(energy_uj, 2),
        })

        pareto_data[name] = {
            "top1_acc": best_acc,
            "energy_uj": energy_uj,
        }

    # Save summary table CSV and JSON
    csv_path = os.path.join(args.output_dir, "comparison_table.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    json_path = os.path.join(args.output_dir, "comparison_table.json")
    with open(json_path, "w") as f:
        json.dump(summary_rows, f, indent=2)

    # Generate Figures
    fig_dir = os.path.join(args.output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    fig3_path = os.path.join(fig_dir, "figure3_accuracy_comparison.png")
    plot_accuracy_comparison(all_histories, output_path=fig3_path)

    loss_path = os.path.join(fig_dir, "loss_comparison.png")
    plot_loss_comparison(all_histories, output_path=loss_path)

    dataset_label = args.dataset.upper().replace("CIFAR", "CIFAR-")
    pareto_path = os.path.join(fig_dir, "pareto_accuracy_energy.png")
    plot_accuracy_energy_pareto(pareto_data, output_path=pareto_path, dataset_name=dataset_label)

    # Also save to main results/figures with dataset prefix if non-default
    if args.dataset != "cifar10":
        os.makedirs("results/figures", exist_ok=True)
        plot_accuracy_comparison(all_histories, output_path=f"results/figures/figure3_accuracy_{args.dataset}.png")
        plot_loss_comparison(all_histories, output_path=f"results/figures/loss_comparison_{args.dataset}.png")
        plot_accuracy_energy_pareto(
            pareto_data,
            output_path=f"results/figures/pareto_accuracy_energy_{args.dataset}.png",
            dataset_name=dataset_label,
        )

    print("\n" + "=" * 90)
    print("                      ATTENTION ABLATION SUMMARY TABLE")
    print("=" * 90)
    print(f"{'Model':<20} | {'Type':<14} | {'Top-1 Acc':<10} | {'MACs':<12} | {'ACs':<10} | {'Energy (uJ)':<12}")
    print("-" * 90)
    for r in summary_rows:
        print(f"{r['Model']:<20} | {r['Type']:<14} | {r['Top-1 Acc (%)']:<9.2f}% | {r['Total MACs']:<12,d} | {r['Total ACs']:<10,d} | {r['Energy (uJ/sample)']:<12.2f}")
    print("=" * 90)
    print(f"Results saved to {args.output_dir}")
    print(f"Plots generated: {fig3_path}, {loss_path}, {pareto_path}")


if __name__ == "__main__":
    main()
