"""
Unit tests for end-to-end training pipeline, datasets, reproducibility,
firing rate tracking, and model complexity utilities.
"""

import os
import tempfile
import unittest
import torch
import torch.nn as nn

from models.backbones import SpikingVisionTransformer
from utils.datasets import get_synthetic_loaders, get_cifar10_transforms
from utils.reproducibility import set_seed, get_device, save_run_metadata, get_environment_info
from utils.firing_rate import FiringRateTracker
from utils.complexity import count_parameters, profile_attention_scaling


class TestPipelineAndUtils(unittest.TestCase):
    def setUp(self):
        set_seed(42)
        self.device = torch.device("cpu")

    def test_reproducibility_seeding(self):
        set_seed(1234)
        a = torch.randn(5, 5)
        set_seed(1234)
        b = torch.randn(5, 5)
        self.assertTrue(torch.equal(a, b))

    def test_save_run_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"model": {"attn_type": "proposed"}}
            meta_path = save_run_metadata(tmpdir, config)
            self.assertTrue(os.path.exists(meta_path))

    def test_synthetic_loaders(self):
        train_loader, test_loader = get_synthetic_loaders(
            batch_size=8, num_train_samples=16, num_test_samples=8, num_classes=10
        )
        self.assertEqual(len(train_loader.dataset), 16)
        self.assertEqual(len(test_loader.dataset), 8)

        images, targets = next(iter(train_loader))
        self.assertEqual(images.shape, (8, 3, 32, 32))
        self.assertEqual(targets.shape, (8,))

    def test_cifar10_transforms(self):
        train_tf, test_tf = get_cifar10_transforms()
        self.assertIsNotNone(train_tf)
        self.assertIsNotNone(test_tf)

    def test_firing_rate_tracker(self):
        model = SpikingVisionTransformer(
            img_size=32, patch_size=4, embed_dim=32, depth=1, num_heads=2, T=2, attn_type="proposed"
        )
        tracker = FiringRateTracker(model)
        x = torch.randn(2, 3, 32, 32)
        _ = model(x)

        summary = tracker.summarize()
        self.assertIn("mean_firing_rate", summary)
        self.assertGreaterEqual(summary["mean_firing_rate"], 0.0)
        self.assertLessEqual(summary["mean_firing_rate"], 1.0)
        self.assertGreater(summary["num_spiking_layers"], 0)

        is_healthy, _ = tracker.check_health()
        self.assertIsInstance(is_healthy, bool)

    def test_complexity_and_scaling(self):
        model = SpikingVisionTransformer(
            img_size=32, patch_size=4, embed_dim=32, depth=1, num_heads=2, T=2
        )
        params = count_parameters(model)
        self.assertGreater(params["trainable_parameters"], 0)
        self.assertEqual(params["total_parameters"], params["trainable_parameters"])

        scaling = profile_attention_scaling(
            dim=32, num_heads=2, token_counts=(16, 32), T=2, B=1
        )
        self.assertIn("proposed", scaling)
        self.assertIn("ssa", scaling)
        self.assertIn("linear", scaling)
        self.assertIn("vanilla", scaling)

        # Proposed attention interaction must have 0 MACs
        for entry in scaling["proposed"]:
            self.assertEqual(entry["attention_macs"], 0)
            self.assertGreater(entry["attention_acs"], 0)

    def test_train_step_all_four_variants(self):
        """Verify that all 4 model variants train and backpropagate without error."""
        variants = ["proposed", "ssa", "linear", "vanilla"]
        x = torch.randn(2, 3, 32, 32)
        y = torch.tensor([1, 2], dtype=torch.long)
        criterion = nn.CrossEntropyLoss()

        for variant in variants:
            model = SpikingVisionTransformer(
                img_size=32,
                patch_size=4,
                embed_dim=32,
                depth=1,
                num_heads=2,
                T=2,
                attn_type=variant,
            )
            model.reset()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

            logits = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            self.assertFalse(torch.isnan(loss))
            self.assertGreater(loss.item(), 0.0)

    def test_audit_regressions(self):
        """Covers audit fixes: CLI adaptive default, non-negative fixed threshold,
        multi-batch firing-rate tracking, ViT mlp_ratio ops, unified energy,
        and missing checkpoint error."""
        import sys
        from unittest.mock import patch
        from models.neurons import AdaptiveThresholdLIFNode
        from models.backbones import StandardVisionTransformer
        from utils.energy_meter import EnergyMeter
        import train
        import evaluate

        # 1. CLI --attn_type ssa must default adaptive=False (proposed=True)
        with patch.object(sys, "argv", ["train.py", "--attn_type", "ssa"]):
            self.assertFalse(train.load_config(train.parse_args())["model"]["adaptive"])
        with patch.object(sys, "argv", ["train.py", "--attn_type", "proposed"]):
            self.assertTrue(train.load_config(train.parse_args())["model"]["adaptive"])

        # 2. Fixed-threshold LIF clamps negative beta to positive
        node = AdaptiveThresholdLIFNode(adaptive=False, initial_beta=-2.0)
        u = torch.zeros(2, 4, 8)
        self.assertGreater(node.compute_dynamic_threshold(u).item(), 0.0)

        # 3. Multi-batch firing-rate accumulation survives reset(reset_stats=False)
        model = SpikingVisionTransformer(
            img_size=32, patch_size=4, embed_dim=32, depth=1, num_heads=2, T=2, attn_type="proposed"
        )
        model.reset(reset_stats=True)
        x = torch.randn(2, 3, 32, 32)
        model.reset(reset_stats=False)
        _ = model(x)
        first_total = model.patch_lif.total_elements
        model.reset(reset_stats=False)
        _ = model(x)
        self.assertEqual(model.patch_lif.total_elements, first_total * 2)

        # 4. Event 5D input [B, T, C, H, W] works cleanly
        x_ev = torch.randn(2, 2, 3, 32, 32)
        model.reset(reset_stats=False)
        self.assertEqual(model(x_ev).shape, (2, 10))

        # 5. StandardVisionTransformer.count_operations honors mlp_ratio
        vit_2 = StandardVisionTransformer(img_size=32, patch_size=4, embed_dim=32, depth=1, num_heads=2, mlp_ratio=2.0)
        vit_4 = StandardVisionTransformer(img_size=32, patch_size=4, embed_dim=32, depth=1, num_heads=2, mlp_ratio=4.0)
        self.assertLess(vit_2.count_operations(B=1)["total_macs"], vit_4.count_operations(B=1)["total_macs"])
        meter = EnergyMeter()
        self.assertEqual(
            vit_2.count_operations(B=1)["total_macs"],
            meter.estimate_model_energy(
                attn_type="standard_vit", img_size=32, patch_size=4, embed_dim=32, depth=1, num_heads=2, mlp_ratio=2.0, T=1
            )["total_macs"],
        )

        # 5b. 2-layer conv stem matches between ViT, EnergyMeter, and SNN forward
        vit_stem = StandardVisionTransformer(img_size=32, patch_size=4, embed_dim=32, depth=1, num_heads=2, use_conv_stem=True)
        self.assertEqual(
            vit_stem.count_operations(B=1)["total_macs"],
            meter.estimate_model_energy(
                attn_type="standard_vit", img_size=32, patch_size=4, embed_dim=32, depth=1, num_heads=2, T=1, use_conv_stem=True
            )["total_macs"],
        )
        snn_stem = SpikingVisionTransformer(img_size=32, patch_size=4, embed_dim=32, depth=1, num_heads=2, T=2, use_conv_stem=True)
        snn_stem.reset(reset_stats=True)
        self.assertEqual(snn_stem(x).shape, (2, 10))
        self.assertEqual(snn_stem(torch.randn(2, 2, 3, 32, 32)).shape, (2, 10))

        # 6. evaluate.py raises FileNotFoundError on missing checkpoint
        with patch.object(sys, "argv", ["evaluate.py", "--checkpoint", "/tmp/does_not_exist_12345.pt", "--synthetic"]):
            with self.assertRaises(FileNotFoundError):
                evaluate.main()


if __name__ == "__main__":
    unittest.main()
