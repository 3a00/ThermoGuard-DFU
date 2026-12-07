"""Unit tests for SwinTinyThermal model architecture and transfer-learning contracts."""

import os
import sys
import unittest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn

from src.models.swin_tiny import (
    SwinTinyThermal,
    assert_stage_a_modes,
    assert_stage_b_modes,
    build_swin_tiny,
    freeze_backbone,
    unfreeze_stage_b,
)


class TestSwinTinyThermal(unittest.TestCase):
    """Behavior tests at the public seams of src.models.swin_tiny."""

    def test_01_build_and_forward_1ch_and_3ch_shapes(self) -> None:
        """Build with explicit config args and verify [B, 1/3, 224, 112] -> [B, 3] logits."""
        model = build_swin_tiny(
            model_name='swin_tiny_patch4_window7_224.ms_in1k',
            num_classes=3,
            pretrained=False,
            dropout=0.3,
            pad_width=(56, 56),
            pad_height=(0, 0),
        )
        self.assertIsInstance(model, SwinTinyThermal)

        thermogram_1ch = torch.randn(4, 1, 224, 112)
        logits_1ch = model(thermogram_1ch)
        self.assertEqual(logits_1ch.shape, (4, 3))
        self.assertTrue(torch.isfinite(logits_1ch).all())

        thermogram_3ch = torch.randn(2, 3, 224, 112)
        logits_3ch = model(thermogram_3ch)
        self.assertEqual(logits_3ch.shape, (2, 3))
        self.assertTrue(torch.isfinite(logits_3ch).all())

    def test_02_forward_rejects_invalid_channels_and_rank(self) -> None:
        """Raise ValueError for unsupported channel counts or non-4D inputs."""
        model = build_swin_tiny(
            model_name='swin_tiny_patch4_window7_224.ms_in1k',
            num_classes=3,
            pretrained=False,
            dropout=0.3,
            pad_width=(56, 56),
            pad_height=(0, 0),
        )

        with self.assertRaises(ValueError):
            model(torch.randn(2, 2, 224, 112))

        with self.assertRaises(ValueError):
            model(torch.randn(2, 4, 224, 112))

        with self.assertRaises(ValueError):
            model(torch.randn(3, 224, 112))

    def test_03_caller_padding_is_not_overridden(self) -> None:
        """Ensure pad_width=(0, 0) applies no hidden padding (accepts 224x224 directly)."""
        model = build_swin_tiny(
            model_name='swin_tiny_patch4_window7_224.ms_in1k',
            num_classes=4,
            pretrained=False,
            dropout=0.1,
            pad_width=(0, 0),
            pad_height=(0, 0),
        )
        logits = model(torch.randn(2, 1, 224, 224))
        self.assertEqual(logits.shape, (2, 4))
        self.assertTrue(torch.isfinite(logits).all())

    def test_04_stage_a_freeze_and_gradient_isolation(self) -> None:
        """Freeze backbone in eval(); only head trains and passes assert_stage_a_modes."""
        model = build_swin_tiny(pretrained=False)
        freeze_backbone(model)
        assert_stage_a_modes(model)

        self.assertFalse(model.backbone.training)
        self.assertTrue(model.head.training)

        model.zero_grad()
        loss = model(torch.randn(2, 1, 224, 112)).sum()
        loss.backward()

        for name, param in model.backbone.named_parameters():
            self.assertFalse(param.requires_grad, f'{name} should be frozen')
            self.assertIsNone(param.grad, f'{name} should have no gradient')

        head_grads = [
            torch.count_nonzero(param.grad).item()
            for param in model.head.parameters()
            if param.grad is not None
        ]
        self.assertEqual(len(head_grads), 2)
        self.assertTrue(any(count > 0 for count in head_grads))

    def test_05_stage_a_tripwire_catches_mode_violations(self) -> None:
        """Tripwire catches model.train(), partial submodule train(), and head.eval()."""
        model = build_swin_tiny(pretrained=False)
        violations = [
            ('full model.train()', lambda target: target.train()),
            ('backbone.layers[3].train()', lambda target: target.backbone.layers[3].train()),
            ('head.eval()', lambda target: target.head.eval()),
        ]
        for label, corrupt_fn in violations:
            with self.subTest(violation=label):
                freeze_backbone(model)
                corrupt_fn(model)
                with self.assertRaises(RuntimeError) as ctx:
                    assert_stage_a_modes(model)
                self.assertIn('Stage A mode violation', str(ctx.exception))

    def test_06_stage_b_unfreeze_and_gradient_isolation(self) -> None:
        """Unfreeze top stage, norm, and head; earlier stages stay frozen in eval()."""
        model = build_swin_tiny(pretrained=False)
        unfreeze_stage_b(model, unfreeze_stages=1)
        assert_stage_b_modes(model, unfreeze_stages=1)

        self.assertFalse(model.backbone.patch_embed.training)
        for stage_idx in range(3):
            self.assertFalse(model.backbone.layers[stage_idx].training)
        self.assertTrue(model.backbone.layers[3].training)
        self.assertTrue(model.backbone.norm.training)
        self.assertTrue(model.head.training)

        model.zero_grad()
        loss = model(torch.randn(2, 1, 224, 112)).sum()
        loss.backward()

        for name, param in model.backbone.patch_embed.named_parameters():
            self.assertFalse(param.requires_grad, f'patch_embed.{name} should be frozen')
            self.assertIsNone(param.grad, f'patch_embed.{name} should have no gradient')

        for stage_idx in range(3):
            for name, param in model.backbone.layers[stage_idx].named_parameters():
                self.assertFalse(param.requires_grad, f'layers[{stage_idx}].{name} should be frozen')
                self.assertIsNone(param.grad, f'layers[{stage_idx}].{name} should have no gradient')

        assert isinstance(model.backbone.norm, nn.Module)
        active_modules: list[tuple[str, nn.Module]] = [
            ('layers[3]', model.backbone.layers[3]),
            ('norm', model.backbone.norm),
            ('head', model.head),
        ]
        for label, module in active_modules:
            nonzero_found = False
            for name, param in module.named_parameters():
                self.assertTrue(param.requires_grad, f'{label}.{name} should be trainable')
                grad = param.grad
                self.assertIsNotNone(grad, f'{label}.{name} should have gradient')
                if grad is not None and torch.count_nonzero(grad) > 0:
                    nonzero_found = True
            self.assertTrue(nonzero_found, f'{label} gradients are all zero')

    def test_07_stage_b_tripwire_catches_mode_violations_and_invalid_stages(self) -> None:
        """Tripwire catches model.train(), frozen layer train(), active eval(), and bad stage count."""
        model = build_swin_tiny(pretrained=False)
        violations = [
            ('full model.train()', lambda target: target.train()),
            ('patch_embed.train()', lambda target: target.backbone.patch_embed.train()),
            ('layers[1].train()', lambda target: target.backbone.layers[1].train()),
            ('layers[3].eval()', lambda target: target.backbone.layers[3].eval()),
            ('norm.eval()', lambda target: target.backbone.norm.eval()),
            ('head.eval()', lambda target: target.head.eval()),
        ]
        for label, corrupt_fn in violations:
            with self.subTest(violation=label):
                unfreeze_stage_b(model, unfreeze_stages=1)
                corrupt_fn(model)
                with self.assertRaises(RuntimeError) as ctx:
                    assert_stage_b_modes(model, unfreeze_stages=1)
                self.assertIn('Stage B mode violation', str(ctx.exception))

        with self.assertRaises(ValueError):
            unfreeze_stage_b(model, unfreeze_stages=0)
        with self.assertRaises(ValueError):
            assert_stage_b_modes(model, unfreeze_stages=5)


if __name__ == '__main__':
    unittest.main()
