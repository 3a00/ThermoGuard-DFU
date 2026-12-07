"""Unit tests for FastViTThermal model architecture and transfer-learning contracts."""

import os
import sys
from typing import Callable
import unittest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn

from src.models.fastvit import (
    FastViTThermal,
    assert_stage_a_modes,
    assert_stage_b_modes,
    build_fastvit,
    freeze_backbone,
    unfreeze_stage_b,
)


class TestFastViTThermal(unittest.TestCase):
    """Behavior tests at the public seams of src.models.fastvit."""

    def _snapshot_eval_bn_stats(
        self,
        modules: list[tuple[str, nn.Module]],
    ) -> list[tuple[str, nn.BatchNorm2d, torch.Tensor | None, torch.Tensor | None]]:
        """Assert modules and nested BatchNorm2d layers are in eval() and snapshot stats."""
        snapshots: list[tuple[str, nn.BatchNorm2d, torch.Tensor | None, torch.Tensor | None]] = []
        for label, module in modules:
            self.assertFalse(module.training, f'{label} must be in eval()')
            for sub_name, sub_mod in module.named_modules():
                if isinstance(sub_mod, nn.BatchNorm2d):
                    self.assertFalse(sub_mod.training, f'{label}.{sub_name} must be in eval()')
                    mean_copy = sub_mod.running_mean.clone() if sub_mod.running_mean is not None else None
                    var_copy = sub_mod.running_var.clone() if sub_mod.running_var is not None else None
                    snapshots.append((f'{label}.{sub_name}', sub_mod, mean_copy, var_copy))
        self.assertGreater(len(snapshots), 0)
        return snapshots

    def _first_batchnorm(self, module: nn.Module) -> nn.BatchNorm2d:
        """Return the first nested BatchNorm2d module without coupling to internal paths."""
        return next(sub_mod for sub_mod in module.modules() if isinstance(sub_mod, nn.BatchNorm2d))

    def _assert_tripwire_violations(
        self,
        model: FastViTThermal,
        reset_fn: Callable[[FastViTThermal], object],
        assert_fn: Callable[[FastViTThermal], object],
        expected_prefix: str,
        violations: list[tuple[str, Callable[[FastViTThermal], object]]],
    ) -> None:
        """Verify that every mode corruption triggers the expected RuntimeError tripwire."""
        for label, corrupt_fn in violations:
            with self.subTest(violation=label):
                reset_fn(model)
                corrupt_fn(model)
                with self.assertRaises(RuntimeError) as ctx:
                    assert_fn(model)
                self.assertIn(expected_prefix, str(ctx.exception))

    def _assert_bn_stats_unchanged(
        self,
        snapshots: list[tuple[str, nn.BatchNorm2d, torch.Tensor | None, torch.Tensor | None]],
        stage_label: str,
    ) -> None:
        """Assert snapshotted BatchNorm2d running stats stayed bit-exact after forward pass."""
        for full_name, sub_mod, mean_before, var_before in snapshots:
            if mean_before is not None and sub_mod.running_mean is not None:
                self.assertTrue(
                    torch.equal(sub_mod.running_mean, mean_before),
                    f'{stage_label} mutated running_mean on {full_name}',
                )
            if var_before is not None and sub_mod.running_var is not None:
                self.assertTrue(
                    torch.equal(sub_mod.running_var, var_before),
                    f'{stage_label} mutated running_var on {full_name}',
                )

    def test_01_build_and_forward_1ch_and_3ch_shapes(self) -> None:
        """Build with explicit config args and verify [B, 1/3, 256, 128] -> [B, 3] logits."""
        model = build_fastvit(
            model_name='fastvit_sa12.apple_in1k',
            num_classes=3,
            pretrained=False,
            dropout=0.3,
            pad_width=(0, 0),
            pad_height=(0, 0),
        )
        self.assertIsInstance(model, FastViTThermal)

        thermogram_1ch = torch.randn(4, 1, 256, 128)
        logits_1ch = model(thermogram_1ch)
        self.assertEqual(logits_1ch.shape, (4, 3))
        self.assertTrue(torch.isfinite(logits_1ch).all())

        thermogram_3ch = torch.randn(2, 3, 256, 128)
        logits_3ch = model(thermogram_3ch)
        self.assertEqual(logits_3ch.shape, (2, 3))
        self.assertTrue(torch.isfinite(logits_3ch).all())

    def test_02_forward_rejects_invalid_channels_and_rank(self) -> None:
        """Raise ValueError for unsupported channel counts or non-4D inputs."""
        model = build_fastvit(
            model_name='fastvit_sa12.apple_in1k',
            num_classes=3,
            pretrained=False,
            dropout=0.3,
            pad_width=(0, 0),
            pad_height=(0, 0),
        )

        with self.assertRaises(ValueError):
            model(torch.randn(2, 2, 256, 128))

        with self.assertRaises(ValueError):
            model(torch.randn(2, 4, 256, 128))

        with self.assertRaises(ValueError):
            model(torch.randn(3, 256, 128))

    def test_03_optional_padding_applied_when_nonzero(self) -> None:
        """Apply zero-padding when pad_width/pad_height are non-zero and support custom num_classes."""
        model = build_fastvit(
            model_name='fastvit_sa12.apple_in1k',
            num_classes=4,
            pretrained=False,
            dropout=0.1,
            pad_width=(16, 16),
            pad_height=(16, 16),
        )
        logits = model(torch.randn(2, 1, 224, 96))
        self.assertEqual(logits.shape, (2, 4))
        self.assertTrue(torch.isfinite(logits).all())

    def test_04_stage_a_freeze_bn_immutability_and_gradient_isolation(self) -> None:
        """Freeze backbone in eval(); BN stats stay bit-exact and only head trains."""
        model = build_fastvit(pretrained=False)
        freeze_backbone(model)
        assert_stage_a_modes(model)

        self.assertFalse(model.backbone.training)
        self.assertTrue(model.head.training)
        bn_snapshots = self._snapshot_eval_bn_stats([('backbone', model.backbone)])

        model.zero_grad()
        thermogram = torch.randn(4, 1, 256, 128) * 5.0 + 2.0
        loss = model(thermogram).sum()
        loss.backward()

        self._assert_bn_stats_unchanged(bn_snapshots, 'Stage A')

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
        """Tripwire catches model.train(), nested BatchNorm2d train(), and head.eval()."""
        model = build_fastvit(pretrained=False)
        violations: list[tuple[str, Callable[[FastViTThermal], object]]] = [
            ('full model.train()', lambda target: target.train()),
            ('backbone.stem.train()', lambda target: target.backbone.stem.train()),
            ('backbone.stages[3].train()', lambda target: target.backbone.stages[3].train()),
            (
                'nested BN train()',
                lambda target: self._first_batchnorm(target.backbone.stages[2]).train(),
            ),
            ('backbone.final_conv.train()', lambda target: target.backbone.final_conv.train()),
            ('head.eval()', lambda target: target.head.eval()),
        ]
        self._assert_tripwire_violations(
            model,
            freeze_backbone,
            assert_stage_a_modes,
            'Stage A mode violation',
            violations,
        )

    def test_06_stage_b_unfreeze_gradient_isolation_and_frozen_bn_immutability(self) -> None:
        """Unfreeze stages[3], final_conv, and head; stem + stages[0..2] & BNs stay frozen."""
        model = build_fastvit(pretrained=False)
        unfreeze_stage_b(model, unfreeze_stages=1)
        assert_stage_b_modes(model, unfreeze_stages=1)

        frozen_modules: list[tuple[str, nn.Module]] = [('stem', model.backbone.stem)] + [
            (f'stages[{idx}]', model.backbone.stages[idx]) for idx in range(3)
        ]
        active_modules: list[tuple[str, nn.Module]] = [
            ('stages[3]', model.backbone.stages[3]),
            ('final_conv', model.backbone.final_conv),
            ('head', model.head),
        ]

        frozen_bn_snapshots = self._snapshot_eval_bn_stats(frozen_modules)

        active_bn_snapshots: list[tuple[str, nn.BatchNorm2d, torch.Tensor]] = []
        for label, module in active_modules:
            self.assertTrue(module.training, f'{label} must be in train()')
            for sub_name, sub_mod in module.named_modules():
                if isinstance(sub_mod, nn.BatchNorm2d) and sub_mod.running_mean is not None:
                    active_bn_snapshots.append((f'{label}.{sub_name}', sub_mod, sub_mod.running_mean.clone()))
        self.assertGreater(len(active_bn_snapshots), 0)

        model.zero_grad()
        thermogram = torch.randn(4, 1, 256, 128) * 5.0 + 2.0
        loss = model(thermogram).sum()
        loss.backward()

        self._assert_bn_stats_unchanged(frozen_bn_snapshots, 'Stage B')

        self.assertTrue(
            any(
                sub_mod.running_mean is not None and not torch.equal(sub_mod.running_mean, mean_before)
                for _, sub_mod, mean_before in active_bn_snapshots
            ),
            'Active Stage B BatchNorm2d running stats did not update',
        )

        for label, module in frozen_modules:
            for name, param in module.named_parameters():
                self.assertFalse(param.requires_grad, f'{label}.{name} should be frozen')
                self.assertIsNone(param.grad, f'{label}.{name} should have no gradient')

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
        """Tripwire catches model.train(), frozen BN train(), active eval(), and bad stage count."""
        model = build_fastvit(pretrained=False)
        violations: list[tuple[str, Callable[[FastViTThermal], object]]] = [
            ('full model.train()', lambda target: target.train()),
            ('stem.train()', lambda target: target.backbone.stem.train()),
            (
                'nested stem BN train()',
                lambda target: self._first_batchnorm(target.backbone.stem).train(),
            ),
            ('stages[1].train()', lambda target: target.backbone.stages[1].train()),
            (
                'nested stages[2] BN train()',
                lambda target: self._first_batchnorm(target.backbone.stages[2]).train(),
            ),
            ('stages[3].eval()', lambda target: target.backbone.stages[3].eval()),
            (
                'nested stages[3] BN eval()',
                lambda target: self._first_batchnorm(target.backbone.stages[3]).eval(),
            ),
            ('final_conv.eval()', lambda target: target.backbone.final_conv.eval()),
            ('head.eval()', lambda target: target.head.eval()),
        ]
        self._assert_tripwire_violations(
            model,
            lambda target: unfreeze_stage_b(target, unfreeze_stages=1),
            lambda target: assert_stage_b_modes(target, unfreeze_stages=1),
            'Stage B mode violation',
            violations,
        )

        unfreeze_stage_b(model, unfreeze_stages=2)
        assert_stage_b_modes(model, unfreeze_stages=2)

        with self.assertRaises(ValueError):
            unfreeze_stage_b(model, unfreeze_stages=0)
        with self.assertRaises(ValueError):
            assert_stage_b_modes(model, unfreeze_stages=5)


if __name__ == '__main__':
    unittest.main()
