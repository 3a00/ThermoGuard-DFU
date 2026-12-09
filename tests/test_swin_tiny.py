"""Unit tests for SwinTinyThermal model architecture and transfer-learning contracts."""

import os
import sys
from typing import Callable
import unittest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml  # type: ignore[import-untyped]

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

    def _assert_modules_frozen(self, modules: list[tuple[str, nn.Module]]) -> None:
        """Assert each module subtree is in eval(), frozen, and has grad=None."""
        for label, module in modules:
            self.assertFalse(module.training, f'{label} must be in eval()')
            for name, param in module.named_parameters():
                self.assertFalse(param.requires_grad, f'{label}.{name} must be frozen')
                self.assertIsNone(param.grad, f'{label}.{name} must have grad=None')

    def _assert_modules_active_with_grads(self, modules: list[tuple[str, nn.Module]]) -> None:
        """Assert each module subtree is in train() with non-zero parameter gradients."""
        for label, module in modules:
            self.assertTrue(module.training, f'{label} must be in train()')
            nonzero_found = False
            for name, param in module.named_parameters():
                self.assertTrue(param.requires_grad, f'{label}.{name} must be trainable')
                grad = param.grad
                self.assertIsNotNone(grad, f'{label}.{name} missing gradient')
                if grad is not None and torch.count_nonzero(grad) > 0:
                    nonzero_found = True
            self.assertTrue(nonzero_found, f'{label} gradients are all zero')

    def _assert_stage_b_tripwire_violations(
        self,
        model: SwinTinyThermal,
        violations: list[tuple[str, Callable[[SwinTinyThermal], object]]],
        unfreeze_stages: int = 1,
        unfreeze_top_blocks: int | None = None,
    ) -> None:
        """Assert each mode corruption triggers a Stage B RuntimeError tripwire."""
        for label, corrupt_fn in violations:
            with self.subTest(violation=label):
                unfreeze_stage_b(
                    model,
                    unfreeze_stages=unfreeze_stages,
                    unfreeze_top_blocks=unfreeze_top_blocks,
                )
                corrupt_fn(model)
                with self.assertRaises(RuntimeError) as ctx:
                    assert_stage_b_modes(
                        model,
                        unfreeze_stages=unfreeze_stages,
                        unfreeze_top_blocks=unfreeze_top_blocks,
                    )
                self.assertIn('Stage B mode violation', str(ctx.exception))

    def _unmasked_pool_logits(self, model: SwinTinyThermal, padded_input: torch.Tensor) -> torch.Tensor:
        """Compute reference logits using unmasked GAP+GMP over all Stage 3 tokens."""
        with torch.no_grad():
            feat = model.backbone.forward_features(padded_input)
            pooled = torch.cat([feat.mean(dim=(1, 2)), feat.amax(dim=(1, 2))], dim=1)
            return model.head(pooled)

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

        model.zero_grad()
        loss = model(torch.randn(2, 1, 224, 112)).sum()
        loss.backward()

        self._assert_modules_frozen([
            ('patch_embed', model.backbone.patch_embed),
            *[(f'layers[{idx}]', model.backbone.layers[idx]) for idx in range(3)],
        ])
        assert isinstance(model.backbone.norm, nn.Module)
        self._assert_modules_active_with_grads([
            ('layers[3]', model.backbone.layers[3]),
            ('norm', model.backbone.norm),
            ('head', model.head),
        ])

    def test_07_stage_b_tripwire_catches_mode_violations_and_invalid_stages(self) -> None:
        """Tripwire catches model.train(), frozen layer train(), active eval(), and bad stage count."""
        model = build_swin_tiny(pretrained=False)
        violations: list[tuple[str, Callable[[SwinTinyThermal], object]]] = [
            ('full model.train()', lambda target: target.train()),
            ('patch_embed.train()', lambda target: target.backbone.patch_embed.train()),
            ('layers[1].train()', lambda target: target.backbone.layers[1].train()),
            ('layers[3].eval()', lambda target: target.backbone.layers[3].eval()),
            ('norm.eval()', lambda target: target.backbone.norm.eval()),
            ('head.eval()', lambda target: target.head.eval()),
        ]
        self._assert_stage_b_tripwire_violations(model, violations, unfreeze_stages=1)

        with self.assertRaises(ValueError):
            unfreeze_stage_b(model, unfreeze_stages=0)
        with self.assertRaises(ValueError):
            assert_stage_b_modes(model, unfreeze_stages=5)

    def test_08_drop_path_rate_forwarding_and_validation(self) -> None:
        """Forward drop_path_rate to timm blocks while preserving baseline default."""
        baseline_model = build_swin_tiny(pretrained=False)
        baseline_last_prob = baseline_model.backbone.layers[-1].blocks[-1].drop_path1.drop_prob
        self.assertAlmostEqual(baseline_last_prob, 0.1, places=6)

        configured_model = build_swin_tiny(pretrained=False, drop_path_rate=0.2)
        configured_last_prob = configured_model.backbone.layers[-1].blocks[-1].drop_path1.drop_prob
        self.assertAlmostEqual(configured_last_prob, 0.2, places=6)

        with self.assertRaises(ValueError):
            build_swin_tiny(pretrained=False, drop_path_rate=-0.1)
        with self.assertRaises(ValueError):
            build_swin_tiny(pretrained=False, drop_path_rate=1.0)

    def test_09_bottleneck_head_structure_and_forward(self) -> None:
        """Build 2-layer LayerNorm bottleneck head with explicit dims and verify forward shape."""
        model = build_swin_tiny(
            pretrained=False,
            pool_type='gap',
            head_type='bottleneck',
            head_bottleneck_dim=256,
            head_dropout_1=0.4,
            head_dropout_2=0.3,
        )
        logits = model(torch.randn(2, 3, 224, 112))
        self.assertEqual(logits.shape, (2, 3))
        self.assertTrue(torch.isfinite(logits).all())

        head_layers = list(model.head.children())
        self.assertEqual(len(head_layers), 6)
        assert isinstance(head_layers[0], nn.Dropout)
        assert isinstance(head_layers[1], nn.Linear)
        assert isinstance(head_layers[2], nn.LayerNorm)
        assert isinstance(head_layers[3], nn.GELU)
        assert isinstance(head_layers[4], nn.Dropout)
        assert isinstance(head_layers[5], nn.Linear)
        self.assertAlmostEqual(head_layers[0].p, 0.4, places=6)
        self.assertEqual((head_layers[1].in_features, head_layers[1].out_features), (768, 256))
        self.assertEqual(tuple(head_layers[2].normalized_shape), (256,))
        self.assertAlmostEqual(head_layers[4].p, 0.3, places=6)
        self.assertEqual((head_layers[5].in_features, head_layers[5].out_features), (256, 3))

    def test_10_pool_and_head_config_validation(self) -> None:
        """Reject unsupported pool/head types and missing or out-of-range bottleneck args."""
        invalid_configs: list[tuple[str, dict[str, object]]] = [
            ('invalid pool_type', {'pool_type': 'mean'}),
            ('invalid head_type', {'head_type': 'mlp'}),
            ('missing bottleneck args', {'head_type': 'bottleneck'}),
            (
                'invalid head_bottleneck_dim',
                {'head_type': 'bottleneck', 'head_bottleneck_dim': 0, 'head_dropout_1': 0.4, 'head_dropout_2': 0.3},
            ),
            (
                'invalid head_dropout_1',
                {'head_type': 'bottleneck', 'head_bottleneck_dim': 256, 'head_dropout_1': 1.0, 'head_dropout_2': 0.3},
            ),
            (
                'invalid head_dropout_2',
                {'head_type': 'bottleneck', 'head_bottleneck_dim': 256, 'head_dropout_1': 0.4, 'head_dropout_2': -0.1},
            ),
        ]
        for label, kwargs in invalid_configs:
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    build_swin_tiny(pretrained=False, **kwargs)  # type: ignore[arg-type]

    def test_11_masked_concat_pooling_and_bottleneck_shapes(self) -> None:
        """Build masked_concat + bottleneck head (1536 -> 256 -> 3) and verify 1ch/3ch forward."""
        model = build_swin_tiny(
            pretrained=False,
            pool_type='masked_concat',
            head_type='bottleneck',
            head_bottleneck_dim=256,
            head_dropout_1=0.4,
            head_dropout_2=0.3,
            drop_path_rate=0.2,
        )
        head_first_linear = list(model.head.children())[1]
        assert isinstance(head_first_linear, nn.Linear)
        self.assertEqual((head_first_linear.in_features, head_first_linear.out_features), (1536, 256))
        head_params = sum(param.numel() for param in model.head.parameters())
        self.assertEqual(head_params, 1536 * 256 + 256 + 256 * 2 + 256 * 3 + 3)

        for channels in (1, 3):
            with self.subTest(in_channels=channels):
                thermogram = torch.rand(2, channels, 224, 112)
                logits = model(thermogram)
                self.assertEqual(logits.shape, (2, 3))
                self.assertTrue(torch.isfinite(logits).all())

    def test_12_masked_concat_excludes_zero_padding_and_background_tokens(self) -> None:
        """Verify masked_concat pools strictly over foreground Stage 3 tokens."""
        torch.manual_seed(42)
        model = build_swin_tiny(
            pretrained=False,
            dropout=0.0,
            pad_width=(56, 56),
            pad_height=(0, 0),
            pool_type='masked_concat',
            head_type='linear',
        )
        model.eval()

        # Foreground pixels at [0:32, 0:32] in 224x112 become [0:32, 56:88] after (56, 56) pad.
        # On the 7x7 Stage 3 grid (32px/token), this overlaps only row 0, cols 1 and 2 (2 of 49 tokens).
        sparse_input = torch.zeros(1, 3, 224, 112)
        sparse_input[:, :, 0:32, 0:32] = 0.8

        with torch.no_grad():
            padded = F.pad(sparse_input, (56, 56, 0, 0), mode='constant', value=0.0)
            feat = model.backbone.forward_features(padded)
            fg_tokens = feat[:, 0, 1:3, :]
            expected_pooled = torch.cat([fg_tokens.mean(dim=1), fg_tokens.amax(dim=1)], dim=1)
            expected_logits = model.head(expected_pooled)
            actual_logits = model(sparse_input)

        unmasked_logits = self._unmasked_pool_logits(model, padded)
        self.assertTrue(torch.allclose(actual_logits, expected_logits, atol=1e-5))
        self.assertFalse(torch.allclose(actual_logits, unmasked_logits, atol=1e-3))

    def test_13_masked_concat_all_zero_input_fallback_and_finite_grads(self) -> None:
        """Fall back safely to unmasked 7x7 pooling on all-zero samples with finite gradients."""
        torch.manual_seed(42)
        model = build_swin_tiny(
            pretrained=False,
            dropout=0.0,
            pad_width=(56, 56),
            pad_height=(0, 0),
            pool_type='masked_concat',
            head_type='linear',
        )
        model.eval()

        foreground_sample = torch.zeros(1, 3, 224, 112)
        foreground_sample[:, :, 0:32, 0:32] = 0.8
        mixed = torch.cat([foreground_sample, torch.zeros(1, 3, 224, 112)], dim=0)
        zero_expected = self._unmasked_pool_logits(model, torch.zeros(1, 3, 224, 224))

        model.zero_grad()
        mixed_logits = model(mixed)
        self.assertTrue(torch.isfinite(mixed_logits).all())
        self.assertTrue(torch.allclose(mixed_logits[1:2], zero_expected, atol=1e-5))
        mixed_logits.sum().backward()
        for param in model.head.parameters():
            assert param.grad is not None
            self.assertTrue(torch.isfinite(param.grad).all())

        if torch.cuda.is_available():
            cuda_model = build_swin_tiny(
                pretrained=False,
                dropout=0.0,
                pool_type='masked_concat',
                head_type='bottleneck',
                head_bottleneck_dim=256,
                head_dropout_1=0.4,
                head_dropout_2=0.3,
            ).cuda()
            cuda_model.eval()
            with torch.amp.autocast('cuda'):
                cuda_logits = cuda_model(mixed.cuda())
            self.assertTrue(torch.isfinite(cuda_logits).all())
            cuda_logits.sum().backward()
            for param in cuda_model.head.parameters():
                assert param.grad is not None
                self.assertTrue(torch.isfinite(param.grad).all())

    def test_14_baseline_state_dict_backwards_compatibility(self) -> None:
        """Default pool_type='gap', head_type='linear' matches baseline keys and checkpoint."""
        checkpoint_model = build_swin_tiny(pretrained=False)
        head_keys = {name: tuple(tensor.shape) for name, tensor in checkpoint_model.head.state_dict().items()}
        self.assertEqual(head_keys, {'1.weight': (3, 768), '1.bias': (3,)})

        with open(os.path.join(PROJECT_ROOT, 'config.yaml')) as config_file:
            cfg = yaml.safe_load(config_file)
        ckpt_path = os.path.join(PROJECT_ROOT, cfg['phase2_swin']['out_checkpoint_best'])
        if os.path.exists(ckpt_path):
            checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            checkpoint_model.load_state_dict(checkpoint['model_state_dict'], strict=True)

    def test_15_stage_b_unfreeze_top_blocks_and_gradient_isolation(self) -> None:
        """Unfreeze only layers[3].blocks[-1] + norm + head; downsample and blocks[0] stay frozen."""
        model = build_swin_tiny(
            pretrained=False,
            pool_type='masked_concat',
            head_type='bottleneck',
            head_bottleneck_dim=256,
            head_dropout_1=0.4,
            head_dropout_2=0.3,
            drop_path_rate=0.2,
        )
        unfreeze_stage_b(model, unfreeze_stages=1)
        stage3_full_backbone_params = sum(
            param.numel() for param in model.backbone.parameters() if param.requires_grad
        )

        unfreeze_stage_b(model, unfreeze_stages=1, unfreeze_top_blocks=1)
        assert_stage_b_modes(model, unfreeze_stages=1, unfreeze_top_blocks=1)
        top_block_backbone_params = sum(
            param.numel() for param in model.backbone.parameters() if param.requires_grad
        )
        self.assertLess(top_block_backbone_params, stage3_full_backbone_params / 2)

        model.zero_grad()
        loss = model(torch.rand(2, 3, 224, 112)).sum()
        loss.backward()

        last_stage = model.backbone.layers[-1]
        self._assert_modules_frozen([
            ('patch_embed', model.backbone.patch_embed),
            *[(f'layers[{idx}]', model.backbone.layers[idx]) for idx in range(3)],
            ('layers[3].downsample', last_stage.downsample),
            ('layers[3].blocks[0]', last_stage.blocks[0]),
        ])
        assert isinstance(model.backbone.norm, nn.Module)
        self._assert_modules_active_with_grads([
            ('layers[3].blocks[1]', last_stage.blocks[1]),
            ('norm', model.backbone.norm),
            ('head', model.head),
        ])

    def test_16_stage_b_top_blocks_tripwire_and_validation(self) -> None:
        """Tripwire catches all block-level mode corruptions and invalid unfreeze_top_blocks."""
        model = build_swin_tiny(pretrained=False)
        violations: list[tuple[str, Callable[[SwinTinyThermal], object]]] = [
            ('full model.train()', lambda target: target.train()),
            ('patch_embed.train()', lambda target: target.backbone.patch_embed.train()),
            ('layers[2].train()', lambda target: target.backbone.layers[2].train()),
            ('layers[3].downsample.train()', lambda target: target.backbone.layers[-1].downsample.train()),
            ('layers[3].blocks[0].train()', lambda target: target.backbone.layers[-1].blocks[0].train()),
            ('layers[3].blocks[1].eval()', lambda target: target.backbone.layers[-1].blocks[1].eval()),
            ('norm.eval()', lambda target: target.backbone.norm.eval()),
            ('head.eval()', lambda target: target.head.eval()),
        ]
        self._assert_stage_b_tripwire_violations(
            model, violations, unfreeze_stages=1, unfreeze_top_blocks=1
        )

        # unfreeze_top_blocks=2 unfreezes both blocks while keeping downsample frozen
        unfreeze_stage_b(model, unfreeze_stages=1, unfreeze_top_blocks=2)
        assert_stage_b_modes(model, unfreeze_stages=1, unfreeze_top_blocks=2)
        self.assertFalse(model.backbone.layers[-1].downsample.training)
        model.backbone.layers[-1].downsample.train()
        with self.assertRaises(RuntimeError):
            assert_stage_b_modes(model, unfreeze_stages=1, unfreeze_top_blocks=2)

        for bad_blocks in (0, 3):
            with self.subTest(bad_top_blocks=bad_blocks):
                with self.assertRaises(ValueError):
                    unfreeze_stage_b(model, unfreeze_stages=1, unfreeze_top_blocks=bad_blocks)
                with self.assertRaises(ValueError):
                    assert_stage_b_modes(model, unfreeze_stages=1, unfreeze_top_blocks=bad_blocks)

        with self.assertRaises(ValueError):
            unfreeze_stage_b(model, unfreeze_stages=2, unfreeze_top_blocks=1)
        with self.assertRaises(ValueError):
            assert_stage_b_modes(model, unfreeze_stages=2, unfreeze_top_blocks=1)


if __name__ == '__main__':
    unittest.main()
