"""Pre-flight verification test suite for Phase 2 FastViT-SA12 pipeline.

Validates the pre-flight contracts before 53-epoch training:
  1. Config & dataset contract: phase2_fastvit schema (drop_last=True) and [3, 256, 128] outputs.
  2. Forward pass contract: [16, 1, 256, 128] and [16, 3, 256, 128] -> [16, 3] finite logits.
  3. Stage A gradient, mode & BN immutability: head only; backbone in eval(); all BNs bit-exact.
  4. Stage B gradient, mode & frozen-BN immutability: stages[3], final_conv, head active; early BNs frozen.
  5. Tripwire tests: model.train() after freeze_backbone() or unfreeze_stage_b() raises RuntimeError.
  6. Peak VRAM test: Stage B forward + backward + AdamW step at batch=16 (use_amp from config) < 3.5 GB.
"""

from contextlib import nullcontext
import logging
import os
import sys
import unittest

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.v2.functional as TF
from torchvision.transforms import InterpolationMode
import yaml

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.datasets.thermal_dataset import CLASS_NAMES_3, SEVERITY_MAP, ThermalDataset
from src.models.fastvit import (
    FastViTThermal,
    assert_stage_a_modes,
    assert_stage_b_modes,
    build_fastvit,
    freeze_backbone,
    unfreeze_stage_b,
)
from src.utils.losses import OrdinalWeightedCELoss

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    datefmt='%H:%M:%S',
)

VRAM_THRESHOLD_GB = 3.5
BatchNormSnapshot = tuple[str, nn.BatchNorm2d, torch.Tensor | None, torch.Tensor | None]


class TestPhase2FastViTPreflight(unittest.TestCase):
    """Pre-flight contract verification suite for Phase 2 FastViT-SA12."""

    def setUp(self) -> None:
        """Load config.yaml, seed RNGs from config, and build an un-pretrained FastViT model."""
        with open(os.path.join(PROJECT_ROOT, 'config.yaml')) as config_file:
            self.cfg_all = yaml.safe_load(config_file)
        seed = int(self.cfg_all['seed'])
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        self.cfg = self.cfg_all['phase2_fastvit']
        self.manifest_path = os.path.join(
            PROJECT_ROOT,
            self.cfg_all['phase0_outputs']['preprocessing_manifest'],
        )
        self.model = self._build_model(pretrained=False)

    def _build_model(self, pretrained: bool) -> FastViTThermal:
        """Instantiate FastViTThermal strictly from phase2_fastvit config fields."""
        return build_fastvit(
            model_name=self.cfg['model'],
            num_classes=self.cfg['num_classes'],
            pretrained=pretrained,
            dropout=self.cfg['dropout'],
            pad_width=(self.cfg['pad_left'], self.cfg['pad_right']),
            pad_height=(self.cfg['pad_top'], self.cfg['pad_bottom']),
        )

    def _assert_module_frozen(self, module: nn.Module, label: str) -> None:
        """Assert module subtree is in eval() with requires_grad=False and grad is None."""
        self.assertFalse(module.training, f'{label} must be in eval() mode')
        for param_name, param in module.named_parameters():
            self.assertFalse(param.requires_grad, f'{label}.{param_name} must be frozen')
            self.assertIsNone(param.grad, f'{label}.{param_name} must have grad=None')

    def _assert_module_active_with_grads(self, module: nn.Module, label: str) -> None:
        """Assert module subtree is in train() with non-zero parameter gradients."""
        self.assertTrue(module.training, f'{label} must be in train() mode')
        nonzero_found = False
        for param_name, param in module.named_parameters():
            self.assertTrue(param.requires_grad, f'{label}.{param_name} must be trainable')
            grad = param.grad
            self.assertIsNotNone(grad, f'{label}.{param_name} missing gradient')
            if grad is not None and torch.count_nonzero(grad) > 0:
                nonzero_found = True
        self.assertTrue(nonzero_found, f'{label} gradients are all zero')

    def _snapshot_eval_bn_stats(
        self,
        module_groups: list[tuple[str, nn.Module]],
    ) -> list[BatchNormSnapshot]:
        """Verify each module group has eval() BatchNorm2d layers and snapshot running stats."""
        snapshots: list[BatchNormSnapshot] = []
        for group_label, group_module in module_groups:
            group_bn_count = 0
            for sub_name, sub_mod in group_module.named_modules():
                if isinstance(sub_mod, nn.BatchNorm2d):
                    self.assertFalse(
                        sub_mod.training,
                        f'{group_label}.{sub_name} BatchNorm2d must be in eval() mode',
                    )
                    mean_copy = sub_mod.running_mean.clone() if sub_mod.running_mean is not None else None
                    var_copy = sub_mod.running_var.clone() if sub_mod.running_var is not None else None
                    snapshots.append((f'{group_label}.{sub_name}', sub_mod, mean_copy, var_copy))
                    group_bn_count += 1
            self.assertGreater(
                group_bn_count,
                0,
                f'Expected at least one BatchNorm2d inside {group_label}',
            )
        return snapshots

    def _assert_bn_stats_unchanged(
        self,
        snapshots: list[BatchNormSnapshot],
        stage_label: str,
    ) -> None:
        """Assert snapshotted BatchNorm2d running stats stayed bit-exact after a forward pass."""
        for full_name, bn_module, mean_before, var_before in snapshots:
            if mean_before is not None and bn_module.running_mean is not None:
                self.assertTrue(
                    torch.equal(bn_module.running_mean, mean_before),
                    f'{stage_label} mutated running_mean on {full_name}',
                )
            if var_before is not None and bn_module.running_var is not None:
                self.assertTrue(
                    torch.equal(bn_module.running_var, var_before),
                    f'{stage_label} mutated running_var on {full_name}',
                )

    def _run_stage_b_adamw_step(self, device: torch.device, use_amp: bool, pretrained: bool) -> float | None:
        """Execute one Stage B forward + backward + AdamW step and return peak GB on CUDA."""
        model: FastViTThermal | None = None
        optimizer: torch.optim.AdamW | None = None
        scaler: torch.amp.GradScaler | None = None
        thermograms: torch.Tensor | None = None
        targets: torch.Tensor | None = None
        logits: torch.Tensor | None = None
        loss: torch.Tensor | None = None

        if device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        try:
            model = self._build_model(pretrained=pretrained).to(device)
            unfreeze_stages = int(self.cfg['unfreeze_stages'])
            unfreeze_stage_b(model, unfreeze_stages=unfreeze_stages)
            assert_stage_b_modes(model, unfreeze_stages=unfreeze_stages)

            optimizer = torch.optim.AdamW(
                [param for param in model.parameters() if param.requires_grad],
                lr=float(self.cfg['lr_stage_b']),
                weight_decay=float(self.cfg['weight_decay_stage_b']),
            )
            criterion = OrdinalWeightedCELoss(
                class_weights=torch.ones(self.cfg['num_classes'], device=device),
                under_penalty=float(self.cfg['ordinal_under_penalty']),
                over_penalty=float(self.cfg['ordinal_over_penalty']),
            )

            batch_size = int(self.cfg['batch_size'])
            thermograms = torch.randn(
                batch_size,
                int(self.cfg['in_channels']),
                int(self.cfg['resize_h']),
                int(self.cfg['resize_w']),
                device=device,
            )
            targets = torch.randint(0, int(self.cfg['num_classes']), (batch_size,), device=device)

            optimizer.zero_grad()
            amp_context = torch.amp.autocast('cuda') if use_amp else nullcontext()
            with amp_context:
                logits = model(thermograms)
                loss = criterion(logits, targets)
            self.assertEqual(logits.shape, (batch_size, int(self.cfg['num_classes'])))
            self.assertTrue(torch.isfinite(loss))

            if use_amp:
                scaler = torch.amp.GradScaler('cuda')
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            if device.type == 'cuda':
                torch.cuda.synchronize(device)
                return torch.cuda.max_memory_allocated(device=device) / (1024 ** 3)
            return None
        finally:
            del loss, logits, targets, thermograms, scaler, optimizer, model
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    def test_01_config_and_dataset_contract(self) -> None:
        """Verify config.yaml['phase2_fastvit'] and ThermalDataset(phase='2_fastvit') contracts."""
        self.assertEqual(self.cfg['model'], 'fastvit_sa12.apple_in1k')
        self.assertEqual(self.cfg['num_classes'], 3)
        self.assertEqual(len(CLASS_NAMES_3), 3)
        self.assertEqual(self.cfg['in_channels'], 3)
        self.assertEqual((self.cfg['resize_h'], self.cfg['resize_w']), (256, 128))
        self.assertEqual(
            (self.cfg['pad_left'], self.cfg['pad_right'], self.cfg['pad_top'], self.cfg['pad_bottom']),
            (0, 0, 0, 0),
        )
        self.assertIs(self.cfg['normalize_mean_std'], False)
        self.assertEqual(self.cfg['optimizer'], 'adamw')
        self.assertEqual(self.cfg['batch_size'], 16)
        self.assertIs(self.cfg['drop_last'], True)
        self.assertIs(self.cfg['use_amp'], False)
        required_keys = (
            'pretrained', 'dropout', 'unfreeze_stages', 'stage_a_epochs', 'stage_b_epochs',
            'lr_stage_a', 'lr_stage_b', 'weight_decay_stage_a', 'weight_decay_stage_b',
            'max_grad_norm', 'scheduler', 'eta_min', 'num_workers', 'pin_memory',
            'augment_rotation_deg', 'augment_translate', 'augment_scale_min', 'augment_scale_max',
            'augment_erasing_p', 'augment_erasing_scale_min', 'augment_erasing_scale_max',
            'augment_erasing_ratio_min', 'augment_erasing_ratio_max', 'augment_erasing_value',
            'augment_noise_std', 'ordinal_under_penalty', 'ordinal_over_penalty',
            'tta_n_augments', 'tta_rotation_deg', 'tta_translate', 'tta_scale_min', 'tta_scale_max',
            'out_checkpoint_best', 'out_checkpoint_best_stage_a', 'out_checkpoint_best_stage_b',
            'out_checkpoint_last', 'out_metrics_log', 'out_curves_plot', 'out_tensorboard_dir',
            'eval_outputs',
        )
        for key in required_keys:
            self.assertIn(key, self.cfg)
        for ckpt_scope in ('overall', 'stage_a', 'stage_b'):
            self.assertIn(ckpt_scope, self.cfg['eval_outputs'])

        expected_splits = {'train': 232, 'val': 50, 'test': 52}
        for split_name, expected_count in expected_splits.items():
            with self.subTest(split=split_name):
                dataset = ThermalDataset(
                    split=split_name,
                    manifest_path=self.manifest_path,
                    augment=(split_name == 'train'),
                    phase='2_fastvit',
                )
                self.assertEqual(len(dataset), expected_count)

                thermogram, label = dataset[0]
                self.assertEqual(thermogram.dtype, torch.float32)
                self.assertEqual(tuple(thermogram.shape), (3, 256, 128))
                self.assertGreaterEqual(float(thermogram.min().item()), 0.0)
                self.assertLessEqual(float(thermogram.max().item()), 1.0)
                self.assertEqual(label, SEVERITY_MAP[dataset.df.iloc[0]['model_class']])
                self.assertIn(label, (0, 1, 2))

                if split_name != 'train':
                    raw_path = os.path.join(PROJECT_ROOT, dataset.df.iloc[0]['array_output'])
                    raw_arr = np.load(raw_path)
                    mask_orig = torch.from_numpy((raw_arr > 0.0).astype(np.float32)).unsqueeze(0)
                    mask_resized = TF.resize(
                        mask_orig,
                        size=[self.cfg['resize_h'], self.cfg['resize_w']],
                        interpolation=InterpolationMode.NEAREST,
                    ).squeeze(0)
                    background_mask = mask_resized == 0.0
                    self.assertTrue(torch.any(background_mask))
                    self.assertTrue(torch.all(thermogram[:, background_mask] == 0.0))

    def test_02_forward_pass_1ch_and_3ch_contract(self) -> None:
        """Assert [16, 1, 256, 128] and [16, 3, 256, 128] yield [16, 3] finite logits."""
        batch_size = int(self.cfg['batch_size'])
        resize_h = int(self.cfg['resize_h'])
        resize_w = int(self.cfg['resize_w'])
        num_classes = int(self.cfg['num_classes'])

        for channels in (1, 3):
            with self.subTest(in_channels=channels):
                thermograms = torch.randn(batch_size, channels, resize_h, resize_w)
                logits = self.model(thermograms)
                self.assertEqual(logits.shape, (batch_size, num_classes))
                self.assertFalse(torch.isnan(logits).any(), f'{channels}ch logits contain NaN')
                self.assertFalse(torch.isinf(logits).any(), f'{channels}ch logits contain Inf')

    def test_03_stage_a_gradient_mode_and_bn_immutability(self) -> None:
        """Assert Stage A freezes backbone in eval(), leaves all BN stats bit-exact, and trains head."""
        freeze_backbone(self.model)
        assert_stage_a_modes(self.model)

        final_conv = self.model.backbone.final_conv
        self.assertIsInstance(final_conv, nn.Module)
        assert isinstance(final_conv, nn.Module)

        bn_groups: list[tuple[str, nn.Module]] = [
            ('stem', self.model.backbone.stem),
            ('stages[0]', self.model.backbone.stages[0]),
            ('stages[1]', self.model.backbone.stages[1]),
            ('stages[2]', self.model.backbone.stages[2]),
            ('stages[3]', self.model.backbone.stages[3]),
            ('final_conv', final_conv),
        ]
        bn_snapshots = self._snapshot_eval_bn_stats(bn_groups)

        self.model.zero_grad()
        thermograms = (
            torch.randn(
                int(self.cfg['batch_size']),
                int(self.cfg['in_channels']),
                int(self.cfg['resize_h']),
                int(self.cfg['resize_w']),
            )
            * 5.0
            + 2.0
        )
        loss = self.model(thermograms).sum()
        loss.backward()

        self._assert_bn_stats_unchanged(bn_snapshots, 'Stage A')
        self._assert_module_frozen(self.model.backbone, 'backbone')
        self._assert_module_active_with_grads(self.model.head, 'head')

    def test_04_stage_b_gradient_mode_and_frozen_bn_immutability(self) -> None:
        """Assert Stage B unfreezes stages[3], final_conv, head and preserves early BN stats."""
        unfreeze_stages = int(self.cfg['unfreeze_stages'])
        self.assertEqual(unfreeze_stages, 1)
        unfreeze_stage_b(self.model, unfreeze_stages=unfreeze_stages)
        assert_stage_b_modes(self.model, unfreeze_stages=unfreeze_stages)

        frozen_modules: list[tuple[str, nn.Module]] = [
            ('stem', self.model.backbone.stem),
            ('stages[0]', self.model.backbone.stages[0]),
            ('stages[1]', self.model.backbone.stages[1]),
            ('stages[2]', self.model.backbone.stages[2]),
        ]
        frozen_bn_snapshots = self._snapshot_eval_bn_stats(frozen_modules)

        self.model.zero_grad()
        thermograms = (
            torch.randn(
                int(self.cfg['batch_size']),
                int(self.cfg['in_channels']),
                int(self.cfg['resize_h']),
                int(self.cfg['resize_w']),
            )
            * 5.0
            + 2.0
        )
        loss = self.model(thermograms).sum()
        loss.backward()

        self._assert_bn_stats_unchanged(frozen_bn_snapshots, 'Stage B')
        for mod_label, frozen_mod in frozen_modules:
            self._assert_module_frozen(frozen_mod, f'backbone.{mod_label}')

        final_conv = self.model.backbone.final_conv
        self.assertIsInstance(final_conv, nn.Module)
        assert isinstance(final_conv, nn.Module)
        self._assert_module_active_with_grads(self.model.backbone.stages[3], 'backbone.stages[3]')
        self._assert_module_active_with_grads(final_conv, 'backbone.final_conv')
        self._assert_module_active_with_grads(self.model.head, 'head')

    def test_05_tripwire_train_footgun_raises_runtime_error(self) -> None:
        """Assert calling model.train() violates Stage A and Stage B tripwires."""
        freeze_backbone(self.model)
        assert_stage_a_modes(self.model)
        self.model.train()
        with self.assertRaises(RuntimeError) as stage_a_ctx:
            assert_stage_a_modes(self.model)
        self.assertIn('Stage A mode violation', str(stage_a_ctx.exception))

        unfreeze_stages = int(self.cfg['unfreeze_stages'])
        unfreeze_stage_b(self.model, unfreeze_stages=unfreeze_stages)
        assert_stage_b_modes(self.model, unfreeze_stages=unfreeze_stages)
        self.model.train()
        with self.assertRaises(RuntimeError) as stage_b_ctx:
            assert_stage_b_modes(self.model, unfreeze_stages=unfreeze_stages)
        self.assertIn('Stage B mode violation', str(stage_b_ctx.exception))

    def test_06_stage_b_peak_vram_and_adamw_step(self) -> None:
        """Assert Stage B forward + backward + AdamW at batch=16 stays below 3.5 GB."""
        if not torch.cuda.is_available():
            logging.info(
                'CUDA unavailable; executing FastViT-SA12 Stage B AdamW CPU fallback verification.'
            )
            self._run_stage_b_adamw_step(
                device=torch.device('cpu'),
                use_amp=False,
                pretrained=False,
            )
            return

        use_amp = bool(self.cfg['use_amp'])
        precision_label = 'FP16 AMP' if use_amp else 'FP32'
        peak_gb = self._run_stage_b_adamw_step(
            device=torch.device('cuda'),
            use_amp=use_amp,
            pretrained=bool(self.cfg['pretrained']),
        )
        assert peak_gb is not None
        logging.info(
            'FastViT-SA12 peak CUDA memory (pretrained=%s, %s, batch=%d, Stage B AdamW): %.3f GB',
            self.cfg['pretrained'],
            precision_label,
            self.cfg['batch_size'],
            peak_gb,
        )
        self.assertLess(
            peak_gb,
            VRAM_THRESHOLD_GB,
            f'Peak CUDA memory ({peak_gb:.3f} GB) exceeded {VRAM_THRESHOLD_GB} GB limit.',
        )


if __name__ == '__main__':
    unittest.main()
