"""Contract tests for config.yaml Phase 2 Swin/FastViT schemas and ThermalDataset."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import os
import subprocess
import sys
import unittest
from unittest import mock

import numpy as np
import torch
import torchvision.transforms.v2.functional as TF
from torchvision.transforms import InterpolationMode
import yaml

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import src.datasets.thermal_dataset as thermal_dataset_mod
from src.datasets.thermal_dataset import (
    CLASS_INDEX_MAP,
    SEVERITY_MAP,
    ThermalDataset,
    build_tta_transforms,
)

EVAL_OUTPUT_KEYS = (
    'test_report',
    'test_preds',
    'subject_report',
    'anti_mirror_json',
    'cm_plot',
    'cm_tta_avg_plot',
    'cm_tta_per_view_plot',
)

FORBIDDEN_FLIP_SUBSTRINGS = ('hflip', 'vflip', 'horizontal_flip', 'vertical_flip')


@dataclass(frozen=True)
class PhaseConfigExpectation:
    """Expected schema values for a Phase 2 sibling config block."""

    phase_key: str
    model: str
    resize_hw: tuple[int, int]
    padding: tuple[int, int, int, int]
    drop_last: bool
    out_root: str


PHASE_EXPECTATIONS = (
    PhaseConfigExpectation(
        phase_key='phase2_swin',
        model='swin_tiny_patch4_window7_224.ms_in1k',
        resize_hw=(224, 112),
        padding=(56, 56, 0, 0),
        drop_last=False,
        out_root='outputs/phase2_swin',
    ),
    PhaseConfigExpectation(
        phase_key='phase2_1_swin',
        model='swin_tiny_patch4_window7_224.ms_in1k',
        resize_hw=(224, 112),
        padding=(56, 56, 0, 0),
        drop_last=False,
        out_root='outputs/phase2_1_swin',
    ),
    PhaseConfigExpectation(
        phase_key='phase2_fastvit',
        model='fastvit_sa12.apple_in1k',
        resize_hw=(256, 128),
        padding=(0, 0, 0, 0),
        drop_last=True,
        out_root='outputs/phase2_fastvit',
    ),
)


@contextmanager
def _override_phase_cfg(phase_key: str, overrides: dict[str, object]) -> Iterator[None]:
    """Temporarily override keys inside the loaded module config dictionary."""
    with mock.patch.dict(thermal_dataset_mod._CFG[phase_key], overrides):
        yield


class TestPhase2SwinFastViTConfigAndDataset(unittest.TestCase):
    """Behavior tests at the public config.yaml and ThermalDataset seams."""

    def setUp(self) -> None:
        """Load config.yaml and resolve the preprocessing manifest path."""
        config_path = os.path.join(PROJECT_ROOT, 'config.yaml')
        with open(config_path) as config_file:
            self.cfg_all = yaml.safe_load(config_file)
        self.manifest_path = os.path.join(
            PROJECT_ROOT,
            self.cfg_all['phase0_outputs']['preprocessing_manifest'],
        )

    def _assert_architecture_and_input(
        self, phase_cfg: dict, spec: PhaseConfigExpectation
    ) -> None:
        """Verify architecture and input geometry keys in a phase config block."""
        self.assertEqual(phase_cfg['model'], spec.model)
        self.assertIs(phase_cfg['pretrained'], True)
        self.assertEqual(phase_cfg['num_classes'], 3)
        self.assertEqual(phase_cfg['dropout'], 0.3)
        self.assertEqual(phase_cfg['unfreeze_stages'], 1)
        self.assertEqual(phase_cfg['in_channels'], 3)
        self.assertEqual((phase_cfg['resize_h'], phase_cfg['resize_w']), spec.resize_hw)
        actual_padding = (
            phase_cfg['pad_left'],
            phase_cfg['pad_right'],
            phase_cfg['pad_top'],
            phase_cfg['pad_bottom'],
        )
        self.assertEqual(actual_padding, spec.padding)
        self.assertIs(phase_cfg['normalize_mean_std'], False)

    def _assert_schedule_and_loader(
        self, phase_cfg: dict, expected_drop_last: bool
    ) -> None:
        """Verify optimization schedule and DataLoader settings in a phase config block."""
        self.assertEqual(phase_cfg['stage_a_epochs'], 8)
        self.assertEqual(phase_cfg['stage_b_epochs'], 45)
        self.assertEqual(phase_cfg['optimizer'], 'adamw')
        self.assertAlmostEqual(phase_cfg['lr_stage_a'], 1.0e-3)
        self.assertAlmostEqual(phase_cfg['lr_stage_b'], 1.0e-4)
        self.assertAlmostEqual(phase_cfg['weight_decay_stage_a'], 1.0e-4)
        self.assertAlmostEqual(phase_cfg['weight_decay_stage_b'], 1.0e-2)
        self.assertAlmostEqual(phase_cfg['max_grad_norm'], 1.0)
        self.assertEqual(phase_cfg['scheduler'], 'cosine')
        self.assertAlmostEqual(phase_cfg['eta_min'], 1.0e-6)
        self.assertEqual(phase_cfg['batch_size'], 16)
        self.assertEqual(phase_cfg['num_workers'], 2)
        self.assertIs(phase_cfg['pin_memory'], True)
        self.assertIs(phase_cfg['drop_last'], expected_drop_last)

    def _assert_augmentation_loss_and_tta(self, phase_key: str, phase_cfg: dict) -> None:
        """Verify augmentation, ordinal loss, TTA, and forbidden key absences."""
        self.assertEqual(phase_cfg['augment_rotation_deg'], 10)
        self.assertAlmostEqual(phase_cfg['augment_translate'], 0.05)
        self.assertAlmostEqual(phase_cfg['augment_scale_min'], 0.95)
        self.assertAlmostEqual(phase_cfg['augment_scale_max'], 1.05)
        self.assertAlmostEqual(phase_cfg['augment_erasing_p'], 0.1)
        self.assertAlmostEqual(phase_cfg['augment_erasing_scale_min'], 0.02)
        self.assertAlmostEqual(phase_cfg['augment_erasing_scale_max'], 0.05)
        self.assertAlmostEqual(phase_cfg['augment_erasing_ratio_min'], 0.3)
        self.assertAlmostEqual(phase_cfg['augment_erasing_ratio_max'], 3.3)
        self.assertEqual(phase_cfg['augment_erasing_value'], 0)
        self.assertAlmostEqual(phase_cfg['augment_noise_std'], 0.01)

        for key_name in phase_cfg:
            lowered = key_name.lower()
            self.assertNotIn('mcnemar', lowered, f'Unexpected McNemar key in {phase_key}: {key_name}')
            for flip_token in FORBIDDEN_FLIP_SUBSTRINGS:
                self.assertNotIn(flip_token, lowered, f'Forbidden flip key in {phase_key}: {key_name}')

        self.assertAlmostEqual(phase_cfg['ordinal_under_penalty'], 2.0)
        self.assertAlmostEqual(phase_cfg['ordinal_over_penalty'], 1.0)
        self.assertEqual(phase_cfg['tta_n_augments'], 8)
        self.assertEqual(phase_cfg['tta_rotation_deg'], 5)
        self.assertAlmostEqual(phase_cfg['tta_translate'], 0.03)
        self.assertAlmostEqual(phase_cfg['tta_scale_min'], 0.97)
        self.assertAlmostEqual(phase_cfg['tta_scale_max'], 1.03)

    def _assert_outputs(self, phase_cfg: dict, expected_out_root: str) -> None:
        """Verify checkpoint, log, and segregated evaluation output paths."""
        top_output_keys = (
            'out_checkpoint_best',
            'out_checkpoint_best_stage_a',
            'out_checkpoint_best_stage_b',
            'out_checkpoint_last',
            'out_metrics_log',
            'out_curves_plot',
            'out_tensorboard_dir',
        )
        for out_key in top_output_keys:
            out_path = phase_cfg[out_key]
            self.assertFalse(os.path.isabs(out_path))
            self.assertTrue(out_path.startswith(f'{expected_out_root}/'), f'{out_key}={out_path}')

        eval_outputs = phase_cfg['eval_outputs']
        for ckpt_scope in ('overall', 'stage_a', 'stage_b'):
            self.assertIn(ckpt_scope, eval_outputs)
            scope_outputs = eval_outputs[ckpt_scope]
            for eval_key in EVAL_OUTPUT_KEYS:
                eval_path = scope_outputs[eval_key]
                self.assertFalse(os.path.isabs(eval_path))
                self.assertTrue(
                    eval_path.startswith(f'{expected_out_root}/'),
                    f'{ckpt_scope}.{eval_key}={eval_path}',
                )
                if ckpt_scope in ('stage_a', 'stage_b'):
                    self.assertIn(f'/{ckpt_scope}/', eval_path)
                else:
                    self.assertNotIn('/stage_a/', eval_path)
                    self.assertNotIn('/stage_b/', eval_path)

    def test_01_existing_config_blocks_intact(self) -> None:
        """Verify pre-existing config.yaml sections and locked fields remain intact."""
        expected_existing = (
            'seed',
            'data',
            'tci',
            'preprocessing',
            'training',
            'phase0_outputs',
            'phase1_0',
            'phase1_1',
            'phase1_2',
            'phase2',
            'phase3',
        )
        for block_key in expected_existing:
            self.assertIn(block_key, self.cfg_all)

        self.assertEqual(self.cfg_all['seed'], 42)
        self.assertEqual(self.cfg_all['phase1_0']['num_classes'], 6)
        self.assertEqual(self.cfg_all['phase1_1']['model'], 'efficientnet_b0_v2')
        self.assertEqual(self.cfg_all['phase1_2']['model'], 'efficientnet_b0_v3')
        self.assertEqual(self.cfg_all['phase2']['model'], 'vit_tiny_patch16_224')
        self.assertEqual(
            self.cfg_all['phase3']['out_checkpoint_best'],
            'outputs/phase3_hybrid/checkpoints/phase3_best_val_f1.pth',
        )

    def test_02_swin_and_fastvit_config_schemas(self) -> None:
        """Verify phase2_swin, phase2_1_swin, and phase2_fastvit config schemas."""
        for spec in PHASE_EXPECTATIONS:
            with self.subTest(phase_key=spec.phase_key):
                self.assertIn(spec.phase_key, self.cfg_all)
                phase_cfg = self.cfg_all[spec.phase_key]
                self._assert_architecture_and_input(phase_cfg, spec)
                self._assert_schedule_and_loader(phase_cfg, spec.drop_last)
                self._assert_augmentation_loss_and_tta(spec.phase_key, phase_cfg)
                self._assert_outputs(phase_cfg, spec.out_root)
                if spec.phase_key == 'phase2_1_swin':
                    self.assertAlmostEqual(phase_cfg['drop_path_rate'], 0.2)
                    self.assertEqual(phase_cfg['pool_type'], 'masked_concat')
                    self.assertEqual(phase_cfg['head_type'], 'bottleneck')
                    self.assertEqual(phase_cfg['head_bottleneck_dim'], 256)
                    self.assertAlmostEqual(phase_cfg['head_dropout_1'], 0.4)
                    self.assertAlmostEqual(phase_cfg['head_dropout_2'], 0.3)
                    self.assertEqual(phase_cfg['unfreeze_top_blocks'], 1)
                    self.assertAlmostEqual(phase_cfg['lr_stage_b_backbone'], 2.0e-5)
                    self.assertAlmostEqual(phase_cfg['lr_stage_b_head'], 1.0e-4)
                elif spec.phase_key == 'phase2_swin':
                    self.assertNotIn('lr_stage_b_backbone', phase_cfg)
                    self.assertNotIn('lr_stage_b_head', phase_cfg)
                    self.assertNotIn('unfreeze_top_blocks', phase_cfg)

    def test_03_swin_and_fastvit_dataset_outputs_and_masks(self) -> None:
        """Verify 2_swin, 2_1_swin, and 2_fastvit yield expected shapes, masks, and 3-class labels."""
        phase_cases = [
            ('2_swin', (3, 224, 112)),
            ('2_1_swin', (3, 224, 112)),
            ('2_fastvit', (3, 256, 128)),
        ]
        expected_split_counts = {'train': 232, 'val': 50, 'test': 52}

        for phase_name, expected_shape in phase_cases:
            for split_name, expected_len in expected_split_counts.items():
                with self.subTest(phase=phase_name, split=split_name):
                    dataset = ThermalDataset(
                        split=split_name,
                        manifest_path=self.manifest_path,
                        augment=True,
                        phase=phase_name,
                    )
                    self.assertEqual(len(dataset), expected_len)
                    self.assertEqual(dataset.augment, split_name == 'train')

                    img, label = dataset[0]
                    self.assertEqual(img.dtype, torch.float32)
                    self.assertEqual(tuple(img.shape), expected_shape)
                    self.assertGreaterEqual(float(img.min().item()), 0.0)
                    self.assertLessEqual(float(img.max().item()), 1.0)
                    expected_label = SEVERITY_MAP[dataset.df.iloc[0]['model_class']]
                    self.assertEqual(label, expected_label)
                    self.assertIn(label, (0, 1, 2))

                    if split_name != 'train':
                        raw_path = os.path.join(PROJECT_ROOT, dataset.df.iloc[0]['array_output'])
                        raw_arr = np.load(raw_path)
                        mask_orig = torch.from_numpy((raw_arr > 0.0).astype(np.float32)).unsqueeze(0)
                        mask_resized = TF.resize(
                            mask_orig,
                            size=[expected_shape[1], expected_shape[2]],
                            interpolation=InterpolationMode.NEAREST,
                        ).squeeze(0)
                        bg_mask = mask_resized == 0.0
                        self.assertTrue(torch.any(bg_mask))
                        self.assertTrue(torch.all(img[:, bg_mask] == 0.0))
                        self.assertTrue(torch.equal(img[0], img[1]))
                        self.assertTrue(torch.equal(img[0], img[2]))

                        img_repeat, label_repeat = dataset[0]
                        self.assertTrue(torch.equal(img, img_repeat))
                        self.assertEqual(label, label_repeat)

    def test_04_legacy_phases_backward_compatible(self) -> None:
        """Preserve shapes and label mappings for phases 1_0, 1_1, 1_2, and 2."""
        ds_10 = ThermalDataset('test', self.manifest_path, augment=False, phase='1_0')
        img_10, lbl_10 = ds_10[0]
        self.assertEqual(tuple(img_10.shape), (3, 224, 112))
        self.assertEqual(lbl_10, CLASS_INDEX_MAP[ds_10.df.iloc[0]['model_class']])

        for legacy_phase in ('1_1', '1_2', '2'):
            ds_legacy = ThermalDataset('test', self.manifest_path, augment=False, phase=legacy_phase)
            img_legacy, lbl_legacy = ds_legacy[0]
            self.assertEqual(tuple(img_legacy.shape), (3, 224, 112))
            self.assertEqual(lbl_legacy, SEVERITY_MAP[ds_legacy.df.iloc[0]['model_class']])

    def test_05_invalid_phase_and_split_raise_value_error(self) -> None:
        """Reject unsupported phase or split strings with ValueError."""
        with self.assertRaises(ValueError):
            ThermalDataset('test', self.manifest_path, phase='9_invalid')
        with self.assertRaises(ValueError):
            ThermalDataset('dev', self.manifest_path, phase='2_swin')

    def test_06_config_driven_in_channels(self) -> None:
        """Read in_channels from config with default 3 and support 1-channel output."""
        ds_default = ThermalDataset('test', self.manifest_path, augment=False, phase='2')
        self.assertEqual(ds_default.in_channels, 3)

        with _override_phase_cfg('phase2_swin', {'in_channels': 1}):
            ds_1ch = ThermalDataset('test', self.manifest_path, augment=False, phase='2_swin')
            self.assertEqual(ds_1ch.in_channels, 1)
            img_1ch, _ = ds_1ch[0]
            self.assertEqual(tuple(img_1ch.shape), (1, 224, 112))

        with _override_phase_cfg('phase2_fastvit', {'in_channels': 0}):
            with self.assertRaises(ValueError):
                ThermalDataset('test', self.manifest_path, augment=False, phase='2_fastvit')

    def test_07_normalize_mean_std_locked_false(self) -> None:
        """Read normalize_mean_std from config and reject True to protect 0.0 masking."""
        ds_swin = ThermalDataset('test', self.manifest_path, augment=False, phase='2_swin')
        self.assertIs(ds_swin.normalize_mean_std, False)

        with _override_phase_cfg('phase2_swin', {'normalize_mean_std': True}):
            with self.assertRaises(ValueError):
                ThermalDataset('test', self.manifest_path, augment=False, phase='2_swin')

    def test_08_tta_transforms_preserve_swin_and_fastvit_shapes(self) -> None:
        """Verify build_tta_transforms accepts Swin, Swin 2.1, and FastViT config blocks."""
        for phase_name, cfg_key, expected_shape in (
            ('2_swin', 'phase2_swin', (3, 224, 112)),
            ('2_1_swin', 'phase2_1_swin', (3, 224, 112)),
            ('2_fastvit', 'phase2_fastvit', (3, 256, 128)),
        ):
            dataset = ThermalDataset('test', self.manifest_path, augment=False, phase=phase_name)
            img_orig, _ = dataset[0]
            tta_transform = build_tta_transforms(self.cfg_all[cfg_key])
            img_tta = tta_transform(img_orig)
            self.assertEqual(tuple(img_tta.shape), expected_shape)

    def test_09_module_entrypoint_logs_all_six_phases(self) -> None:
        """Verify python src/datasets/thermal_dataset.py logs verified shapes for all phases."""
        proc = subprocess.run(
            [sys.executable, 'src/datasets/thermal_dataset.py'],
            capture_output=True,
            text=True,
            cwd=PROJECT_ROOT,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        combined_output = proc.stdout + proc.stderr
        for expected_token in (
            'ThermalDataset [test] phase=1_0:',
            'ThermalDataset [test] phase=1_1:',
            'ThermalDataset [test] phase=1_2:',
            'ThermalDataset [test] phase=2:',
            'ThermalDataset [test] phase=2_swin:',
            'ThermalDataset [test] phase=2_1_swin:',
            'ThermalDataset [test] phase=2_fastvit:',
            'torch.Size([3, 224, 112])',
            'torch.Size([3, 256, 128])',
        ):
            self.assertIn(expected_token, combined_output)


if __name__ == '__main__':
    unittest.main()
