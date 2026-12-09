"""Unit and integration tests for Phase 2 Swin-Tiny and FastViT-SA12 evaluation."""

import copy
import json
import os
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING, cast
import unittest
from unittest.mock import patch

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
import yaml

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.datasets.thermal_dataset import CLASS_NAMES_3, SEVERITY_MAP  # noqa: E402
from src.evaluate import (  # noqa: E402
    build_phase2_benchmark_model,
    evaluate_tta_views,
    parse_args,
    resolve_checkpoint_scopes,
    run_phase2_benchmark_evaluation,
)

if TYPE_CHECKING:
    from src.models.swin_tiny import SwinTinyThermal


class TestEvaluateSwinFastViT(unittest.TestCase):
    """Behavior tests at the public seams of src.evaluate for Swin and FastViT."""

    def setUp(self) -> None:
        """Load project config.yaml for phase2_swin and phase2_fastvit tests."""
        with open(os.path.join(PROJECT_ROOT, 'config.yaml')) as config_file:
            self.cfg_all = yaml.safe_load(config_file)

    def test_01_cli_flags_and_checkpoint_scope_resolution(self) -> None:
        """Parse --phase and --checkpoint flags with default 'all' and preserve legacy flags."""
        args_swin = parse_args(['--phase', 'phase2_swin'])
        self.assertEqual(args_swin.phase, 'phase2_swin')
        self.assertEqual(args_swin.checkpoint, 'all')

        args_swin_21 = parse_args(['--phase', 'phase2_1_swin'])
        self.assertEqual(args_swin_21.phase, 'phase2_1_swin')
        self.assertEqual(args_swin_21.checkpoint, 'all')

        args_fastvit = parse_args(['--phase', 'phase2_fastvit', '--checkpoint', 'stage_b'])
        self.assertEqual(args_fastvit.phase, 'phase2_fastvit')
        self.assertEqual(args_fastvit.checkpoint, 'stage_b')

        args_legacy = parse_args(['--phase', 'phase1_2', '--use-tta', '--use-prob-ensemble'])
        self.assertEqual(args_legacy.phase, 'phase1_2')
        self.assertTrue(args_legacy.use_tta)
        self.assertTrue(args_legacy.use_prob_ensemble)

        self.assertEqual(resolve_checkpoint_scopes('all'), ['overall', 'stage_a', 'stage_b'])
        self.assertEqual(resolve_checkpoint_scopes('overall'), ['overall'])
        self.assertEqual(resolve_checkpoint_scopes('stage_a'), ['stage_a'])
        self.assertEqual(resolve_checkpoint_scopes('stage_b'), ['stage_b'])
        with self.assertRaises(ValueError):
            resolve_checkpoint_scopes('invalid')

        help_res = subprocess.run(
            [sys.executable, 'src/evaluate.py', '--help'],
            capture_output=True,
            text=True,
            cwd=PROJECT_ROOT,
        )
        self.assertEqual(help_res.returncode, 0)
        self.assertIn('--checkpoint', help_res.stdout)
        self.assertIn('phase2_swin', help_res.stdout)
        self.assertIn('phase2_1_swin', help_res.stdout)
        self.assertIn('phase2_fastvit', help_res.stdout)

    def test_02_build_phase2_benchmark_model_dispatch(self) -> None:
        """Build SwinTinyThermal (2.0 & 2.1) and FastViTThermal cleanly from config.yaml."""
        swin_cfg = dict(self.cfg_all['phase2_swin'])
        swin_cfg['pretrained'] = False
        swin_raw = build_phase2_benchmark_model('phase2_swin', swin_cfg)
        self.assertIsInstance(swin_raw, nn.Module)
        self.assertEqual(type(swin_raw).__name__, 'SwinTinyThermal')
        swin_model = cast('SwinTinyThermal', swin_raw)
        self.assertEqual(swin_model.pool_type, 'gap')
        self.assertEqual(swin_model.head_type, 'linear')
        self.assertEqual((swin_model.pad_left, swin_model.pad_right), (56, 56))
        out_swin = swin_model(torch.randn(2, 3, swin_cfg['resize_h'], swin_cfg['resize_w']))
        self.assertEqual(out_swin.shape, (2, 3))

        swin21_cfg = dict(self.cfg_all['phase2_1_swin'])
        swin21_cfg['pretrained'] = False
        swin21_raw = build_phase2_benchmark_model('phase2_1_swin', swin21_cfg)
        self.assertIsInstance(swin21_raw, nn.Module)
        self.assertEqual(type(swin21_raw).__name__, 'SwinTinyThermal')
        swin21_model = cast('SwinTinyThermal', swin21_raw)
        self.assertEqual(swin21_model.pool_type, 'masked_concat')
        self.assertEqual(swin21_model.head_type, 'bottleneck')
        self.assertAlmostEqual(float(swin21_model.drop_path_rate or 0.0), 0.2, places=6)
        head_first_linear = list(swin21_model.head.children())[1]
        self.assertIsInstance(head_first_linear, nn.Linear)
        assert isinstance(head_first_linear, nn.Linear)
        self.assertEqual((head_first_linear.in_features, head_first_linear.out_features), (1536, 256))
        out_swin21 = swin21_model(
            torch.randn(2, 3, swin21_cfg['resize_h'], swin21_cfg['resize_w'])
        )
        self.assertEqual(out_swin21.shape, (2, 3))

        fastvit_cfg = dict(self.cfg_all['phase2_fastvit'])
        fastvit_cfg['pretrained'] = False
        fastvit_model = build_phase2_benchmark_model('phase2_fastvit', fastvit_cfg)
        self.assertIsInstance(fastvit_model, nn.Module)
        self.assertEqual(type(fastvit_model).__name__, 'FastViTThermal')
        self.assertEqual((fastvit_model.pad_left, fastvit_model.pad_right), (0, 0))
        out_fastvit = fastvit_model(torch.randn(2, 3, fastvit_cfg['resize_h'], fastvit_cfg['resize_w']))
        self.assertEqual(out_fastvit.shape, (2, 3))

        with self.assertRaises(ValueError):
            build_phase2_benchmark_model('phase2', self.cfg_all['phase2'])

    def test_03_evaluate_tta_views_deterministic_and_amp_respecting(self) -> None:
        """Run seeded TTA once per image returning prob-avg and pooled per-view predictions."""

        class _ViewSpyModel(nn.Module):
            """Deterministic spy model recording TTA batches and autocast status."""

            def __init__(self) -> None:
                """Initialize spy buffers and dummy parameter."""
                super().__init__()
                self.recorded_batches: list[torch.Tensor] = []
                self.autocast_states: list[bool] = []
                self.dummy = nn.Parameter(torch.zeros(1))

            def forward(self, thermogram: torch.Tensor) -> torch.Tensor:
                """Record inputs and autocast flag, then return crafted view logits."""
                self.recorded_batches.append(thermogram.detach().cpu().clone())
                self.autocast_states.append(torch.is_autocast_enabled())
                batch_n = thermogram.shape[0]
                logits = torch.zeros((batch_n, 3), dtype=torch.float32, device=thermogram.device)
                # Craft view logits: view 0 strongly favors class 0 (prob ~0.91);
                # views 1..3 favor class 1; views 4..7 favor class 2.
                # Mean prob still favors class 0, while 7/8 individual views favor 1 or 2.
                logits[0, 0] = 3.0
                if batch_n > 4:
                    logits[1:4, 1] = 0.5
                    logits[4:, 2] = 0.5
                return logits

        # Use non-symmetric plantar-like shapes so rotation/affine alters views 1..7
        images = torch.zeros((3, 3, 64, 32), dtype=torch.float32)
        images[:, :, 16:48, 8:24] = 0.8
        labels = torch.tensor([0, 1, 2], dtype=torch.long)
        dataset = TensorDataset(images, labels)

        phase_cfg = self.cfg_all['phase2_fastvit']
        n_aug = int(phase_cfg['tta_n_augments'])
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        spy_a = _ViewSpyModel().to(device)
        avg_a, view_labels_a, view_preds_a = evaluate_tta_views(
            model=spy_a,
            dataset=dataset,
            phase_cfg=phase_cfg,
            seed=int(self.cfg_all['seed']),
            device=device,
            use_amp=False,
        )

        self.assertEqual(avg_a, [0, 0, 0])
        self.assertEqual(len(avg_a), len(dataset))
        self.assertEqual(len(view_preds_a), len(dataset) * n_aug)
        self.assertEqual(len(view_labels_a), len(dataset) * n_aug)
        self.assertEqual(view_labels_a, [0] * n_aug + [1] * n_aug + [2] * n_aug)
        expected_one_sample_views = [0, 1, 1, 1, 2, 2, 2, 2]
        self.assertEqual(view_preds_a, expected_one_sample_views * 3)
        self.assertFalse(any(spy_a.autocast_states))
        self.assertFalse(spy_a.training)

        # View 0 must be bit-exact original image; views 1..7 must vary
        for idx, batch in enumerate(spy_a.recorded_batches):
            self.assertEqual(tuple(batch.shape), (n_aug, 3, 64, 32))
            self.assertTrue(torch.equal(batch[0], images[idx]))

        # Repeat with identical seed -> identical augmented views
        spy_b = _ViewSpyModel().to(device)
        avg_b, view_labels_b, view_preds_b = evaluate_tta_views(
            model=spy_b,
            dataset=dataset,
            phase_cfg=phase_cfg,
            seed=int(self.cfg_all['seed']),
            device=device,
            use_amp=False,
        )
        self.assertEqual(avg_a, avg_b)
        self.assertEqual(view_labels_a, view_labels_b)
        self.assertEqual(view_preds_a, view_preds_b)
        for batch_a, batch_b in zip(spy_a.recorded_batches, spy_b.recorded_batches):
            self.assertTrue(torch.equal(batch_a, batch_b))

        # Different seed -> views 1..7 change while view 0 remains exact original
        spy_c = _ViewSpyModel().to(device)
        evaluate_tta_views(
            model=spy_c,
            dataset=dataset,
            phase_cfg=phase_cfg,
            seed=int(self.cfg_all['seed']) + 77,
            device=device,
            use_amp=bool(device.type == 'cuda'),
        )
        if device.type == 'cuda':
            self.assertTrue(all(spy_c.autocast_states))
        any_diff = any(
            not torch.equal(batch_a[1:], batch_c[1:])
            for batch_a, batch_c in zip(spy_a.recorded_batches, spy_c.recorded_batches)
        )
        self.assertTrue(any_diff)

    def _make_temp_phase_cfg(
        self,
        tmpdir: str,
        phase: str,
    ) -> dict:
        """Clone config.yaml with phase checkpoint and eval_outputs redirected to tmpdir."""
        cfg_copy = copy.deepcopy(self.cfg_all)
        phase_cfg = cfg_copy[phase]
        phase_cfg['pretrained'] = False
        phase_cfg['num_workers'] = 0

        ckpt_dir = os.path.join(tmpdir, phase, 'checkpoints')
        metrics_dir = os.path.join(tmpdir, phase, 'metrics')
        plots_dir = os.path.join(tmpdir, phase, 'plots')
        os.makedirs(ckpt_dir, exist_ok=True)

        phase_cfg['out_checkpoint_best'] = os.path.join(ckpt_dir, 'best_overall.pth')
        phase_cfg['out_checkpoint_best_stage_a'] = os.path.join(ckpt_dir, 'best_stage_a.pth')
        phase_cfg['out_checkpoint_best_stage_b'] = os.path.join(ckpt_dir, 'best_stage_b.pth')

        for scope in ('overall', 'stage_a', 'stage_b'):
            sub_m = metrics_dir if scope == 'overall' else os.path.join(metrics_dir, scope)
            sub_p = plots_dir if scope == 'overall' else os.path.join(plots_dir, scope)
            phase_cfg['eval_outputs'][scope] = {
                'test_report': os.path.join(sub_m, f'{phase}_{scope}_report.csv'),
                'test_preds': os.path.join(sub_m, f'{phase}_{scope}_preds.csv'),
                'subject_report': os.path.join(sub_m, f'{phase}_{scope}_subject.csv'),
                'anti_mirror_json': os.path.join(sub_m, f'{phase}_{scope}_anti_mirror.json'),
                'cm_plot': os.path.join(sub_p, f'{phase}_{scope}_cm.png'),
                'cm_tta_avg_plot': os.path.join(sub_p, f'{phase}_{scope}_cm_tta_avg.png'),
                'cm_tta_per_view_plot': os.path.join(sub_p, f'{phase}_{scope}_cm_tta_per_view.png'),
            }
        return cfg_copy

    def _save_dummy_checkpoint(
        self,
        phase: str,
        phase_cfg: dict,
        path: str,
        epoch: int,
        stage: str,
        val_wf1: float,
    ) -> None:
        """Create and save a valid un-pretrained checkpoint matching train_phase2_* format."""
        model = build_phase2_benchmark_model(phase, phase_cfg)
        torch.save(
            {
                'epoch': epoch,
                'stage': stage,
                'val_weighted_f1': val_wf1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': {},
            },
            path,
        )

    def _assert_no_mcnemar_artifacts(self, root_dir: str) -> None:
        """Assert no McNemar output files exist anywhere inside root_dir."""
        for _, _, files in os.walk(root_dir):
            for fname in files:
                self.assertNotIn('mcnemar', fname.lower())

    def test_04_single_checkpoint_evaluation_outputs_isolation_and_no_mcnemar(self) -> None:
        """Verify 52-foot evaluation, segregated outputs, TTA isolation, and zero McNemar."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_copy = self._make_temp_phase_cfg(tmpdir, 'phase2_swin')
            phase_cfg = cfg_copy['phase2_swin']
            self._save_dummy_checkpoint(
                'phase2_swin',
                phase_cfg,
                phase_cfg['out_checkpoint_best'],
                epoch=20,
                stage='B',
                val_wf1=0.75,
            )

            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            results = run_phase2_benchmark_evaluation(
                cfg_all=cfg_copy,
                phase='phase2_swin',
                checkpoint_arg='overall',
                device=device,
            )
            self.assertIn('overall', results)

            eval_out = phase_cfg['eval_outputs']['overall']
            for key, path in eval_out.items():
                self.assertTrue(os.path.exists(path), f'Missing output {key} at {path}')
                self.assertGreater(os.path.getsize(path), 0, f'Empty output {key}')

            self._assert_no_mcnemar_artifacts(tmpdir)

            preds_df = pd.read_csv(eval_out['test_preds'])
            self.assertEqual(len(preds_df), 52)
            self.assertEqual(
                list(preds_df.columns),
                ['subject_id', 'side', 'true_6class', 'true_3class', 'predicted_3class'],
            )
            manifest_df = pd.read_csv(
                os.path.join(PROJECT_ROOT, cfg_copy['phase0_outputs']['preprocessing_manifest'])
            )
            test_manifest = manifest_df[manifest_df['split'] == 'test'].reset_index(drop=True)
            self.assertEqual(preds_df['subject_id'].tolist(), test_manifest['subject_id'].tolist())
            self.assertEqual(preds_df['side'].tolist(), test_manifest['side'].tolist())
            expected_true_3 = [
                CLASS_NAMES_3[SEVERITY_MAP[cls_name]] for cls_name in test_manifest['model_class']
            ]
            self.assertEqual(preds_df['true_3class'].tolist(), expected_true_3)

            subj_df = pd.read_csv(eval_out['subject_report'])
            self.assertEqual(len(subj_df), 26)

            report_df = pd.read_csv(eval_out['test_report'])
            self.assertEqual(
                report_df['class'].tolist(),
                ['Healthy', 'Low_Severity', 'High_Severity', 'accuracy', 'macro avg', 'weighted avg'],
            )

            with open(eval_out['anti_mirror_json']) as f_json:
                summary = json.load(f_json)
            self.assertEqual(summary['phase'], 'phase2_swin')
            self.assertEqual(summary['checkpoint_scope'], 'overall')
            self.assertEqual(summary['checkpoint_epoch'], 20)
            self.assertIn('Stage B', summary['stage_provenance'])
            self.assertEqual(summary['total_test_feet'], 52)
            self.assertEqual(summary['total_test_subjects'], 26)
            self.assertIn('anti_mirror_balanced_gate', summary)
            self.assertIn('beats_phase1_1_baseline_gate', summary)
            self.assertNotIn('anti_mirror_check_passed', summary)
            single_acc = (preds_df['true_3class'] == preds_df['predicted_3class']).mean()
            self.assertAlmostEqual(summary['test_accuracy'], float(single_acc), places=5)

            # Strict TTA isolation check: adversarial TTA outputs must NOT alter scalar metrics
            with open(eval_out['cm_tta_avg_plot'], 'rb') as f_png:
                original_tta_avg_bytes = f_png.read()
            n_aug = int(phase_cfg['tta_n_augments'])
            first_pred = CLASS_NAMES_3.index(preds_df['predicted_3class'].iloc[0])
            diff_cls = (first_pred + 1) % len(CLASS_NAMES_3)
            adv_avg = [diff_cls] * 52
            adv_view_labels = [
                SEVERITY_MAP[cls_name]
                for cls_name in test_manifest['model_class']
                for _ in range(n_aug)
            ]
            adv_view_preds = [diff_cls] * (52 * n_aug)

            with patch(
                'src.evaluate.evaluate_tta_views',
                return_value=(adv_avg, adv_view_labels, adv_view_preds),
            ):
                run_phase2_benchmark_evaluation(
                    cfg_all=cfg_copy,
                    phase='phase2_swin',
                    checkpoint_arg='overall',
                    device=device,
                )

            with open(eval_out['anti_mirror_json']) as f_json2:
                summary_after = json.load(f_json2)
            self.assertEqual(summary, summary_after)
            preds_df_after = pd.read_csv(eval_out['test_preds'])
            pd.testing.assert_frame_equal(preds_df, preds_df_after)
            with open(eval_out['cm_tta_avg_plot'], 'rb') as f_png2:
                self.assertNotEqual(original_tta_avg_bytes, f_png2.read())

    def test_05_checkpoint_all_fastvit_and_error_guards(self) -> None:
        """Evaluate --checkpoint all for FastViT-SA12 and verify guards on missing/invalid inputs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_copy = self._make_temp_phase_cfg(tmpdir, 'phase2_fastvit')
            phase_cfg = cfg_copy['phase2_fastvit']

            # Missing checkpoint must raise FileNotFoundError before writing artifacts
            with self.assertRaises(FileNotFoundError):
                run_phase2_benchmark_evaluation(
                    cfg_all=cfg_copy,
                    phase='phase2_fastvit',
                    checkpoint_arg='all',
                    device=torch.device('cpu'),
                )

            self._save_dummy_checkpoint(
                'phase2_fastvit',
                phase_cfg,
                phase_cfg['out_checkpoint_best'],
                epoch=30,
                stage='B',
                val_wf1=0.82,
            )
            self._save_dummy_checkpoint(
                'phase2_fastvit',
                phase_cfg,
                phase_cfg['out_checkpoint_best_stage_a'],
                epoch=5,
                stage='A',
                val_wf1=0.68,
            )
            self._save_dummy_checkpoint(
                'phase2_fastvit',
                phase_cfg,
                phase_cfg['out_checkpoint_best_stage_b'],
                epoch=30,
                stage='B',
                val_wf1=0.82,
            )

            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            results = run_phase2_benchmark_evaluation(
                cfg_all=cfg_copy,
                phase='phase2_fastvit',
                checkpoint_arg='all',
                device=device,
            )
            self.assertEqual(list(results.keys()), ['overall', 'stage_a', 'stage_b'])

            expected_epochs = {'overall': 30, 'stage_a': 5, 'stage_b': 30}
            expected_stages = {'overall': 'Stage B', 'stage_a': 'Stage A', 'stage_b': 'Stage B'}
            for scope in ('overall', 'stage_a', 'stage_b'):
                eval_out = phase_cfg['eval_outputs'][scope]
                for key, path in eval_out.items():
                    self.assertTrue(os.path.exists(path), f'Missing {scope}.{key}: {path}')
                    self.assertGreater(os.path.getsize(path), 0)
                with open(eval_out['anti_mirror_json']) as f_json:
                    summary = json.load(f_json)
                self.assertEqual(summary['phase'], 'phase2_fastvit')
                self.assertEqual(summary['checkpoint_scope'], scope)
                self.assertEqual(summary['checkpoint_epoch'], expected_epochs[scope])
                self.assertIn(expected_stages[scope], summary['stage_provenance'])

            self._assert_no_mcnemar_artifacts(tmpdir)

            # Corrupt manifest row count (< 52 test rows) must trigger alignment AssertionError
            manifest_df = pd.read_csv(
                os.path.join(PROJECT_ROOT, cfg_copy['phase0_outputs']['preprocessing_manifest'])
            )
            bad_manifest_path = os.path.join(tmpdir, 'bad_manifest.csv')
            bad_test_indices = manifest_df[manifest_df['split'] == 'test'].index[:5]
            manifest_df.drop(index=bad_test_indices).to_csv(bad_manifest_path, index=False)
            cfg_copy['phase0_outputs']['preprocessing_manifest'] = bad_manifest_path
            with self.assertRaises(AssertionError):
                run_phase2_benchmark_evaluation(
                    cfg_all=cfg_copy,
                    phase='phase2_fastvit',
                    checkpoint_arg='stage_a',
                    device=device,
                )

    def _assert_checkpoint_all_cm_totals(
        self,
        phase: str,
        epoch_by_scope: dict[str, int],
    ) -> dict[str, dict]:
        """Run main() with --checkpoint all and verify 52/52/416 CM totals and metadata."""
        from src import evaluate as eval_mod  # noqa: E402

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_copy = self._make_temp_phase_cfg(tmpdir, phase)
            phase_cfg = cfg_copy[phase]
            stage_by_scope = {'overall': 'B', 'stage_a': 'A', 'stage_b': 'B'}
            ckpt_keys = {
                'overall': 'out_checkpoint_best',
                'stage_a': 'out_checkpoint_best_stage_a',
                'stage_b': 'out_checkpoint_best_stage_b',
            }
            for scope, ckpt_key in ckpt_keys.items():
                self._save_dummy_checkpoint(
                    phase,
                    phase_cfg,
                    phase_cfg[ckpt_key],
                    epoch=epoch_by_scope[scope],
                    stage=stage_by_scope[scope],
                    val_wf1=0.77,
                )

            recorded_cms: list[tuple[str | None, int, tuple[int, ...]]] = []
            orig_save_cm = eval_mod.save_confusion_matrix

            def _spy_save_cm(cm, out_path, label_names, title=None):
                """Record CM title, total sample count, and shape before plotting."""
                recorded_cms.append((title, int(cm.sum()), tuple(cm.shape)))
                return orig_save_cm(cm, out_path, label_names, title=title)

            with (
                patch.object(sys, 'argv', ['src/evaluate.py', '--phase', phase]),
                patch('src.evaluate.yaml.safe_load', return_value=cfg_copy),
                patch('src.evaluate.save_confusion_matrix', side_effect=_spy_save_cm),
            ):
                eval_mod.main()

            self.assertEqual(len(recorded_cms), 9)
            for scope_idx in range(3):
                std_cm, tta_avg_cm, tta_view_cm = recorded_cms[scope_idx * 3 : (scope_idx + 1) * 3]
                self.assertIn('Standard Test CM', std_cm[0] or '')
                self.assertEqual((std_cm[1], std_cm[2]), (52, (3, 3)))
                self.assertIn('Prob-Averaged TTA CM', tta_avg_cm[0] or '')
                self.assertEqual((tta_avg_cm[1], tta_avg_cm[2]), (52, (3, 3)))
                self.assertIn('n=416 views: 52 feet x 8 TTA', tta_view_cm[0] or '')
                self.assertEqual((tta_view_cm[1], tta_view_cm[2]), (416, (3, 3)))

            expected_stages = {'overall': 'Stage B', 'stage_a': 'Stage A', 'stage_b': 'Stage B'}
            summaries: dict[str, dict] = {}
            for scope in ('overall', 'stage_a', 'stage_b'):
                eval_out = phase_cfg['eval_outputs'][scope]
                for key, path in eval_out.items():
                    self.assertTrue(os.path.exists(path), f'Missing {scope}.{key}: {path}')
                    self.assertGreater(os.path.getsize(path), 0)
                with open(eval_out['anti_mirror_json']) as f_json:
                    summary = json.load(f_json)
                self.assertEqual(summary['phase'], phase)
                self.assertEqual(summary['checkpoint_scope'], scope)
                self.assertEqual(summary['checkpoint_epoch'], epoch_by_scope[scope])
                self.assertIn(expected_stages[scope], summary['stage_provenance'])
                self.assertEqual(summary['total_test_feet'], 52)
                self.assertEqual(summary['total_test_subjects'], 26)
                summaries[scope] = summary

            self._assert_no_mcnemar_artifacts(tmpdir)
            return summaries

    def test_06_main_cli_default_all_and_cm_sample_totals(self) -> None:
        """Verify main() default --checkpoint all and exact 52/52/416 CM matrix totals."""
        self._assert_checkpoint_all_cm_totals(
            'phase2_fastvit',
            {'overall': 22, 'stage_a': 3, 'stage_b': 22},
        )

    def test_07_legacy_phases_unaffected(self) -> None:
        """Verify legacy phase1_0, phase1_1, phase1_2, and phase2 evaluation paths work unchanged."""
        from models.efficientnet import (  # noqa: E402
            build_efficientnet_b0,
            build_efficientnet_b0_v2,
            build_efficientnet_b0_v3,
        )
        from models.vit_tiny import build_vit_tiny  # noqa: E402
        from src import evaluate as eval_mod  # noqa: E402

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_copy = copy.deepcopy(self.cfg_all)
            legacy_builders = {
                'phase1_0': lambda pcfg: build_efficientnet_b0(
                    num_classes=pcfg['num_classes'], pretrained=False
                ),
                'phase1_1': lambda pcfg: build_efficientnet_b0_v2(
                    num_classes=pcfg['num_classes'], pretrained=False, cfg=pcfg
                ),
                'phase1_2': lambda pcfg: build_efficientnet_b0_v3(
                    num_classes=pcfg['num_classes'], pretrained=False, cfg=pcfg
                ),
                'phase2': lambda pcfg: build_vit_tiny(
                    num_classes=pcfg['num_classes'],
                    pretrained=False,
                    dropout=pcfg['dropout'],
                    pad_width=(pcfg['pad_left'], pcfg['pad_right']),
                ),
            }

            for phase_name, builder_fn in legacy_builders.items():
                phase_cfg = cfg_copy[phase_name]
                phase_cfg['num_workers'] = 0
                phase_dir = os.path.join(tmpdir, phase_name)
                os.makedirs(phase_dir, exist_ok=True)
                ckpt_path = os.path.join(phase_dir, 'best.pth')
                legacy_model = builder_fn(phase_cfg)
                torch.save(
                    {'epoch': 10, 'model_state_dict': legacy_model.state_dict()},
                    ckpt_path,
                )
                phase_cfg['out_checkpoint_best'] = ckpt_path
                phase_cfg['out_cm_plot'] = os.path.join(phase_dir, 'cm.png')
                phase_cfg['out_test_report'] = os.path.join(phase_dir, 'report.csv')
                phase_cfg['out_test_preds'] = os.path.join(phase_dir, 'preds.csv')
                if 'out_subject_report' in phase_cfg:
                    phase_cfg['out_subject_report'] = os.path.join(phase_dir, 'subject.csv')
                if 'out_curves_plot' in phase_cfg:
                    phase_cfg['out_curves_plot'] = os.path.join(phase_dir, 'curves.png')
                if 'out_metrics_log' in phase_cfg:
                    phase_cfg['out_metrics_log'] = os.path.join(phase_dir, 'missing_log.csv')
                if 'out_anti_mirror_json' in phase_cfg:
                    phase_cfg['out_anti_mirror_json'] = os.path.join(phase_dir, 'anti_mirror.json')
                if 'out_mcnemar_json' in phase_cfg:
                    phase_cfg['out_mcnemar_json'] = os.path.join(phase_dir, 'mcnemar.json')

            for phase_name in ('phase1_0', 'phase1_1', 'phase1_2', 'phase2'):
                with self.subTest(phase=phase_name):
                    with (
                        patch.object(sys, 'argv', ['src/evaluate.py', '--phase', phase_name]),
                        patch('src.evaluate.yaml.safe_load', return_value=cfg_copy),
                    ):
                        eval_mod.main()
                    phase_cfg = cfg_copy[phase_name]
                    self.assertTrue(os.path.exists(phase_cfg['out_cm_plot']))
                    self.assertTrue(os.path.exists(phase_cfg['out_test_report']))
                    self.assertTrue(os.path.exists(phase_cfg['out_test_preds']))

            with open(cfg_copy['phase2']['out_anti_mirror_json']) as f_json:
                p2_summary = json.load(f_json)
            self.assertIn('anti_mirror_check_passed', p2_summary)
            self.assertTrue(os.path.exists(cfg_copy['phase2']['out_mcnemar_json']))

    def test_08_phase2_1_swin_checkpoint_all_evaluation_and_cm_totals(self) -> None:
        """Evaluate --phase phase2_1_swin --checkpoint all with Swin 2.1 head/pooling and 3 CMs."""
        self._assert_checkpoint_all_cm_totals(
            'phase2_1_swin',
            {'overall': 24, 'stage_a': 6, 'stage_b': 24},
        )


if __name__ == '__main__':
    unittest.main()
