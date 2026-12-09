"""Unit and integration tests for Phase 2 Swin-Tiny training pipeline."""

import copy
import math
import os
import subprocess
import sys
import tempfile
from typing import Sized, cast
import unittest

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.swin_tiny import (  # noqa: E402
    SwinTinyThermal,
    assert_stage_a_modes,
    assert_stage_b_modes,
    build_swin_tiny,
    freeze_backbone,
)
from src.train_phase2_swin import (  # noqa: E402
    _worker_init_fn,
    build_dataloaders,
    build_optimizer,
    build_scheduler,
    compute_3class_weights,
    evaluate,
    parse_args,
    restore_stage_modes,
    run_training,
    train_one_epoch,
    verify_split_counts,
)
from src.utils.losses import OrdinalWeightedCELoss  # noqa: E402


class TestTrainPhase2Swin(unittest.TestCase):
    """Behavior tests at the public seams of src.train_phase2_swin."""

    def setUp(self) -> None:
        """Load project config and preprocessing manifest path."""
        with open(os.path.join(PROJECT_ROOT, 'config.yaml')) as config_file:
            self.cfg_all = yaml.safe_load(config_file)
        self.cfg = self.cfg_all['phase2_swin']
        self.manifest_path = os.path.join(
            PROJECT_ROOT,
            self.cfg_all['phase0_outputs']['preprocessing_manifest'],
        )

    def _build_swin(self, dropout: float | None = None) -> SwinTinyThermal:
        """Instantiate un-pretrained SwinTinyThermal from phase2_swin config."""
        return build_swin_tiny(
            model_name=self.cfg['model'],
            num_classes=int(self.cfg['num_classes']),
            pretrained=False,
            dropout=float(self.cfg['dropout']) if dropout is None else dropout,
            pad_width=(int(self.cfg['pad_left']), int(self.cfg['pad_right'])),
            pad_height=(int(self.cfg['pad_top']), int(self.cfg['pad_bottom'])),
        )

    def test_01_verify_split_counts_and_build_dataloaders(self) -> None:
        """Verify locked split counts and isolated train/val DataLoader construction."""
        counts = verify_split_counts(self.manifest_path)
        self.assertEqual(counts, {'train': 232, 'val': 50, 'test': 52})

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_manifest = os.path.join(tmpdir, 'bad_manifest.csv')
            pd.DataFrame({'split': ['train', 'val']}).to_csv(bad_manifest, index=False)
            with self.assertRaises(AssertionError):
                verify_split_counts(bad_manifest)

        train_loader, val_loader = build_dataloaders(
            manifest_path=self.manifest_path,
            cfg=self.cfg,
            phase='2_swin',
        )
        self.assertEqual(len(cast(Sized, train_loader.dataset)), 232)
        self.assertEqual(len(cast(Sized, val_loader.dataset)), 50)
        self.assertEqual(train_loader.batch_size, int(self.cfg['batch_size']))
        self.assertEqual(train_loader.drop_last, bool(self.cfg['drop_last']))
        self.assertEqual(train_loader.num_workers, int(self.cfg['num_workers']))
        self.assertEqual(train_loader.pin_memory, bool(self.cfg['pin_memory']))
        self.assertIsNotNone(train_loader.worker_init_fn)
        self.assertEqual(val_loader.batch_size, int(self.cfg['batch_size']))
        self.assertFalse(val_loader.drop_last)

        _worker_init_fn(0)
        _worker_init_fn(1)

    def test_02_compute_3class_weights(self) -> None:
        """Compute balanced 3-class weights from train split counts (62/60/110)."""
        weights = compute_3class_weights(
            self.manifest_path,
            num_classes=int(self.cfg['num_classes']),
        )
        self.assertIsInstance(weights, torch.Tensor)
        self.assertEqual(weights.dtype, torch.float32)
        self.assertEqual(weights.shape, (3,))
        self.assertTrue(torch.isfinite(weights).all())

        self.assertAlmostEqual(weights[0].item(), 232.0 / (3.0 * 62.0), places=5)
        self.assertAlmostEqual(weights[1].item(), 232.0 / (3.0 * 60.0), places=5)
        self.assertAlmostEqual(weights[2].item(), 232.0 / (3.0 * 110.0), places=5)

    def test_03_build_optimizer_and_scheduler_dispatch(self) -> None:
        """Dispatch AdamW/Adam on trainable params only, and CosineAnnealingLR."""
        model = self._build_swin()
        freeze_backbone(model)

        opt_adamw = build_optimizer(
            model=model,
            optimizer_name=str(self.cfg['optimizer']),
            lr=float(self.cfg['lr_stage_a']),
            weight_decay=float(self.cfg['weight_decay_stage_a']),
        )
        self.assertIsInstance(opt_adamw, torch.optim.AdamW)
        self.assertEqual(len(opt_adamw.param_groups), 1)
        self.assertEqual(len(opt_adamw.param_groups[0]['params']), 2)
        self.assertAlmostEqual(opt_adamw.param_groups[0]['lr'], 1.0e-3)
        self.assertAlmostEqual(opt_adamw.param_groups[0]['weight_decay'], 1.0e-4)

        opt_adam = build_optimizer(model, 'adam', lr=1.0e-4, weight_decay=1.0e-2)
        self.assertIsInstance(opt_adam, torch.optim.Adam)
        self.assertNotIsInstance(opt_adam, torch.optim.AdamW)

        with self.assertRaises(ValueError):
            build_optimizer(model, 'sgd', lr=1.0e-3, weight_decay=0.0)

        scheduler = build_scheduler(
            optimizer=opt_adamw,
            scheduler_name=str(self.cfg['scheduler']),
            total_epochs=int(self.cfg['stage_a_epochs']),
            eta_min=float(self.cfg['eta_min']),
        )
        self.assertIsInstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
        assert isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
        self.assertEqual(scheduler.T_max, 8)
        self.assertAlmostEqual(scheduler.eta_min, 1.0e-6)

        with self.assertRaises(ValueError):
            build_scheduler(opt_adamw, 'step', total_epochs=8, eta_min=1.0e-6)

    def test_04_restore_stage_modes_and_tripwire_compliance(self) -> None:
        """Restore Stage A and Stage B modes cleanly after eval() or train()."""
        model = self._build_swin()
        unfreeze_stages = int(self.cfg['unfreeze_stages'])

        model.eval()
        restore_stage_modes(model, stage='A', unfreeze_stages=unfreeze_stages)
        assert_stage_a_modes(model)

        model.train()
        restore_stage_modes(model, stage='A', unfreeze_stages=unfreeze_stages)
        assert_stage_a_modes(model)

        model.eval()
        restore_stage_modes(model, stage='B', unfreeze_stages=unfreeze_stages)
        assert_stage_b_modes(model, unfreeze_stages=unfreeze_stages)

        with self.assertRaises(ValueError):
            restore_stage_modes(model, stage='C', unfreeze_stages=unfreeze_stages)

    def test_05_train_one_epoch_and_evaluate(self) -> None:
        """Execute Stage A/B train_one_epoch with AMP/AdamW and evaluate metrics."""
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        use_amp = bool(self.cfg['use_amp']) and (device.type == 'cuda')
        model = self._build_swin(dropout=0.0).to(device)

        images = torch.randn(4, 3, int(self.cfg['resize_h']), int(self.cfg['resize_w']))
        targets = torch.tensor([0, 1, 2, 1], dtype=torch.long)
        loader = DataLoader(TensorDataset(images, targets), batch_size=2, shuffle=False)

        weights = torch.ones(int(self.cfg['num_classes']), dtype=torch.float32, device=device)
        criterion = OrdinalWeightedCELoss(
            class_weights=weights,
            under_penalty=float(self.cfg['ordinal_under_penalty']),
            over_penalty=float(self.cfg['ordinal_over_penalty']),
        )
        criterion_plain = nn.CrossEntropyLoss()
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

        unfreeze_stages = int(self.cfg['unfreeze_stages'])
        restore_stage_modes(model, stage='A', unfreeze_stages=unfreeze_stages)
        assert_stage_a_modes(model)
        opt_a = build_optimizer(
            model,
            str(self.cfg['optimizer']),
            lr=float(self.cfg['lr_stage_a']),
            weight_decay=float(self.cfg['weight_decay_stage_a']),
        )
        ord_loss_a, plain_loss_a, acc_a = train_one_epoch(
            model=model,
            loader=loader,
            criterion=criterion,
            criterion_plain=criterion_plain,
            optimizer=opt_a,
            scaler=scaler,
            stage='A',
            device=device,
            use_amp=use_amp,
            max_grad_norm=float(self.cfg['max_grad_norm']),
        )
        self.assertGreater(ord_loss_a, 0.0)
        self.assertGreater(plain_loss_a, 0.0)
        self.assertTrue(0.0 <= acc_a <= 1.0)

        val_loss, val_acc, val_wf1, val_mf1, low_rec, high_rec = evaluate(
            model=model,
            loader=loader,
            criterion_plain=criterion_plain,
            device=device,
            use_amp=use_amp,
        )
        self.assertGreater(val_loss, 0.0)
        self.assertTrue(0.0 <= val_acc <= 1.0)
        self.assertTrue(0.0 <= val_wf1 <= 1.0)
        self.assertTrue(0.0 <= val_mf1 <= 1.0)
        self.assertTrue(0.0 <= low_rec <= 100.0)
        self.assertTrue(0.0 <= high_rec <= 100.0)

        restore_stage_modes(model, stage='B', unfreeze_stages=unfreeze_stages)
        assert_stage_b_modes(model, unfreeze_stages=unfreeze_stages)
        opt_b = build_optimizer(
            model,
            str(self.cfg['optimizer']),
            lr=float(self.cfg['lr_stage_b']),
            weight_decay=float(self.cfg['weight_decay_stage_b']),
        )
        ord_loss_b, plain_loss_b, acc_b = train_one_epoch(
            model=model,
            loader=loader,
            criterion=criterion,
            criterion_plain=criterion_plain,
            optimizer=opt_b,
            scaler=scaler,
            stage='B',
            device=device,
            use_amp=use_amp,
            max_grad_norm=float(self.cfg['max_grad_norm']),
        )
        self.assertGreater(ord_loss_b, 0.0)
        self.assertGreater(plain_loss_b, 0.0)
        self.assertTrue(0.0 <= acc_b <= 1.0)

    def test_06_non_finite_loss_raises_runtime_error(self) -> None:
        """Raise RuntimeError before backpropagation if loss is NaN or Inf."""
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        use_amp = bool(self.cfg['use_amp']) and (device.type == 'cuda')
        model = self._build_swin(dropout=0.0).to(device)

        class NanCriterion(nn.Module):
            """Minimal criterion returning NaN to verify finite-loss guard."""

            def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
                """Return a scalar NaN tensor linked to logits."""
                return logits.sum() * 0.0 + float('nan')

        images = torch.randn(2, 3, int(self.cfg['resize_h']), int(self.cfg['resize_w']))
        targets = torch.tensor([0, 1], dtype=torch.long)
        loader = DataLoader(TensorDataset(images, targets), batch_size=2, shuffle=False)

        restore_stage_modes(model, stage='A', unfreeze_stages=int(self.cfg['unfreeze_stages']))
        opt = build_optimizer(model, str(self.cfg['optimizer']), lr=1e-3, weight_decay=1e-4)
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

        with self.assertRaises(RuntimeError) as ctx:
            train_one_epoch(
                model=model,
                loader=loader,
                criterion=NanCriterion(),  # type: ignore[arg-type]
                criterion_plain=nn.CrossEntropyLoss(),
                optimizer=opt,
                scaler=scaler,
                stage='A',
                device=device,
                use_amp=use_amp,
                max_grad_norm=float(self.cfg['max_grad_norm']),
            )
        self.assertIn('Non-finite loss encountered', str(ctx.exception))

    def test_07_run_training_end_to_end_smoke(self) -> None:
        """Run 1+1 epoch smoke training into a temp directory and verify all artifacts."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_copy = copy.deepcopy(self.cfg_all)
            swin_cfg = cfg_copy['phase2_swin']
            swin_cfg['pretrained'] = False
            swin_cfg['stage_a_epochs'] = 1
            swin_cfg['stage_b_epochs'] = 1
            swin_cfg['out_checkpoint_best'] = os.path.join(tmpdir, 'checkpoints', 'best.pth')
            swin_cfg['out_checkpoint_best_stage_a'] = os.path.join(
                tmpdir, 'checkpoints', 'best_a.pth'
            )
            swin_cfg['out_checkpoint_best_stage_b'] = os.path.join(
                tmpdir, 'checkpoints', 'best_b.pth'
            )
            swin_cfg['out_checkpoint_last'] = os.path.join(tmpdir, 'checkpoints', 'last.pth')
            swin_cfg['out_metrics_log'] = os.path.join(tmpdir, 'metrics', 'log.csv')
            swin_cfg['out_curves_plot'] = os.path.join(tmpdir, 'plots', 'curves.png')
            swin_cfg['out_tensorboard_dir'] = os.path.join(tmpdir, 'tensorboard')

            summary = run_training(cfg_copy)

            expected_keys = {
                'epoch',
                'stage',
                'val_weighted_f1',
                'model_state_dict',
                'optimizer_state_dict',
            }
            ckpt_a = torch.load(
                swin_cfg['out_checkpoint_best_stage_a'],
                map_location='cpu',
                weights_only=False,
            )
            ckpt_b = torch.load(
                swin_cfg['out_checkpoint_best_stage_b'],
                map_location='cpu',
                weights_only=False,
            )
            ckpt_best = torch.load(
                swin_cfg['out_checkpoint_best'],
                map_location='cpu',
                weights_only=False,
            )
            ckpt_last = torch.load(
                swin_cfg['out_checkpoint_last'],
                map_location='cpu',
                weights_only=False,
            )
            for ckpt in (ckpt_a, ckpt_b, ckpt_best, ckpt_last):
                self.assertTrue(expected_keys.issubset(ckpt.keys()))

            self.assertEqual((ckpt_a['epoch'], ckpt_a['stage']), (1, 'A'))
            self.assertEqual((ckpt_b['epoch'], ckpt_b['stage']), (2, 'B'))
            self.assertEqual((ckpt_last['epoch'], ckpt_last['stage']), (2, 'B'))

            expected_best_wf1 = max(ckpt_a['val_weighted_f1'], ckpt_b['val_weighted_f1'])
            self.assertAlmostEqual(ckpt_best['val_weighted_f1'], expected_best_wf1, places=6)
            self.assertAlmostEqual(summary['best_val_wf1_overall'], expected_best_wf1, places=6)

            log_df = pd.read_csv(swin_cfg['out_metrics_log'])
            self.assertEqual(len(log_df), 2)
            self.assertEqual(list(log_df['epoch']), [1, 2])
            self.assertEqual(list(log_df['stage']), ['A', 'B'])
            self.assertEqual(float(log_df.iloc[0]['lr_backbone']), 0.0)
            self.assertGreater(float(log_df.iloc[1]['lr_backbone']), 0.0)
            for col in (
                'train_loss',
                'train_loss_unweighted',
                'val_loss',
                'val_weighted_f1',
                'low_severity_recall_pct',
                'high_severity_recall_pct',
            ):
                self.assertIn(col, log_df.columns)

            self.assertGreater(os.path.getsize(swin_cfg['out_curves_plot']), 0)
            tb_files = os.listdir(swin_cfg['out_tensorboard_dir'])
            self.assertTrue(any('tfevents' in name for name in tb_files))

    def test_08_parse_args_and_phase_cli_support(self) -> None:
        """Parse --phase defaulting to phase2_swin and supporting phase2_1_swin."""
        default_args = parse_args([])
        self.assertEqual(default_args.phase, 'phase2_swin')

        opt_args = parse_args(['--phase', 'phase2_1_swin'])
        self.assertEqual(opt_args.phase, 'phase2_1_swin')

        with self.assertRaises(SystemExit):
            parse_args(['--phase', 'phase2_fastvit'])

        help_res = subprocess.run(
            [sys.executable, 'src/train_phase2_swin.py', '--help'],
            capture_output=True,
            text=True,
            cwd=PROJECT_ROOT,
        )
        self.assertEqual(help_res.returncode, 0)
        self.assertIn('--phase', help_res.stdout)
        self.assertIn('phase2_swin', help_res.stdout)
        self.assertIn('phase2_1_swin', help_res.stdout)

    def _build_swin_from_cfg(self, swin_cfg: dict) -> SwinTinyThermal:
        """Instantiate un-pretrained SwinTinyThermal from a phase config dictionary."""
        return build_swin_tiny(
            model_name=swin_cfg['model'],
            num_classes=int(swin_cfg['num_classes']),
            pretrained=False,
            dropout=float(swin_cfg['dropout']),
            pad_width=(int(swin_cfg['pad_left']), int(swin_cfg['pad_right'])),
            pad_height=(int(swin_cfg['pad_top']), int(swin_cfg['pad_bottom'])),
            pool_type=str(swin_cfg.get('pool_type', 'gap')),
            head_type=str(swin_cfg.get('head_type', 'linear')),
            head_bottleneck_dim=swin_cfg.get('head_bottleneck_dim'),
            head_dropout_1=swin_cfg.get('head_dropout_1'),
            head_dropout_2=swin_cfg.get('head_dropout_2'),
            drop_path_rate=swin_cfg.get('drop_path_rate'),
        )

    def test_09_differential_lr_optimizer_top_blocks_and_cosine_decay(self) -> None:
        """Construct 2-group Stage B differential LR optimizer with unfreeze_top_blocks=1."""
        cfg_2_1 = self.cfg_all['phase2_1_swin']
        model = self._build_swin_from_cfg(cfg_2_1)

        # Partial differential LR arguments must fail fast
        restore_stage_modes(model, stage='B', unfreeze_stages=1, unfreeze_top_blocks=1)
        assert_stage_b_modes(model, unfreeze_stages=1, unfreeze_top_blocks=1)
        with self.assertRaises(ValueError):
            build_optimizer(model, 'adamw', lr=1e-4, weight_decay=1e-2, lr_backbone=2e-5)
        with self.assertRaises(ValueError):
            build_optimizer(model, 'adamw', lr=1e-4, weight_decay=1e-2, lr_head=1e-4)

        # Differential LR cannot be built in Stage A when backbone has no trainable params
        restore_stage_modes(model, stage='A', unfreeze_stages=1, unfreeze_top_blocks=1)
        with self.assertRaises(ValueError):
            build_optimizer(
                model,
                'adamw',
                lr=1e-3,
                weight_decay=1e-4,
                lr_backbone=2e-5,
                lr_head=1e-4,
            )

        # Stage B differential LR: group 0 = trainable backbone, group 1 = trainable head
        restore_stage_modes(model, stage='B', unfreeze_stages=1, unfreeze_top_blocks=1)
        assert_stage_b_modes(model, unfreeze_stages=1, unfreeze_top_blocks=1)
        optimizer = build_optimizer(
            model=model,
            optimizer_name=str(cfg_2_1['optimizer']),
            lr=float(cfg_2_1['lr_stage_b']),
            weight_decay=float(cfg_2_1['weight_decay_stage_b']),
            lr_backbone=float(cfg_2_1['lr_stage_b_backbone']),
            lr_head=float(cfg_2_1['lr_stage_b_head']),
        )
        self.assertEqual(len(optimizer.param_groups), 2)

        expected_backbone_params = [
            param for param in model.backbone.parameters() if param.requires_grad
        ]
        expected_head_params = [
            param for param in model.head.parameters() if param.requires_grad
        ]
        self.assertEqual(len(optimizer.param_groups[0]['params']), len(expected_backbone_params))
        self.assertEqual(len(optimizer.param_groups[1]['params']), len(expected_head_params))
        self.assertEqual(
            {id(param) for param in optimizer.param_groups[0]['params']},
            {id(param) for param in expected_backbone_params},
        )
        self.assertEqual(
            {id(param) for param in optimizer.param_groups[1]['params']},
            {id(param) for param in expected_head_params},
        )
        self.assertAlmostEqual(optimizer.param_groups[0]['lr'], 2.0e-5, places=9)
        self.assertAlmostEqual(optimizer.param_groups[1]['lr'], 1.0e-4, places=9)
        self.assertAlmostEqual(optimizer.param_groups[0]['weight_decay'], 1.0e-2, places=9)
        self.assertAlmostEqual(optimizer.param_groups[1]['weight_decay'], 1.0e-2, places=9)

        t_max = int(cfg_2_1['stage_b_epochs'])
        eta_min = float(cfg_2_1['eta_min'])
        scheduler = build_scheduler(optimizer, str(cfg_2_1['scheduler']), t_max, eta_min)
        optimizer.step()
        scheduler.step()
        lrs_ep1 = scheduler.get_last_lr()
        expected_bb_ep1 = eta_min + (2.0e-5 - eta_min) * 0.5 * (1.0 + math.cos(math.pi / t_max))
        expected_hd_ep1 = eta_min + (1.0e-4 - eta_min) * 0.5 * (1.0 + math.cos(math.pi / t_max))
        self.assertAlmostEqual(lrs_ep1[0], expected_bb_ep1, places=10)
        self.assertAlmostEqual(lrs_ep1[1], expected_hd_ep1, places=10)

        for _ in range(t_max - 1):
            optimizer.step()
            scheduler.step()
        lrs_end = scheduler.get_last_lr()
        self.assertAlmostEqual(lrs_end[0], eta_min, places=10)
        self.assertAlmostEqual(lrs_end[1], eta_min, places=10)

    def test_10_run_training_phase2_1_swin_diff_lr_smoke(self) -> None:
        """Run 1+2 epoch phase2_1_swin smoke training and verify differential LRs & artifacts."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_copy = copy.deepcopy(self.cfg_all)
            swin_cfg = cfg_copy['phase2_1_swin']
            swin_cfg['pretrained'] = False
            swin_cfg['stage_a_epochs'] = 1
            swin_cfg['stage_b_epochs'] = 2
            swin_cfg['out_checkpoint_best'] = os.path.join(tmpdir, 'checkpoints', 'best.pth')
            swin_cfg['out_checkpoint_best_stage_a'] = os.path.join(
                tmpdir, 'checkpoints', 'best_a.pth'
            )
            swin_cfg['out_checkpoint_best_stage_b'] = os.path.join(
                tmpdir, 'checkpoints', 'best_b.pth'
            )
            swin_cfg['out_checkpoint_last'] = os.path.join(tmpdir, 'checkpoints', 'last.pth')
            swin_cfg['out_metrics_log'] = os.path.join(tmpdir, 'metrics', 'log.csv')
            swin_cfg['out_curves_plot'] = os.path.join(tmpdir, 'plots', 'curves.png')
            swin_cfg['out_tensorboard_dir'] = os.path.join(tmpdir, 'tensorboard')

            summary = run_training(cfg_copy, phase='phase2_1_swin')
            self.assertIn('best_val_wf1_overall', summary)

            # Checkpoint must load strictly into a Swin 2.1 masked_concat + bottleneck model
            eval_model = self._build_swin_from_cfg(swin_cfg)
            ckpt_best = torch.load(
                swin_cfg['out_checkpoint_best'], map_location='cpu', weights_only=False
            )
            eval_model.load_state_dict(ckpt_best['model_state_dict'], strict=True)

            # Stage B checkpoint optimizer must carry 2 parameter groups
            ckpt_b = torch.load(
                swin_cfg['out_checkpoint_best_stage_b'], map_location='cpu', weights_only=False
            )
            self.assertEqual(len(ckpt_b['optimizer_state_dict']['param_groups']), 2)

            log_df = pd.read_csv(swin_cfg['out_metrics_log'])
            self.assertEqual(len(log_df), 3)
            self.assertEqual(list(log_df['stage']), ['A', 'B', 'B'])
            self.assertAlmostEqual(float(log_df.iloc[0]['lr_backbone']), 0.0, places=9)
            # Stage B epoch 1 of 2: cosine halfway between base_lr and eta_min (1e-6)
            self.assertAlmostEqual(float(log_df.iloc[1]['lr_backbone']), 1.05e-5, places=9)
            self.assertAlmostEqual(float(log_df.iloc[1]['lr_head']), 5.05e-5, places=9)
            # Stage B epoch 2 of 2: cosine reaches eta_min (1e-6)
            self.assertAlmostEqual(float(log_df.iloc[2]['lr_backbone']), 1.0e-6, places=9)
            self.assertAlmostEqual(float(log_df.iloc[2]['lr_head']), 1.0e-6, places=9)

            self.assertGreater(os.path.getsize(swin_cfg['out_curves_plot']), 0)
            tb_files = os.listdir(swin_cfg['out_tensorboard_dir'])
            self.assertTrue(any('tfevents' in name for name in tb_files))

            with self.assertRaises(ValueError):
                run_training(cfg_copy, phase='phase2_invalid')


if __name__ == '__main__':
    unittest.main()
