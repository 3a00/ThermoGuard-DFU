"""Unit and integration tests for Phase 2 FastViT-SA12 training pipeline."""

import copy
import os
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

from src.models.fastvit import (  # noqa: E402
    FastViTThermal,
    assert_stage_a_modes,
    assert_stage_b_modes,
    build_fastvit,
    freeze_backbone,
)
from src.train_phase2_fastvit import (  # noqa: E402
    build_dataloaders,
    build_optimizer,
    build_scheduler,
    compute_3class_weights,
    evaluate,
    restore_stage_modes,
    run_training,
    train_one_epoch,
    verify_split_counts,
)
from src.utils.losses import OrdinalWeightedCELoss  # noqa: E402

BatchNormSnapshot = tuple[str, nn.BatchNorm2d, torch.Tensor | None, torch.Tensor | None]


class TestTrainPhase2FastViT(unittest.TestCase):
    """Behavior tests at the public seams of src.train_phase2_fastvit."""

    def setUp(self) -> None:
        """Load project config and preprocessing manifest path."""
        with open(os.path.join(PROJECT_ROOT, 'config.yaml')) as config_file:
            self.cfg_all = yaml.safe_load(config_file)
        self.cfg = self.cfg_all['phase2_fastvit']
        self.manifest_path = os.path.join(
            PROJECT_ROOT,
            self.cfg_all['phase0_outputs']['preprocessing_manifest'],
        )

    def _build_fastvit(self, dropout: float | None = None) -> FastViTThermal:
        """Instantiate un-pretrained FastViTThermal from phase2_fastvit config."""
        return build_fastvit(
            model_name=self.cfg['model'],
            num_classes=int(self.cfg['num_classes']),
            pretrained=False,
            dropout=float(self.cfg['dropout']) if dropout is None else dropout,
            pad_width=(int(self.cfg['pad_left']), int(self.cfg['pad_right'])),
            pad_height=(int(self.cfg['pad_top']), int(self.cfg['pad_bottom'])),
        )

    def _runtime_device_and_amp(self) -> tuple[torch.device, bool]:
        """Resolve test device and config-driven AMP flag."""
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        use_amp = bool(self.cfg['use_amp']) and (device.type == 'cuda')
        return device, use_amp

    def _make_synthetic_loader(self, num_samples: int) -> DataLoader[tuple[torch.Tensor, ...]]:
        """Create a small synthetic TensorDataset DataLoader matching config shape."""
        images = (
            torch.randn(
                num_samples,
                int(self.cfg['in_channels']),
                int(self.cfg['resize_h']),
                int(self.cfg['resize_w']),
            )
            * 5.0
            + 2.0
        )
        targets = torch.arange(num_samples, dtype=torch.long) % int(self.cfg['num_classes'])
        return DataLoader(TensorDataset(images, targets), batch_size=2, shuffle=False)

    def _snapshot_bn_stats(self, modules: list[tuple[str, nn.Module]]) -> list[BatchNormSnapshot]:
        """Capture copies of BatchNorm2d running_mean and running_var buffers."""
        snapshots: list[BatchNormSnapshot] = []
        for label, root_mod in modules:
            for sub_name, sub_mod in root_mod.named_modules():
                if isinstance(sub_mod, nn.BatchNorm2d):
                    mean_copy = sub_mod.running_mean.clone() if sub_mod.running_mean is not None else None
                    var_copy = sub_mod.running_var.clone() if sub_mod.running_var is not None else None
                    snapshots.append((f'{label}.{sub_name}', sub_mod, mean_copy, var_copy))
        self.assertGreater(len(snapshots), 0)
        return snapshots

    def _assert_bn_stats_unchanged(self, snapshots: list[BatchNormSnapshot], context: str) -> None:
        """Assert captured BatchNorm2d running statistics stayed bit-exact."""
        for full_name, bn_mod, mean_before, var_before in snapshots:
            if mean_before is not None and bn_mod.running_mean is not None:
                self.assertTrue(
                    torch.equal(bn_mod.running_mean, mean_before),
                    f'{context} mutated running_mean on {full_name}',
                )
            if var_before is not None and bn_mod.running_var is not None:
                self.assertTrue(
                    torch.equal(bn_mod.running_var, var_before),
                    f'{context} mutated running_var on {full_name}',
                )

    def _assert_stage_epoch_preserves_bn(
        self,
        model: FastViTThermal,
        stage: str,
        lr: float,
        weight_decay: float,
        frozen_modules: list[tuple[str, nn.Module]],
        loader: DataLoader[tuple[torch.Tensor, ...]],
        criterion: OrdinalWeightedCELoss,
        unweighted_criterion: nn.CrossEntropyLoss,
        scaler: torch.amp.GradScaler,
        device: torch.device,
        use_amp: bool,
    ) -> None:
        """Run train_one_epoch and evaluate for one stage and verify frozen BN invariance."""
        unfreeze_stages = int(self.cfg['unfreeze_stages'])
        restore_stage_modes(model, stage=stage, unfreeze_stages=unfreeze_stages)
        if stage == 'A':
            assert_stage_a_modes(model)
        else:
            assert_stage_b_modes(model, unfreeze_stages=unfreeze_stages)

        bn_snapshots = self._snapshot_bn_stats(frozen_modules)
        optimizer = build_optimizer(
            model,
            str(self.cfg['optimizer']),
            lr=lr,
            weight_decay=weight_decay,
        )
        train_metrics = train_one_epoch(
            model=model,
            loader=loader,
            criterion=criterion,
            unweighted_criterion=unweighted_criterion,
            optimizer=optimizer,
            scaler=scaler,
            stage=stage,
            device=device,
            use_amp=use_amp,
            max_grad_norm=float(self.cfg['max_grad_norm']),
        )
        self._assert_bn_stats_unchanged(bn_snapshots, f'Stage {stage} train_one_epoch')
        self.assertGreater(train_metrics.train_loss, 0.0)
        self.assertGreater(train_metrics.train_loss_unweighted, 0.0)
        self.assertTrue(0.0 <= train_metrics.train_acc <= 1.0)

        eval_metrics = evaluate(
            model=model,
            loader=loader,
            unweighted_criterion=unweighted_criterion,
            device=device,
            use_amp=use_amp,
        )
        self._assert_bn_stats_unchanged(bn_snapshots, f'Stage {stage} evaluate')
        self.assertGreater(eval_metrics.val_loss, 0.0)
        self.assertTrue(0.0 <= eval_metrics.val_acc <= 1.0)
        self.assertTrue(0.0 <= eval_metrics.val_wf1 <= 1.0)
        self.assertTrue(0.0 <= eval_metrics.val_mf1 <= 1.0)
        self.assertTrue(0.0 <= eval_metrics.low_rec_pct <= 100.0)
        self.assertTrue(0.0 <= eval_metrics.high_rec_pct <= 100.0)

    def test_01_verify_split_counts_and_build_dataloaders(self) -> None:
        """Verify locked split counts and BatchNorm2d-safe DataLoader construction."""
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
            phase='2_fastvit',
        )
        self.assertEqual(len(cast(Sized, train_loader.dataset)), 232)
        self.assertEqual(len(cast(Sized, val_loader.dataset)), 50)
        self.assertEqual(train_loader.batch_size, int(self.cfg['batch_size']))
        self.assertEqual(train_loader.drop_last, bool(self.cfg['drop_last']))
        self.assertEqual(train_loader.num_workers, int(self.cfg['num_workers']))
        self.assertEqual(train_loader.pin_memory, bool(self.cfg['pin_memory']))
        self.assertIsNotNone(train_loader.worker_init_fn)
        assert train_loader.worker_init_fn is not None
        train_loader.worker_init_fn(0)
        train_loader.worker_init_fn(1)
        self.assertEqual(val_loader.batch_size, int(self.cfg['batch_size']))
        self.assertFalse(val_loader.drop_last)

        cfg_no_drop = copy.deepcopy(self.cfg)
        cfg_no_drop['drop_last'] = False
        alt_train_loader, _ = build_dataloaders(
            manifest_path=self.manifest_path,
            cfg=cfg_no_drop,
            phase='2_fastvit',
        )
        self.assertFalse(alt_train_loader.drop_last)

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

        with tempfile.TemporaryDirectory() as tmpdir:
            missing_cls_manifest = os.path.join(tmpdir, 'missing_cls.csv')
            pd.DataFrame({
                'split': ['train', 'train'],
                'model_class': ['Healthy', 'DM_Grade0'],
            }).to_csv(missing_cls_manifest, index=False)
            with self.assertRaises(ValueError):
                compute_3class_weights(missing_cls_manifest, num_classes=3)

    def test_03_build_optimizer_and_scheduler_dispatch(self) -> None:
        """Dispatch AdamW/Adam on trainable params only, and CosineAnnealingLR."""
        model = self._build_fastvit()
        freeze_backbone(model)

        lr_test = 2.5e-4
        wd_test = 5.0e-3
        opt_adamw = build_optimizer(
            model=model,
            optimizer_name='adamw',
            lr=lr_test,
            weight_decay=wd_test,
        )
        self.assertIsInstance(opt_adamw, torch.optim.AdamW)
        self.assertEqual(len(opt_adamw.param_groups), 1)
        self.assertEqual(len(opt_adamw.param_groups[0]['params']), 2)
        self.assertAlmostEqual(opt_adamw.param_groups[0]['lr'], lr_test)
        self.assertAlmostEqual(opt_adamw.param_groups[0]['weight_decay'], wd_test)

        opt_adam = build_optimizer(model, 'adam', lr=1.0e-4, weight_decay=1.0e-2)
        self.assertIsInstance(opt_adam, torch.optim.Adam)
        self.assertNotIsInstance(opt_adam, torch.optim.AdamW)

        with self.assertRaises(ValueError):
            build_optimizer(model, 'sgd', lr=1.0e-3, weight_decay=0.0)

        t_max_test = 12
        eta_min_test = 2.0e-6
        scheduler = build_scheduler(
            optimizer=opt_adamw,
            scheduler_name='cosine',
            total_epochs=t_max_test,
            eta_min=eta_min_test,
        )
        self.assertIsInstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
        assert isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
        self.assertEqual(scheduler.T_max, t_max_test)
        self.assertAlmostEqual(scheduler.eta_min, eta_min_test)

        with self.assertRaises(ValueError):
            build_scheduler(opt_adamw, 'step', total_epochs=t_max_test, eta_min=eta_min_test)

    def test_04_restore_stage_modes_and_tripwire_compliance(self) -> None:
        """Restore Stage A and Stage B modes cleanly after eval() or train()."""
        model = self._build_fastvit()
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

        model.train()
        restore_stage_modes(model, stage='B', unfreeze_stages=unfreeze_stages)
        assert_stage_b_modes(model, unfreeze_stages=unfreeze_stages)

        with self.assertRaises(ValueError):
            restore_stage_modes(model, stage='C', unfreeze_stages=unfreeze_stages)

    def test_05_train_one_epoch_and_evaluate(self) -> None:
        """Execute Stage A/B train_one_epoch & evaluate while preserving frozen BN stats."""
        device, use_amp = self._runtime_device_and_amp()
        model = self._build_fastvit(dropout=0.0).to(device)
        loader = self._make_synthetic_loader(num_samples=4)

        weights = torch.ones(int(self.cfg['num_classes']), dtype=torch.float32, device=device)
        criterion = OrdinalWeightedCELoss(
            class_weights=weights,
            under_penalty=float(self.cfg['ordinal_under_penalty']),
            over_penalty=float(self.cfg['ordinal_over_penalty']),
        )
        unweighted_criterion = nn.CrossEntropyLoss()
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

        self._assert_stage_epoch_preserves_bn(
            model=model,
            stage='A',
            lr=float(self.cfg['lr_stage_a']),
            weight_decay=float(self.cfg['weight_decay_stage_a']),
            frozen_modules=[('backbone', model.backbone)],
            loader=loader,
            criterion=criterion,
            unweighted_criterion=unweighted_criterion,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
        )

        unfreeze_stages = int(self.cfg['unfreeze_stages'])
        frozen_stage_count = len(model.backbone.stages) - unfreeze_stages
        stage_b_frozen: list[tuple[str, nn.Module]] = [('stem', model.backbone.stem)]
        stage_b_frozen.extend(
            (f'stages[{idx}]', model.backbone.stages[idx])
            for idx in range(frozen_stage_count)
        )
        self._assert_stage_epoch_preserves_bn(
            model=model,
            stage='B',
            lr=float(self.cfg['lr_stage_b']),
            weight_decay=float(self.cfg['weight_decay_stage_b']),
            frozen_modules=stage_b_frozen,
            loader=loader,
            criterion=criterion,
            unweighted_criterion=unweighted_criterion,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
        )
        restore_stage_modes(model, stage='B', unfreeze_stages=unfreeze_stages)
        assert_stage_b_modes(model, unfreeze_stages=unfreeze_stages)

    def test_06_non_finite_loss_raises_runtime_error(self) -> None:
        """Raise RuntimeError before backpropagation if loss is NaN or Inf."""
        device, use_amp = self._runtime_device_and_amp()
        model = self._build_fastvit(dropout=0.0).to(device)
        loader = self._make_synthetic_loader(num_samples=2)

        class NanCriterion(nn.Module):
            """Minimal criterion returning NaN to verify finite-loss guard."""

            def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
                """Return a scalar NaN tensor linked to logits."""
                return logits.sum() * 0.0 + float('nan')

        restore_stage_modes(model, stage='A', unfreeze_stages=int(self.cfg['unfreeze_stages']))
        opt = build_optimizer(
            model,
            str(self.cfg['optimizer']),
            lr=float(self.cfg['lr_stage_a']),
            weight_decay=float(self.cfg['weight_decay_stage_a']),
        )
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

        with self.assertRaises(RuntimeError) as ctx:
            train_one_epoch(
                model=model,
                loader=loader,
                criterion=NanCriterion(),  # type: ignore[arg-type]
                unweighted_criterion=nn.CrossEntropyLoss(),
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
            fastvit_cfg = cfg_copy['phase2_fastvit']
            fastvit_cfg['pretrained'] = False
            fastvit_cfg['stage_a_epochs'] = 1
            fastvit_cfg['stage_b_epochs'] = 1
            fastvit_cfg['out_checkpoint_best'] = os.path.join(tmpdir, 'checkpoints', 'best.pth')
            fastvit_cfg['out_checkpoint_best_stage_a'] = os.path.join(
                tmpdir, 'checkpoints', 'best_a.pth'
            )
            fastvit_cfg['out_checkpoint_best_stage_b'] = os.path.join(
                tmpdir, 'checkpoints', 'best_b.pth'
            )
            fastvit_cfg['out_checkpoint_last'] = os.path.join(tmpdir, 'checkpoints', 'last.pth')
            fastvit_cfg['out_metrics_log'] = os.path.join(tmpdir, 'metrics', 'log.csv')
            fastvit_cfg['out_curves_plot'] = os.path.join(tmpdir, 'plots', 'curves.png')
            fastvit_cfg['out_tensorboard_dir'] = os.path.join(tmpdir, 'tensorboard')

            summary = run_training(cfg_copy)

            expected_keys = {
                'epoch',
                'stage',
                'val_weighted_f1',
                'model_state_dict',
                'optimizer_state_dict',
            }
            ckpt_keys = (
                'out_checkpoint_best_stage_a',
                'out_checkpoint_best_stage_b',
                'out_checkpoint_best',
                'out_checkpoint_last',
            )
            ckpts = {
                key: torch.load(fastvit_cfg[key], map_location='cpu', weights_only=False)
                for key in ckpt_keys
            }
            for ckpt in ckpts.values():
                self.assertTrue(expected_keys.issubset(ckpt.keys()))

            ckpt_a = ckpts['out_checkpoint_best_stage_a']
            ckpt_b = ckpts['out_checkpoint_best_stage_b']
            ckpt_best = ckpts['out_checkpoint_best']
            ckpt_last = ckpts['out_checkpoint_last']

            self.assertEqual((ckpt_a['epoch'], ckpt_a['stage']), (1, 'A'))
            self.assertEqual((ckpt_b['epoch'], ckpt_b['stage']), (2, 'B'))
            self.assertEqual((ckpt_last['epoch'], ckpt_last['stage']), (2, 'B'))

            expected_best_wf1 = max(ckpt_a['val_weighted_f1'], ckpt_b['val_weighted_f1'])
            self.assertAlmostEqual(ckpt_best['val_weighted_f1'], expected_best_wf1, places=6)
            self.assertAlmostEqual(summary['best_val_wf1_overall'], expected_best_wf1, places=6)
            expected_best_ckpt = (
                ckpt_a if ckpt_a['val_weighted_f1'] >= ckpt_b['val_weighted_f1'] else ckpt_b
            )
            self.assertEqual(
                (ckpt_best['epoch'], ckpt_best['stage']),
                (expected_best_ckpt['epoch'], expected_best_ckpt['stage']),
            )

            log_df = pd.read_csv(fastvit_cfg['out_metrics_log'])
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

            self.assertGreater(os.path.getsize(fastvit_cfg['out_curves_plot']), 0)
            tb_files = os.listdir(fastvit_cfg['out_tensorboard_dir'])
            self.assertTrue(any('tfevents' in name for name in tb_files))


if __name__ == '__main__':
    unittest.main()
