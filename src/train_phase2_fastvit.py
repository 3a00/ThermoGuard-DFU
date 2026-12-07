"""Phase 2 FastViT-SA12 Training Script — Hybrid RepMixer + Self-Attention.

Trains FastViTThermal (fastvit_sa12.apple_in1k) on plantar thermogram Severity
Grade classification (Healthy, Low_Severity, High_Severity) using a
config-driven two-stage transfer learning schedule on the locked 1-fold split
(train=232, val=50, test=52).

Key architectural and training loop contracts:
  - Input: [B, 3, 256, 128] from ThermalDataset (phase='2_fastvit'), native 2:1
    aspect ratio yielding an exact stride-32 8x4 Stage 3 attention grid (with
    optional config-driven padding defaulting to 0).
  - Stage A (head warm-up): entire backbone frozen in eval() mode (preserving
    all 74 BatchNorm2d running stats); head trainable in train().
  - Stage B (selective fine-tuning): stem and stages[0..2] frozen in eval()
    mode (true BatchNorm2d freeze on all 64 early BN layers); stages[3],
    final_conv, and head trainable in train().
  - DO NOT call model.train() anywhere in this script. PyTorch's model.train()
    recursively sets training=True on every submodule, corrupting frozen
    BatchNorm2d running stats. Use restore_stage_modes() and
    assert_stage_a_modes() / assert_stage_b_modes() at the top of each epoch.
  - BatchNorm2d safety: training DataLoader reads drop_last from config
    (drop_last=true) to prevent batch-size-1 BatchNorm2d crashes on active layers.
  - Loss: OrdinalWeightedCELoss on train with dynamically computed 3-class
    balanced weights; plain CrossEntropyLoss on val.
  - Checkpoints: saves best_stage_a, best_stage_b, best_overall, and last_epoch.

Usage:
    source venv/bin/activate
    python src/train_phase2_fastvit.py
"""

from contextlib import AbstractContextManager, nullcontext
import csv
from dataclasses import dataclass
import logging
import os
import random
import sys
from typing import Any, Callable, Mapping, NamedTuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import yaml

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if os.path.join(PROJECT_ROOT, 'src') not in sys.path:
    sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

from datasets.thermal_dataset import (  # noqa: E402
    CLASS_NAMES_3,
    SEVERITY_MAP,
    ThermalDataset,
)
from models.fastvit import (  # noqa: E402
    FastViTThermal,
    assert_stage_a_modes,
    assert_stage_b_modes,
    build_fastvit,
    freeze_backbone,
    unfreeze_stage_b,
)
from utils.losses import OrdinalWeightedCELoss  # noqa: E402

CLASS_LOW_SEVERITY_IDX = CLASS_NAMES_3.index('Low_Severity')
CLASS_HIGH_SEVERITY_IDX = CLASS_NAMES_3.index('High_Severity')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    datefmt='%H:%M:%S',
)

DEFAULT_SPLIT_COUNTS: dict[str, int] = {'train': 232, 'val': 50, 'test': 52}


class TrainEpochMetrics(NamedTuple):
    """Training loss and accuracy scalars returned by train_one_epoch."""

    train_loss: float
    train_loss_unweighted: float
    train_acc: float


class EvalMetrics(NamedTuple):
    """Validation scalars returned by evaluate."""

    val_loss: float
    val_acc: float
    val_wf1: float
    val_mf1: float
    low_rec_pct: float
    high_rec_pct: float


def project_path(relative: str) -> str:
    """Resolve a project-relative path to an absolute path."""
    return os.path.join(PROJECT_ROOT, relative)


def load_config() -> dict[str, Any]:
    """Load the project YAML configuration file."""
    with open(project_path('config.yaml')) as config_file:
        return yaml.safe_load(config_file)


def _worker_init_fn(worker_id: int) -> None:
    """Seed each DataLoader worker process uniquely for augmentation diversity."""
    worker_seed = (torch.initial_seed() + worker_id) % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def verify_split_counts(manifest_path: str) -> dict[str, int]:
    """Verify preprocessing manifest split counts match expected sample totals."""
    manifest_df = pd.read_csv(manifest_path)
    split_counts = {
        split_name: int((manifest_df['split'] == split_name).sum())
        for split_name in DEFAULT_SPLIT_COUNTS
    }
    if split_counts != DEFAULT_SPLIT_COUNTS:
        raise AssertionError(
            f'Unexpected split counts: {split_counts} (expected {DEFAULT_SPLIT_COUNTS})'
        )
    logging.info('Dataset split verified: %s', split_counts)
    return split_counts


def build_dataloaders(
    manifest_path: str,
    cfg: Mapping[str, Any],
    phase: str = '2_fastvit',
) -> tuple[DataLoader[Any], DataLoader[Any]]:
    """Construct isolated train and validation DataLoaders from phase config."""
    train_ds = ThermalDataset('train', manifest_path, augment=True, phase=phase)
    val_ds = ThermalDataset('val', manifest_path, augment=False, phase=phase)

    batch_size = int(cfg['batch_size'])
    num_workers = int(cfg['num_workers'])
    pin_memory = bool(cfg['pin_memory'])
    drop_last = bool(cfg['drop_last'])

    train_loader: DataLoader[Any] = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_worker_init_fn,
        drop_last=drop_last,
    )
    val_loader: DataLoader[Any] = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    return train_loader, val_loader


def compute_3class_weights(
    manifest_path: str,
    num_classes: int = 3,
) -> torch.Tensor:
    """Compute balanced 3-class weights from train split sample counts."""
    if num_classes != len(CLASS_NAMES_3):
        raise ValueError(
            f'Expected {len(CLASS_NAMES_3)} severity classes, got {num_classes}'
        )
    manifest_df = pd.read_csv(manifest_path)
    train_df = manifest_df[manifest_df['split'] == 'train']
    counts: dict[int, int] = {cls_idx: 0 for cls_idx in range(num_classes)}
    for _, row in train_df.iterrows():
        counts[SEVERITY_MAP[row['model_class']]] += 1

    n_total = sum(counts.values())
    if n_total == 0:
        raise ValueError(f'No train split samples found in {manifest_path}')
    for cls_idx in range(num_classes):
        if counts[cls_idx] == 0:
            raise ValueError(
                f'Class index {cls_idx} has zero samples in train split; '
                'cannot compute balanced weights.'
            )

    weights = [n_total / (num_classes * counts[cls_idx]) for cls_idx in range(num_classes)]
    logging.info('Train sample counts (Healthy/Low/High): %s', counts)
    for cls_idx, class_name in enumerate(CLASS_NAMES_3):
        logging.info('Class weight: %s (idx=%d) = %.4f', class_name, cls_idx, weights[cls_idx])
    return torch.tensor(weights, dtype=torch.float32)


OPTIMIZER_REGISTRY: dict[str, Any] = {
    'adamw': torch.optim.AdamW,
    'adam': torch.optim.Adam,
}


def build_optimizer(
    model: nn.Module,
    optimizer_name: str,
    lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """Build optimizer from config name over trainable parameters only."""
    key = optimizer_name.strip().lower()
    if key not in OPTIMIZER_REGISTRY:
        supported = ', '.join(sorted(OPTIMIZER_REGISTRY))
        raise ValueError(f"Unsupported optimizer '{optimizer_name}'. Expected one of: {supported}")

    trainable_params = [param for param in model.parameters() if param.requires_grad]
    if not trainable_params:
        raise ValueError('Cannot build optimizer: model has no trainable parameters.')

    optimizer_cls = OPTIMIZER_REGISTRY[key]
    return optimizer_cls(trainable_params, lr=lr, weight_decay=weight_decay)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str,
    total_epochs: int,
    eta_min: float,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Build learning-rate scheduler from config name."""
    key = scheduler_name.strip().lower()
    if key != 'cosine':
        raise ValueError(f"Unsupported scheduler '{scheduler_name}'. Expected 'cosine'.")
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_epochs,
        eta_min=eta_min,
    )


def restore_stage_modes(
    model: FastViTThermal,
    stage: str,
    unfreeze_stages: int = 1,
) -> None:
    """Restore stage-specific train/eval module modes without calling model.train()."""
    if stage == 'A':
        freeze_backbone(model)
    elif stage == 'B':
        unfreeze_stage_b(model, unfreeze_stages=unfreeze_stages)
    else:
        raise ValueError(f"Unknown training stage '{stage}'. Expected 'A' or 'B'.")


def _autocast_context(device: torch.device, use_amp: bool) -> AbstractContextManager[Any]:
    """Return CUDA FP16 autocast context when enabled on CUDA, else nullcontext."""
    if use_amp and device.type == 'cuda':
        return torch.amp.autocast('cuda')
    return nullcontext()


def _backward_and_step(
    model: nn.Module,
    loss: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    amp_enabled: bool,
    clip_grads: bool,
    max_grad_norm: float,
) -> None:
    """Backpropagate loss, optionally clip trainable gradients, and step optimizer."""
    if amp_enabled:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
    else:
        loss.backward()

    if clip_grads:
        torch.nn.utils.clip_grad_norm_(
            [param for param in model.parameters() if param.requires_grad],
            max_norm=max_grad_norm,
        )

    if amp_enabled:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: OrdinalWeightedCELoss,
    unweighted_criterion: nn.CrossEntropyLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    stage: str,
    device: torch.device,
    use_amp: bool,
    max_grad_norm: float,
) -> TrainEpochMetrics:
    """Run one training epoch and return ordinal loss, unweighted loss, and accuracy."""
    amp_enabled = use_amp and (device.type == 'cuda')
    clip_grads = stage == 'B'
    total_ordinal_loss = 0.0
    total_unweighted_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        with _autocast_context(device, use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
            loss_unweighted = unweighted_criterion(logits, labels)

        if not torch.isfinite(loss):
            raise RuntimeError(f'Non-finite loss encountered in Stage {stage}: {loss.item()}')

        _backward_and_step(
            model=model,
            loss=loss,
            optimizer=optimizer,
            scaler=scaler,
            amp_enabled=amp_enabled,
            clip_grads=clip_grads,
            max_grad_norm=max_grad_norm,
        )

        batch_count = images.size(0)
        total_ordinal_loss += float(loss.item()) * batch_count
        total_unweighted_loss += float(loss_unweighted.item()) * batch_count
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += batch_count

    if total == 0:
        raise ValueError('Training DataLoader yielded 0 samples.')

    return TrainEpochMetrics(
        train_loss=total_ordinal_loss / total,
        train_loss_unweighted=total_unweighted_loss / total,
        train_acc=correct / total,
    )


def _class_recall_pct(
    all_labels: list[int],
    all_preds: list[int],
    class_idx: int,
) -> float:
    """Compute per-class recall percentage in [0.0, 100.0]."""
    class_total = sum(label == class_idx for label in all_labels)
    if class_total == 0:
        return 0.0
    class_correct = sum(
        pred == label and label == class_idx
        for pred, label in zip(all_preds, all_labels)
    )
    return 100.0 * class_correct / class_total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader[Any],
    unweighted_criterion: nn.CrossEntropyLoss,
    device: torch.device,
    use_amp: bool,
) -> EvalMetrics:
    """Evaluate model on validation split and return loss, accuracy, F1, and recalls."""
    model.eval()
    total_loss = 0.0
    total = 0
    all_preds: list[int] = []
    all_labels: list[int] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with _autocast_context(device, use_amp):
            logits = model(images)
            loss = unweighted_criterion(logits, labels)

        batch_count = images.size(0)
        total_loss += float(loss.item()) * batch_count
        total += batch_count
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    if total == 0:
        raise ValueError('Validation DataLoader yielded 0 samples.')

    avg_loss = total_loss / total
    acc = sum(pred == label for pred, label in zip(all_preds, all_labels)) / total
    wf1 = float(f1_score(all_labels, all_preds, average='weighted', zero_division=0))
    mf1 = float(f1_score(all_labels, all_preds, average='macro', zero_division=0))
    low_rec = _class_recall_pct(all_labels, all_preds, CLASS_LOW_SEVERITY_IDX)
    high_rec = _class_recall_pct(all_labels, all_preds, CLASS_HIGH_SEVERITY_IDX)
    return EvalMetrics(
        val_loss=avg_loss,
        val_acc=acc,
        val_wf1=wf1,
        val_mf1=mf1,
        low_rec_pct=low_rec,
        high_rec_pct=high_rec,
    )


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch seeds for deterministic execution."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ensure_dirs(cfg: Mapping[str, Any]) -> None:
    """Create all checkpoint, metrics, plot, and TensorBoard directories."""
    file_output_keys = (
        'out_checkpoint_best',
        'out_checkpoint_best_stage_a',
        'out_checkpoint_best_stage_b',
        'out_checkpoint_last',
        'out_metrics_log',
        'out_curves_plot',
    )
    for key in file_output_keys:
        os.makedirs(project_path(os.path.dirname(str(cfg[key]))), exist_ok=True)
    os.makedirs(project_path(str(cfg['out_tensorboard_dir'])), exist_ok=True)


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    stage: str,
    val_wf1: float,
    path: str,
) -> None:
    """Save model and optimizer checkpoint with epoch, stage, and validation F1."""
    torch.save(
        {
            'epoch': epoch,
            'stage': stage,
            'val_weighted_f1': val_wf1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        },
        project_path(path),
    )


def plot_training_curves(
    log_path: str,
    output_path: str,
    stage_a_epochs: int,
) -> None:
    """Plot and save dual-panel loss and validation metric curves from CSV log."""
    log_df = pd.read_csv(project_path(log_path))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(log_df['epoch'], log_df['train_loss'], label='Train Ordinal Loss', color='tab:blue', alpha=0.7)
    axes[0].plot(log_df['epoch'], log_df['train_loss_unweighted'], label='Train Unweighted Loss', color='tab:blue', linestyle='--')
    axes[0].plot(log_df['epoch'], log_df['val_loss'], label='Val Plain CE Loss', color='tab:red')
    axes[0].axvline(x=stage_a_epochs, color='grey', linestyle=':', label='Stage B Transition')
    axes[0].set_title('Loss Curves')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(log_df['epoch'], log_df['val_weighted_f1'], label='Val Weighted F1', color='tab:green')
    axes[1].plot(log_df['epoch'], log_df['val_macro_f1'], label='Val Macro F1', color='tab:orange')
    axes[1].plot(log_df['epoch'], log_df['val_acc'], label='Val Accuracy', color='tab:purple', linestyle='--')
    axes[1].axvline(x=stage_a_epochs, color='grey', linestyle=':', label='Stage B Transition')
    axes[1].set_title('Validation Metrics')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Score')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(project_path(output_path), dpi=300)
    plt.close(fig)


@dataclass(frozen=True)
class _StageSpec:
    """Configuration for a single transfer-learning stage."""

    stage: str
    num_epochs: int
    epoch_offset: int
    lr: float
    weight_decay: float
    best_checkpoint_path: str
    track_backbone_lr: bool
    assert_modes: Callable[[FastViTThermal], None]


@dataclass(frozen=True)
class _EpochRecord:
    """Complete per-epoch metrics, learning rates, and stage progress for logging."""

    global_epoch: int
    stage: str
    stage_epoch: int
    stage_epochs: int
    lr_backbone: float
    lr_head: float
    train: TrainEpochMetrics
    eval: EvalMetrics


@dataclass(frozen=True)
class _TrainingContext:
    """Shared model, data, optimization, and logging objects across training stages."""

    model: FastViTThermal
    train_loader: DataLoader[Any]
    val_loader: DataLoader[Any]
    criterion: OrdinalWeightedCELoss
    unweighted_criterion: nn.CrossEntropyLoss
    scaler: torch.amp.GradScaler
    cfg: Mapping[str, Any]
    device: torch.device
    use_amp: bool
    writer: SummaryWriter
    log_path: str


def _write_tensorboard_scalars(writer: SummaryWriter, record: _EpochRecord) -> None:
    """Record per-epoch loss, metric, and learning-rate scalars to TensorBoard."""
    epoch = record.global_epoch
    writer.add_scalar('loss/train', record.train.train_loss, epoch)
    writer.add_scalar('loss/train_unweighted', record.train.train_loss_unweighted, epoch)
    writer.add_scalar('loss/val', record.eval.val_loss, epoch)
    writer.add_scalar('metrics/val_accuracy', record.eval.val_acc, epoch)
    writer.add_scalar('metrics/val_weighted_f1', record.eval.val_wf1, epoch)
    writer.add_scalar('metrics/val_macro_f1', record.eval.val_mf1, epoch)
    writer.add_scalar('metrics/val_low_severity_recall', record.eval.low_rec_pct, epoch)
    writer.add_scalar('metrics/val_high_severity_recall', record.eval.high_rec_pct, epoch)
    writer.add_scalar('lr/head', record.lr_head, epoch)
    writer.add_scalar('lr/backbone', record.lr_backbone, epoch)


def _append_csv_row(log_path: str, record: _EpochRecord) -> None:
    """Append one epoch metrics row to the CSV training log."""
    with open(log_path, 'a', newline='') as log_file:
        csv.writer(log_file).writerow([
            record.global_epoch,
            record.stage,
            f'{record.lr_backbone:.6e}',
            f'{record.lr_head:.6e}',
            f'{record.train.train_loss:.6f}',
            f'{record.train.train_loss_unweighted:.6f}',
            f'{record.eval.val_loss:.6f}',
            f'{record.train.train_acc:.6f}',
            f'{record.eval.val_acc:.6f}',
            f'{record.eval.val_wf1:.6f}',
            f'{record.eval.val_mf1:.6f}',
            f'{record.eval.low_rec_pct:.2f}',
            f'{record.eval.high_rec_pct:.2f}',
        ])


def _log_epoch_summary(record: _EpochRecord) -> None:
    """Log a formatted single-line epoch summary via the logging module."""
    logging.info(
        'Stage %s  Epoch %2d/%d (Tot %2d)  lr_head=%.2e  train_loss=%.4f (raw=%.4f)  '
        'val_loss=%.4f  val_acc=%.4f  val_wF1=%.4f  val_mF1=%.4f  LowRec=%.1f%%  HighRec=%.1f%%',
        record.stage,
        record.stage_epoch,
        record.stage_epochs,
        record.global_epoch,
        record.lr_head,
        record.train.train_loss,
        record.train.train_loss_unweighted,
        record.eval.val_loss,
        record.eval.val_acc,
        record.eval.val_wf1,
        record.eval.val_mf1,
        record.eval.low_rec_pct,
        record.eval.high_rec_pct,
    )


def _update_checkpoints(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    global_epoch: int,
    spec: _StageSpec,
    val_wf1: float,
    best_stage_wf1: float,
    best_overall_wf1: float,
    cfg: Mapping[str, Any],
) -> tuple[float, float]:
    """Save stage-best, overall-best, and last-epoch checkpoints as needed."""
    if val_wf1 > best_stage_wf1:
        best_stage_wf1 = val_wf1
        save_checkpoint(
            model, optimizer, global_epoch, spec.stage, val_wf1, spec.best_checkpoint_path
        )
        logging.info('  -> Best Stage %s val wF1 updated: %.4f', spec.stage, best_stage_wf1)

    if val_wf1 > best_overall_wf1:
        best_overall_wf1 = val_wf1
        save_checkpoint(
            model, optimizer, global_epoch, spec.stage, val_wf1, str(cfg['out_checkpoint_best'])
        )
        logging.info(
            '  -> Best Overall val wF1 updated: %.4f (Stage %s, Epoch %d)',
            best_overall_wf1,
            spec.stage,
            global_epoch,
        )

    save_checkpoint(
        model, optimizer, global_epoch, spec.stage, val_wf1, str(cfg['out_checkpoint_last'])
    )
    return best_stage_wf1, best_overall_wf1


def _run_stage(
    spec: _StageSpec,
    ctx: _TrainingContext,
    best_overall_wf1: float,
) -> tuple[float, float]:
    """Execute all epochs for one transfer-learning stage and return best F1 scores."""
    unfreeze_stages = int(ctx.cfg['unfreeze_stages'])
    logging.info('=== Starting Stage %s (%d epochs) ===', spec.stage, spec.num_epochs)
    restore_stage_modes(ctx.model, stage=spec.stage, unfreeze_stages=unfreeze_stages)

    optimizer = build_optimizer(
        model=ctx.model,
        optimizer_name=str(ctx.cfg['optimizer']),
        lr=spec.lr,
        weight_decay=spec.weight_decay,
    )
    scheduler = build_scheduler(
        optimizer=optimizer,
        scheduler_name=str(ctx.cfg['scheduler']),
        total_epochs=spec.num_epochs,
        eta_min=float(ctx.cfg['eta_min']),
    )

    best_stage_wf1 = -1.0
    max_grad_norm = float(ctx.cfg['max_grad_norm'])

    for stage_epoch in range(1, spec.num_epochs + 1):
        global_epoch = spec.epoch_offset + stage_epoch
        restore_stage_modes(ctx.model, stage=spec.stage, unfreeze_stages=unfreeze_stages)
        spec.assert_modes(ctx.model)

        train_metrics = train_one_epoch(
            model=ctx.model,
            loader=ctx.train_loader,
            criterion=ctx.criterion,
            unweighted_criterion=ctx.unweighted_criterion,
            optimizer=optimizer,
            scaler=ctx.scaler,
            stage=spec.stage,
            device=ctx.device,
            use_amp=ctx.use_amp,
            max_grad_norm=max_grad_norm,
        )
        eval_metrics = evaluate(
            model=ctx.model,
            loader=ctx.val_loader,
            unweighted_criterion=ctx.unweighted_criterion,
            device=ctx.device,
            use_amp=ctx.use_amp,
        )

        scheduler.step()
        lr_head = float(scheduler.get_last_lr()[0])
        lr_backbone = lr_head if spec.track_backbone_lr else 0.0

        best_stage_wf1, best_overall_wf1 = _update_checkpoints(
            model=ctx.model,
            optimizer=optimizer,
            global_epoch=global_epoch,
            spec=spec,
            val_wf1=eval_metrics.val_wf1,
            best_stage_wf1=best_stage_wf1,
            best_overall_wf1=best_overall_wf1,
            cfg=ctx.cfg,
        )

        record = _EpochRecord(
            global_epoch=global_epoch,
            stage=spec.stage,
            stage_epoch=stage_epoch,
            stage_epochs=spec.num_epochs,
            lr_backbone=lr_backbone,
            lr_head=lr_head,
            train=train_metrics,
            eval=eval_metrics,
        )
        _write_tensorboard_scalars(ctx.writer, record)
        _append_csv_row(ctx.log_path, record)
        _log_epoch_summary(record)

    return best_stage_wf1, best_overall_wf1


def _init_csv_log(log_path: str) -> None:
    """Create the CSV training metrics log with canonical column headers."""
    with open(log_path, 'w', newline='') as log_file:
        csv.writer(log_file).writerow([
            'epoch',
            'stage',
            'lr_backbone',
            'lr_head',
            'train_loss',
            'train_loss_unweighted',
            'val_loss',
            'train_acc',
            'val_acc',
            'val_weighted_f1',
            'val_macro_f1',
            'low_severity_recall_pct',
            'high_severity_recall_pct',
        ])


def _build_stage_specs(cfg: Mapping[str, Any]) -> tuple[_StageSpec, _StageSpec]:
    """Construct Stage A and Stage B schedule specs from phase2_fastvit config."""
    stage_a_epochs = int(cfg['stage_a_epochs'])
    stage_b_epochs = int(cfg['stage_b_epochs'])
    unfreeze_stages = int(cfg['unfreeze_stages'])
    return (
        _StageSpec(
            stage='A',
            num_epochs=stage_a_epochs,
            epoch_offset=0,
            lr=float(cfg['lr_stage_a']),
            weight_decay=float(cfg['weight_decay_stage_a']),
            best_checkpoint_path=str(cfg['out_checkpoint_best_stage_a']),
            track_backbone_lr=False,
            assert_modes=assert_stage_a_modes,
        ),
        _StageSpec(
            stage='B',
            num_epochs=stage_b_epochs,
            epoch_offset=stage_a_epochs,
            lr=float(cfg['lr_stage_b']),
            weight_decay=float(cfg['weight_decay_stage_b']),
            best_checkpoint_path=str(cfg['out_checkpoint_best_stage_b']),
            track_backbone_lr=True,
            assert_modes=lambda target: assert_stage_b_modes(
                target, unfreeze_stages=unfreeze_stages
            ),
        ),
    )


def run_training(cfg_all: Mapping[str, Any]) -> dict[str, float]:
    """Execute the full config-driven Phase 2 FastViT-SA12 training pipeline."""
    cfg = cfg_all['phase2_fastvit']
    set_seed(int(cfg_all['seed']))
    ensure_dirs(cfg)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = bool(cfg['use_amp']) and (device.type == 'cuda')
    logging.info('Phase 2 FastViT-SA12 training starting on %s (AMP=%s)', device, use_amp)

    manifest_path = project_path(str(cfg_all['phase0_outputs']['preprocessing_manifest']))
    verify_split_counts(manifest_path)

    train_loader, val_loader = build_dataloaders(manifest_path, cfg, phase='2_fastvit')
    class_weights = compute_3class_weights(
        manifest_path,
        num_classes=int(cfg['num_classes']),
    ).to(device)
    model = build_fastvit(
        model_name=str(cfg['model']),
        num_classes=int(cfg['num_classes']),
        pretrained=bool(cfg['pretrained']),
        dropout=float(cfg['dropout']),
        pad_width=(int(cfg['pad_left']), int(cfg['pad_right'])),
        pad_height=(int(cfg['pad_top']), int(cfg['pad_bottom'])),
    ).to(device)

    criterion = OrdinalWeightedCELoss(
        class_weights=class_weights,
        under_penalty=float(cfg['ordinal_under_penalty']),
        over_penalty=float(cfg['ordinal_over_penalty']),
    )
    unweighted_criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    log_path = project_path(str(cfg['out_metrics_log']))
    _init_csv_log(log_path)

    tb_dir = project_path(str(cfg['out_tensorboard_dir']))
    writer = SummaryWriter(log_dir=tb_dir)
    logging.info('TensorBoard SummaryWriter initialized at: %s', tb_dir)

    ctx = _TrainingContext(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        unweighted_criterion=unweighted_criterion,
        scaler=scaler,
        cfg=cfg,
        device=device,
        use_amp=use_amp,
        writer=writer,
        log_path=log_path,
    )

    best_overall_wf1 = -1.0
    stage_best_scores: dict[str, float] = {}
    try:
        for spec in _build_stage_specs(cfg):
            best_stage_wf1, best_overall_wf1 = _run_stage(
                spec=spec,
                ctx=ctx,
                best_overall_wf1=best_overall_wf1,
            )
            stage_best_scores[spec.stage] = best_stage_wf1
    finally:
        writer.close()

    plot_training_curves(
        log_path=log_path,
        output_path=str(cfg['out_curves_plot']),
        stage_a_epochs=int(cfg['stage_a_epochs']),
    )
    logging.info(
        'Phase 2 FastViT-SA12 training complete. Best val wF1: Stage A=%.4f, Stage B=%.4f, Overall=%.4f',
        stage_best_scores.get('A', -1.0),
        stage_best_scores.get('B', -1.0),
        best_overall_wf1,
    )
    return {
        'best_val_wf1_stage_a': stage_best_scores.get('A', -1.0),
        'best_val_wf1_stage_b': stage_best_scores.get('B', -1.0),
        'best_val_wf1_overall': best_overall_wf1,
    }


def main() -> None:
    """Load config.yaml and launch Phase 2 FastViT-SA12 training."""
    run_training(load_config())


if __name__ == '__main__':
    main()
