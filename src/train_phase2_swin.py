"""Phase 2 / 2.1 Swin-Tiny Training Script — Hierarchical Shifted-Window Transformer.

Trains SwinTinyThermal (swin_tiny_patch4_window7_224.ms_in1k) on plantar
thermogram Severity Grade classification (Healthy, Low_Severity, High_Severity)
using a config-driven two-stage transfer learning schedule on the locked 1-fold
split (train=232, val=50, test=52).

Key architectural and training loop contracts:
  - Input: [B, 3, 224, 112] from ThermalDataset (phase='2_swin' / '2_1_swin'),
    symmetrically padded internally inside SwinTinyThermal to [B, 3, 224, 224].
  - Stage A (head warm-up): backbone frozen in eval() mode; head trainable.
  - Stage B (selective fine-tuning): patch_embed and layers[0..2] frozen in eval();
    top stage/blocks (layers[3] or layers[3].blocks[-N:]), backbone.norm, and
    head trainable in train(), optionally with differential backbone/head LRs.
  - DO NOT call model.train() anywhere in this script. Use restore_stage_modes()
    and assert_stage_a_modes() / assert_stage_b_modes() at the start of each epoch.
  - Loss: OrdinalWeightedCELoss on train with dynamically computed 3-class
    balanced weights; plain CrossEntropyLoss on val.
  - Checkpoints: saves best_stage_a, best_stage_b, best_overall, and last_epoch.

Usage:
    source venv/bin/activate
    python src/train_phase2_swin.py --phase phase2_swin
    python src/train_phase2_swin.py --phase phase2_1_swin
"""

import argparse
from contextlib import AbstractContextManager, nullcontext
import csv
from dataclasses import dataclass
import logging
import os
import random
import sys
from typing import Any, Callable, Mapping, Sequence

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
from models.swin_tiny import (  # noqa: E402
    SwinTinyThermal,
    assert_stage_a_modes,
    assert_stage_b_modes,
    build_swin_tiny,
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
TRAIN_PHASE_TO_DATASET_PHASE: dict[str, str] = {
    'phase2_swin': '2_swin',
    'phase2_1_swin': '2_1_swin',
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments selecting which Swin phase config block to train."""
    parser = argparse.ArgumentParser(description='Phase 2 / 2.1 Swin-Tiny Training')
    parser.add_argument(
        '--phase',
        type=str,
        choices=tuple(TRAIN_PHASE_TO_DATASET_PHASE.keys()),
        default='phase2_swin',
        help="Config phase section to train ('phase2_swin' or 'phase2_1_swin'). Default: phase2_swin",
    )
    return parser.parse_args(argv)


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
    phase: str = '2_swin',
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
    manifest_df = pd.read_csv(manifest_path)
    train_df = manifest_df[manifest_df['split'] == 'train']
    counts: dict[int, int] = {cls_idx: 0 for cls_idx in range(num_classes)}
    for _, row in train_df.iterrows():
        counts[SEVERITY_MAP[row['model_class']]] += 1

    n_total = sum(counts.values())
    if n_total == 0:
        raise ValueError(f"No train split samples found in {manifest_path}")
    for cls_idx in range(num_classes):
        if counts[cls_idx] == 0:
            raise ValueError(
                f'Class index {cls_idx} has zero samples in train split; '
                'cannot compute balanced weights.'
            )

    weights = [n_total / (num_classes * counts[cls_idx]) for cls_idx in range(num_classes)]
    logging.info('Train sample counts (Healthy/Low/High): %s', counts)
    for cls_idx, class_name in enumerate(CLASS_NAMES_3[:num_classes]):
        logging.info('Class weight: %s (idx=%d) = %.4f', class_name, cls_idx, weights[cls_idx])
    return torch.tensor(weights, dtype=torch.float32)


OPTIMIZER_REGISTRY: dict[str, Any] = {
    'adamw': torch.optim.AdamW,
    'adam': torch.optim.Adam,
}


def _validate_diff_lr_pair(
    lr_backbone: float | None,
    lr_head: float | None,
    context: str,
) -> tuple[float, float] | None:
    """Validate that differential backbone and head learning rates are paired."""
    if (lr_backbone is None) != (lr_head is None):
        raise ValueError(f'{context}: both backbone and head learning rates must be set together.')
    if lr_backbone is not None and lr_head is not None:
        return lr_backbone, lr_head
    return None


def _build_diff_lr_param_groups(
    model: nn.Module,
    lr_backbone: float,
    lr_head: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Construct Stage B parameter groups for trainable backbone and head modules."""
    backbone = getattr(model, 'backbone', None)
    head = getattr(model, 'head', None)
    if not isinstance(backbone, nn.Module) or not isinstance(head, nn.Module):
        raise ValueError('Differential LR requires model.backbone and model.head submodules.')
    backbone_params = [param for param in backbone.parameters() if param.requires_grad]
    head_params = [param for param in head.parameters() if param.requires_grad]
    if not backbone_params or not head_params:
        raise ValueError(
            'Differential LR requires trainable parameters in both model.backbone and model.head.'
        )
    covered_ids = {id(param) for param in backbone_params} | {id(param) for param in head_params}
    uncovered = [
        param for param in model.parameters() if param.requires_grad and id(param) not in covered_ids
    ]
    if uncovered:
        raise ValueError(
            'Differential LR cannot cover trainable parameters outside model.backbone and model.head.'
        )
    return [
        {'params': backbone_params, 'lr': lr_backbone, 'weight_decay': weight_decay},
        {'params': head_params, 'lr': lr_head, 'weight_decay': weight_decay},
    ]


def build_optimizer(
    model: nn.Module,
    optimizer_name: str,
    lr: float,
    weight_decay: float,
    lr_backbone: float | None = None,
    lr_head: float | None = None,
) -> torch.optim.Optimizer:
    """Build optimizer from config name with optional Stage B differential learning rates."""
    key = optimizer_name.strip().lower()
    if key not in OPTIMIZER_REGISTRY:
        supported = ', '.join(sorted(OPTIMIZER_REGISTRY))
        raise ValueError(f"Unsupported optimizer '{optimizer_name}'. Expected one of: {supported}")

    optimizer_cls = OPTIMIZER_REGISTRY[key]
    diff_pair = _validate_diff_lr_pair(lr_backbone, lr_head, 'build_optimizer')
    if diff_pair is not None:
        param_groups = _build_diff_lr_param_groups(model, diff_pair[0], diff_pair[1], weight_decay)
        return optimizer_cls(param_groups)

    trainable_params = [param for param in model.parameters() if param.requires_grad]
    if not trainable_params:
        raise ValueError('Cannot build optimizer: model has no trainable parameters.')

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
    model: SwinTinyThermal,
    stage: str,
    unfreeze_stages: int = 1,
    unfreeze_top_blocks: int | None = None,
) -> None:
    """Restore stage-specific train/eval module modes without calling model.train()."""
    if stage == 'A':
        freeze_backbone(model)
    elif stage == 'B':
        unfreeze_stage_b(
            model,
            unfreeze_stages=unfreeze_stages,
            unfreeze_top_blocks=unfreeze_top_blocks,
        )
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
    criterion_plain: nn.CrossEntropyLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    stage: str,
    device: torch.device,
    use_amp: bool,
    max_grad_norm: float,
) -> tuple[float, float, float]:
    """Run one training epoch and return (avg_ordinal_loss, avg_plain_loss, train_acc)."""
    amp_enabled = use_amp and (device.type == 'cuda')
    clip_grads = stage == 'B'
    total_ordinal_loss = 0.0
    total_plain_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        with _autocast_context(device, use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
            loss_plain = criterion_plain(logits, labels)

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
        total_plain_loss += float(loss_plain.item()) * batch_count
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += batch_count

    if total == 0:
        raise ValueError('Training DataLoader yielded 0 samples.')

    return total_ordinal_loss / total, total_plain_loss / total, correct / total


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
    criterion_plain: nn.CrossEntropyLoss,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float, float, float, float, float]:
    """Evaluate model on validation split.

    Returns:
        (val_loss, val_acc, val_wf1, val_mf1, low_rec_pct, high_rec_pct)
    """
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
            loss = criterion_plain(logits, labels)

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
    return avg_loss, acc, wf1, mf1, low_rec, high_rec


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
    log_df = pd.read_csv(log_path)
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
    plt.savefig(output_path, dpi=300)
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
    assert_modes: Callable[[SwinTinyThermal], None]
    lr_backbone: float | None = None
    lr_head: float | None = None


@dataclass(frozen=True)
class _EpochMetrics:
    """Training and validation scalar metrics collected for one epoch."""

    train_loss: float
    train_loss_raw: float
    val_loss: float
    train_acc: float
    val_acc: float
    val_wf1: float
    val_mf1: float
    low_rec: float
    high_rec: float


def _write_tensorboard_scalars(
    writer: SummaryWriter,
    metrics: _EpochMetrics,
    lr_backbone: float,
    lr_head: float,
    global_epoch: int,
) -> None:
    """Record per-epoch loss, metric, and learning-rate scalars to TensorBoard."""
    writer.add_scalar('loss/train', metrics.train_loss, global_epoch)
    writer.add_scalar('loss/train_unweighted', metrics.train_loss_raw, global_epoch)
    writer.add_scalar('loss/val', metrics.val_loss, global_epoch)
    writer.add_scalar('metrics/val_accuracy', metrics.val_acc, global_epoch)
    writer.add_scalar('metrics/val_weighted_f1', metrics.val_wf1, global_epoch)
    writer.add_scalar('metrics/val_macro_f1', metrics.val_mf1, global_epoch)
    writer.add_scalar('metrics/val_low_severity_recall', metrics.low_rec, global_epoch)
    writer.add_scalar('metrics/val_high_severity_recall', metrics.high_rec, global_epoch)
    writer.add_scalar('lr/head', lr_head, global_epoch)
    writer.add_scalar('lr/backbone', lr_backbone, global_epoch)


def _append_csv_row(
    log_path: str,
    metrics: _EpochMetrics,
    lr_backbone: float,
    lr_head: float,
    global_epoch: int,
    stage: str,
) -> None:
    """Append one epoch metrics row to the CSV training log."""
    with open(log_path, 'a', newline='') as log_file:
        csv.writer(log_file).writerow([
            global_epoch,
            stage,
            f'{lr_backbone:.6e}',
            f'{lr_head:.6e}',
            f'{metrics.train_loss:.6f}',
            f'{metrics.train_loss_raw:.6f}',
            f'{metrics.val_loss:.6f}',
            f'{metrics.train_acc:.6f}',
            f'{metrics.val_acc:.6f}',
            f'{metrics.val_wf1:.6f}',
            f'{metrics.val_mf1:.6f}',
            f'{metrics.low_rec:.2f}',
            f'{metrics.high_rec:.2f}',
        ])


def _log_epoch_summary(
    metrics: _EpochMetrics,
    lr_backbone: float,
    lr_head: float,
    global_epoch: int,
    stage_epoch: int,
    stage_epochs: int,
    stage: str,
) -> None:
    """Log a formatted single-line epoch summary via the logging module."""
    logging.info(
        'Stage %s  Epoch %2d/%d (Tot %2d)  lr_backbone=%.2e  lr_head=%.2e  train_loss=%.4f (raw=%.4f)  '
        'val_loss=%.4f  val_acc=%.4f  val_wF1=%.4f  val_mF1=%.4f  LowRec=%.1f%%  HighRec=%.1f%%',
        stage,
        stage_epoch,
        stage_epochs,
        global_epoch,
        lr_backbone,
        lr_head,
        metrics.train_loss,
        metrics.train_loss_raw,
        metrics.val_loss,
        metrics.val_acc,
        metrics.val_wf1,
        metrics.val_mf1,
        metrics.low_rec,
        metrics.high_rec,
    )


def _update_checkpoints(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    global_epoch: int,
    spec: _StageSpec,
    val_wf1: float,
    best_stage_wf1: float,
    best_overall_wf1: float,
    overall_ckpt_path: str,
    last_ckpt_path: str,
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
            model, optimizer, global_epoch, spec.stage, val_wf1, overall_ckpt_path
        )
        logging.info(
            '  -> Best Overall val wF1 updated: %.4f (Stage %s, Epoch %d)',
            best_overall_wf1,
            spec.stage,
            global_epoch,
        )

    save_checkpoint(model, optimizer, global_epoch, spec.stage, val_wf1, last_ckpt_path)
    return best_stage_wf1, best_overall_wf1


def _parse_optional_int(cfg: Mapping[str, Any], key: str) -> int | None:
    """Extract an optional integer field from a config mapping."""
    raw = cfg.get(key)
    return int(raw) if raw is not None else None


def _parse_optional_float(cfg: Mapping[str, Any], key: str) -> float | None:
    """Extract an optional float field from a config mapping."""
    raw = cfg.get(key)
    return float(raw) if raw is not None else None


def _run_stage(
    spec: _StageSpec,
    model: SwinTinyThermal,
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    criterion: OrdinalWeightedCELoss,
    criterion_plain: nn.CrossEntropyLoss,
    scaler: torch.amp.GradScaler,
    cfg: Mapping[str, Any],
    device: torch.device,
    use_amp: bool,
    writer: SummaryWriter,
    log_path: str,
    best_overall_wf1: float,
) -> tuple[float, float]:
    """Execute all epochs for one transfer-learning stage and return best F1 scores."""
    unfreeze_stages = int(cfg['unfreeze_stages'])
    unfreeze_top_blocks = _parse_optional_int(cfg, 'unfreeze_top_blocks')
    logging.info('=== Starting Stage %s (%d epochs) ===', spec.stage, spec.num_epochs)
    restore_stage_modes(
        model,
        stage=spec.stage,
        unfreeze_stages=unfreeze_stages,
        unfreeze_top_blocks=unfreeze_top_blocks,
    )

    optimizer = build_optimizer(
        model=model,
        optimizer_name=str(cfg['optimizer']),
        lr=spec.lr,
        weight_decay=spec.weight_decay,
        lr_backbone=spec.lr_backbone,
        lr_head=spec.lr_head,
    )
    scheduler = build_scheduler(
        optimizer=optimizer,
        scheduler_name=str(cfg['scheduler']),
        total_epochs=spec.num_epochs,
        eta_min=float(cfg['eta_min']),
    )

    best_stage_wf1 = -1.0
    max_grad_norm = float(cfg['max_grad_norm'])
    overall_ckpt_path = str(cfg['out_checkpoint_best'])
    last_ckpt_path = str(cfg['out_checkpoint_last'])

    for stage_epoch in range(1, spec.num_epochs + 1):
        global_epoch = spec.epoch_offset + stage_epoch
        restore_stage_modes(
            model,
            stage=spec.stage,
            unfreeze_stages=unfreeze_stages,
            unfreeze_top_blocks=unfreeze_top_blocks,
        )
        spec.assert_modes(model)

        train_loss, train_loss_raw, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            criterion_plain=criterion_plain,
            optimizer=optimizer,
            scaler=scaler,
            stage=spec.stage,
            device=device,
            use_amp=use_amp,
            max_grad_norm=max_grad_norm,
        )
        val_loss, val_acc, val_wf1, val_mf1, low_rec, high_rec = evaluate(
            model=model,
            loader=val_loader,
            criterion_plain=criterion_plain,
            device=device,
            use_amp=use_amp,
        )

        scheduler.step()
        last_lrs = scheduler.get_last_lr()
        if len(optimizer.param_groups) == 2:
            lr_backbone = float(last_lrs[0])
            lr_head = float(last_lrs[1])
        else:
            lr_head = float(last_lrs[0])
            lr_backbone = lr_head if spec.track_backbone_lr else 0.0

        best_stage_wf1, best_overall_wf1 = _update_checkpoints(
            model=model,
            optimizer=optimizer,
            global_epoch=global_epoch,
            spec=spec,
            val_wf1=val_wf1,
            best_stage_wf1=best_stage_wf1,
            best_overall_wf1=best_overall_wf1,
            overall_ckpt_path=overall_ckpt_path,
            last_ckpt_path=last_ckpt_path,
        )

        metrics = _EpochMetrics(
            train_loss=train_loss,
            train_loss_raw=train_loss_raw,
            val_loss=val_loss,
            train_acc=train_acc,
            val_acc=val_acc,
            val_wf1=val_wf1,
            val_mf1=val_mf1,
            low_rec=low_rec,
            high_rec=high_rec,
        )
        _write_tensorboard_scalars(writer, metrics, lr_backbone, lr_head, global_epoch)
        _append_csv_row(log_path, metrics, lr_backbone, lr_head, global_epoch, spec.stage)
        _log_epoch_summary(
            metrics, lr_backbone, lr_head, global_epoch, stage_epoch, spec.num_epochs, spec.stage
        )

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
    """Construct Stage A and Stage B schedule specs from Swin phase config."""
    stage_a_epochs = int(cfg['stage_a_epochs'])
    stage_b_epochs = int(cfg['stage_b_epochs'])
    unfreeze_stages = int(cfg['unfreeze_stages'])
    unfreeze_top_blocks = _parse_optional_int(cfg, 'unfreeze_top_blocks')
    diff_pair = _validate_diff_lr_pair(
        _parse_optional_float(cfg, 'lr_stage_b_backbone'),
        _parse_optional_float(cfg, 'lr_stage_b_head'),
        'config (lr_stage_b_backbone / lr_stage_b_head)',
    )
    lr_stage_b_backbone, lr_stage_b_head = diff_pair if diff_pair is not None else (None, None)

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
                target,
                unfreeze_stages=unfreeze_stages,
                unfreeze_top_blocks=unfreeze_top_blocks,
            ),
            lr_backbone=lr_stage_b_backbone,
            lr_head=lr_stage_b_head,
        ),
    )


def _build_swin_model_from_cfg(cfg: Mapping[str, Any]) -> SwinTinyThermal:
    """Build SwinTinyThermal forwarding optional Swin 2.1 architecture config keys."""
    return build_swin_tiny(
        model_name=str(cfg['model']),
        num_classes=int(cfg['num_classes']),
        pretrained=bool(cfg['pretrained']),
        dropout=float(cfg['dropout']),
        pad_width=(int(cfg['pad_left']), int(cfg['pad_right'])),
        pad_height=(int(cfg['pad_top']), int(cfg['pad_bottom'])),
        pool_type=str(cfg.get('pool_type', 'gap')),
        head_type=str(cfg.get('head_type', 'linear')),
        head_bottleneck_dim=_parse_optional_int(cfg, 'head_bottleneck_dim'),
        head_dropout_1=_parse_optional_float(cfg, 'head_dropout_1'),
        head_dropout_2=_parse_optional_float(cfg, 'head_dropout_2'),
        drop_path_rate=_parse_optional_float(cfg, 'drop_path_rate'),
    )


def run_training(
    cfg_all: Mapping[str, Any],
    phase: str = 'phase2_swin',
) -> dict[str, float]:
    """Execute the full config-driven Phase 2 / 2.1 Swin-Tiny training pipeline."""
    if phase not in TRAIN_PHASE_TO_DATASET_PHASE:
        supported = ', '.join(sorted(TRAIN_PHASE_TO_DATASET_PHASE))
        raise ValueError(f"Unsupported Swin training phase '{phase}'. Expected one of: {supported}")
    if phase not in cfg_all:
        raise KeyError(f"Phase key '{phase}' not found in config.yaml.")

    dataset_phase = TRAIN_PHASE_TO_DATASET_PHASE[phase]
    cfg = cfg_all[phase]
    set_seed(int(cfg_all['seed']))
    ensure_dirs(cfg)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = bool(cfg['use_amp']) and (device.type == 'cuda')
    logging.info('Swin-Tiny training [%s] starting on %s (AMP=%s)', phase, device, use_amp)

    manifest_path = project_path(str(cfg_all['phase0_outputs']['preprocessing_manifest']))
    verify_split_counts(manifest_path)

    train_loader, val_loader = build_dataloaders(manifest_path, cfg, phase=dataset_phase)
    class_weights = compute_3class_weights(
        manifest_path,
        num_classes=int(cfg['num_classes']),
    ).to(device)
    model = _build_swin_model_from_cfg(cfg).to(device)

    criterion = OrdinalWeightedCELoss(
        class_weights=class_weights,
        under_penalty=float(cfg['ordinal_under_penalty']),
        over_penalty=float(cfg['ordinal_over_penalty']),
    )
    criterion_plain = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    log_path = project_path(str(cfg['out_metrics_log']))
    _init_csv_log(log_path)

    tb_dir = project_path(str(cfg['out_tensorboard_dir']))
    writer = SummaryWriter(log_dir=tb_dir)
    logging.info('TensorBoard SummaryWriter initialized at: %s', tb_dir)

    best_overall_wf1 = -1.0
    stage_best_scores: dict[str, float] = {}
    try:
        for spec in _build_stage_specs(cfg):
            best_stage_wf1, best_overall_wf1 = _run_stage(
                spec=spec,
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                criterion=criterion,
                criterion_plain=criterion_plain,
                scaler=scaler,
                cfg=cfg,
                device=device,
                use_amp=use_amp,
                writer=writer,
                log_path=log_path,
                best_overall_wf1=best_overall_wf1,
            )
            stage_best_scores[spec.stage] = best_stage_wf1
    finally:
        writer.close()

    plot_training_curves(
        log_path=log_path,
        output_path=project_path(str(cfg['out_curves_plot'])),
        stage_a_epochs=int(cfg['stage_a_epochs']),
    )
    logging.info(
        'Swin-Tiny training [%s] complete. Best val wF1: Stage A=%.4f, Stage B=%.4f, Overall=%.4f',
        phase,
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
    """Parse CLI args, load config.yaml, and launch Swin-Tiny training."""
    args = parse_args()
    run_training(load_config(), phase=args.phase)


if __name__ == '__main__':
    main()
