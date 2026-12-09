"""Phase-aware Test-Set Evaluation Script.

Supports Phase 1.0, Phase 1.1, Phase 1.2, Phase 2 (ViT-Tiny), Phase 2 / 2.1 Swin-Tiny,
and Phase 2 FastViT-SA12 via --phase (and --checkpoint for Swin/FastViT).

Usage:
    cd <project_root> && source venv/bin/activate

    # Phase 1.0 (6-class, NEAREST resize)
    python src/evaluate.py --phase phase1_0

    # Phase 1.1 (3-class, Bilinear+mask)
    python src/evaluate.py --phase phase1_1

    # Phase 1.2 -- single best checkpoint
    python src/evaluate.py --phase phase1_2

    # Phase 1.2 -- with TTA (8 views, half training range)
    python src/evaluate.py --phase phase1_2 --use-tta

    # Phase 1.2 -- with probability ensemble across plateau checkpoints (primary)
    python src/evaluate.py --phase phase1_2 --use-prob-ensemble

    # Phase 1.2 -- TTA + probability ensemble (combined; commutative since both average probs)
    python src/evaluate.py --phase phase1_2 --use-tta --use-prob-ensemble

    # Phase 1.2 -- weight averaging + BN recalibration (secondary comparison)
    python src/evaluate.py --phase phase1_2 --use-weight-avg

    # Phase 2 -- ViT-Tiny single best checkpoint
    python src/evaluate.py --phase phase2

    # Phase 2 / 2.1 Swin-Tiny & FastViT-SA12 -- all checkpoints (overall, stage_a, stage_b)
    python src/evaluate.py --phase phase2_swin --checkpoint all
    python src/evaluate.py --phase phase2_1_swin --checkpoint all
    python src/evaluate.py --phase phase2_fastvit --checkpoint stage_b

Phase 1.2 outputs (all paths from config.yaml['phase1_2']):
  - Confusion matrix PNG (foot-level)
  - Classification report CSV (per-class precision/recall/F1)
  - Test predictions CSV (foot-level: single, TTA, ensemble columns)
  - Subject-level summary CSV (majority-vote across L/R feet per subject)
"""

import argparse
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
import json
import logging
import os
import random
import sys
from itertools import cycle
from typing import Any, Callable, Mapping, Sequence

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
)
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader, Dataset

# Project root = thermalDFU/ (one level up from src/)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

from datasets.thermal_dataset import (
    CLASS_NAMES, CLASS_NAMES_3, SEVERITY_MAP, ThermalDataset,
    build_tta_transforms,
)
from models.efficientnet import (
    build_efficientnet_b0,
    build_efficientnet_b0_v2,
    build_efficientnet_b0_v3,
)
from models.fastvit import build_fastvit
from models.swin_tiny import build_swin_tiny
from models.vit_tiny import build_vit_tiny

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    datefmt='%H:%M:%S',
)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = DEVICE.type == 'cuda'


def project_path(relative: str) -> str:
    """Resolve a project-relative path to an absolute path."""
    return os.path.join(PROJECT_ROOT, relative)


# ---------------------------------------------------------------------------
# Shared output helpers (all phases)
# ---------------------------------------------------------------------------

def save_confusion_matrix(
    cm: np.ndarray,
    out_path: str,
    label_names: list,
    title: str | None = None,
) -> None:
    """Save a normalized confusion matrix heatmap PNG to disk."""
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(max(6, len(label_names) * 1.5), max(5, len(label_names) * 1.3)))
    im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues')
    fig.colorbar(im, ax=ax, label='Recall (Row Fraction)')
    ax.set_xticks(range(len(label_names)))
    ax.set_yticks(range(len(label_names)))
    ax.set_xticklabels(label_names, rotation=45, ha='right')
    ax.set_yticklabels(label_names)
    is_3class = (len(label_names) == 3)
    ax.set_xlabel('Predicted Severity Class' if is_3class else 'Predicted Label')
    ax.set_ylabel('True Severity Class (Row sum = 1.0)' if is_3class else 'True Label (Row sum = 1.0)')
    plot_title = title if title is not None else 'ThermoGuard-DFU -- Test Confusion Matrix (Row-Normalized / Recall)'
    ax.set_title(plot_title, fontsize=10 if title is not None else 12)
    for row_idx in range(len(label_names)):
        for col_idx in range(len(label_names)):
            ax.text(col_idx, row_idx, f'{cm_norm[row_idx, col_idx]:.2f}', ha='center', va='center',
                    color='white' if cm_norm[row_idx, col_idx] > 0.5 else 'black', fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close()
    logging.info('Confusion matrix saved: %s', out_path)


def save_classification_report_csv(
    all_labels: list, all_preds: list, label_names: list, out_path: str,
) -> None:
    """Save sklearn classification report as CSV (persistent artifact)."""
    report_dict = classification_report(
        all_labels, all_preds, target_names=label_names,
        output_dict=True, zero_division=0,
    )
    rows = []
    for cls in label_names:
        d = report_dict[cls]
        rows.append({'class': cls, 'precision': round(d['precision'], 6),
                     'recall': round(d['recall'], 6), 'f1': round(d['f1-score'], 6),
                     'support': int(d['support'])})
    for key in ('accuracy', 'macro avg', 'weighted avg'):
        if key == 'accuracy':
            rows.append({'class': key, 'precision': '', 'recall': '',
                         'f1': round(report_dict[key], 6),
                         'support': int(report_dict['weighted avg']['support'])})
        else:
            d = report_dict[key]
            rows.append({'class': key, 'precision': round(d['precision'], 6),
                         'recall': round(d['recall'], 6), 'f1': round(d['f1-score'], 6),
                         'support': int(d['support'])})
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    logging.info('Classification report CSV saved: %s', out_path)


def save_test_predictions_csv_1_0(
    test_df: pd.DataFrame, all_labels: list, all_preds: list, out_path: str,
) -> None:
    """Save per-sample predictions (Phase 1.0: 6-class)."""
    df = pd.DataFrame({
        'subject_id':      test_df['subject_id'].values,
        'side':            test_df['side'].values,
        'true_class':      [CLASS_NAMES[i] for i in all_labels],
        'predicted_class': [CLASS_NAMES[i] for i in all_preds],
    })
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    logging.info('Test predictions CSV saved: %s (%d rows)', out_path, len(df))


def save_test_predictions_csv_1_1(
    test_df: pd.DataFrame, all_labels_3: list, all_preds_3: list,
    all_labels_6: list, out_path: str,
) -> None:
    """Save per-sample predictions (Phase 1.1: 3-class, plus original 6-class label).

    Preserves true_6class for cross-phase error analysis.
    """
    df = pd.DataFrame({
        'subject_id':       test_df['subject_id'].values,
        'side':             test_df['side'].values,
        'true_6class':      [CLASS_NAMES[i] for i in all_labels_6],
        'true_3class':      [CLASS_NAMES_3[i] for i in all_labels_3],
        'predicted_3class': [CLASS_NAMES_3[i] for i in all_preds_3],
    })
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    logging.info('Test predictions CSV saved: %s (%d rows)', out_path, len(df))


# ---------------------------------------------------------------------------
# Phase 1.2 -- checkpoint ensemble and TTA helpers (Section 7.3/7.4/7.5)
# ---------------------------------------------------------------------------

def load_ensemble_state_dicts(
    checkpoint_paths: list,
    device: torch.device,
) -> list:
    """Load all plateau checkpoint state dicts into memory once.

    Call once before the evaluation loop; pass the returned list to
    predict_with_checkpoint_ensemble(). Avoids re-loading from disk
    for every test image (52 images x 5 checkpoints = 260 disk reads
    vs 5 with this approach).
    """
    return [
        torch.load(p, map_location=device, weights_only=False)['model_state_dict']
        for p in checkpoint_paths
    ]


def predict_with_checkpoint_ensemble(
    model: nn.Module,
    image: torch.Tensor,
    state_dicts: list,
    device: torch.device,
) -> torch.Tensor:
    """Average softmax predictions across multiple Stage B checkpoints (primary method).

    Each checkpoint uses its own correct BN running stats from its own forward pass.
    Averaging in probability space avoids the weight-averaging BN mismatch problem.
    Returns softmax probability vector (num_classes,).

    Accepts pre-loaded state_dicts (from load_ensemble_state_dicts()) so that
    disk reads happen once outside the per-image loop, not once per image.
    """
    probs_list = []
    for state_dict in state_dicts:
        model.load_state_dict(state_dict)
        model.eval()
        with torch.no_grad():
            with autocast(enabled=USE_AMP):
                probs_list.append(
                    torch.softmax(model(image.unsqueeze(0)), dim=1).squeeze()
                )
    return torch.stack(probs_list).mean(dim=0)


def predict_with_tta(
    model: nn.Module,
    image: torch.Tensor,
    n_augments: int,
    tta_transforms,
) -> torch.Tensor:
    """Average softmax predictions over N augmented views of an image.

    Returns softmax probability vector (num_classes,) averaged across views.
    Original (un-augmented) view is always included as one of the N views.
    """
    model.eval()
    probs_list = []
    with torch.no_grad():
        with autocast(enabled=USE_AMP):
            probs_list.append(
                torch.softmax(model(image.unsqueeze(0)), dim=1).squeeze()
            )
        for _ in range(n_augments - 1):
            aug_img = tta_transforms(image)
            with autocast(enabled=USE_AMP):
                probs_list.append(
                    torch.softmax(model(aug_img.unsqueeze(0)), dim=1).squeeze()
                )
    return torch.stack(probs_list).mean(dim=0)


def load_averaged_checkpoint(
    model: nn.Module,
    checkpoint_paths: list,
    device: torch.device,
) -> nn.Module:
    """Average model weights across multiple Stage B checkpoints.

    Arithmetic mean of all parameter tensors (including BN running stats).
    After calling this, run recalibrate_bn_after_averaging() to resync the
    BN buffers to the new averaged weight distribution.

    Usage:
        model = load_averaged_checkpoint(model, plateau_paths, device)
        recalibrate_bn_after_averaging(model, train_loader, n_batches=20)
    """
    if not checkpoint_paths:
        raise ValueError('At least one checkpoint path required for averaging.')
    state_dicts = [
        torch.load(p, map_location=device, weights_only=False)['model_state_dict']
        for p in checkpoint_paths
    ]
    avg_state = {}
    for key in state_dicts[0]:
        avg_state[key] = torch.stack(
            [sd[key].float() for sd in state_dicts], dim=0
        ).mean(dim=0)
    model.load_state_dict(avg_state)
    logging.info('Weight averaging complete: %d checkpoints averaged.', len(checkpoint_paths))
    return model


def recalibrate_bn_after_averaging(
    model: nn.Module,
    train_loader: DataLoader,
    n_batches: int = 20,
) -> None:
    """Refresh BatchNorm running stats after weight averaging.

    After weight averaging, the BN running_mean/running_var buffers no longer
    match the activation distribution the averaged weights produce. This pass
    runs a brief forward-only phase in train mode to resync them.

    cycle(train_loader) is required: with drop_last=True and 232 train images
    at batch_size=16, the loader yields only 14 batches per epoch. Without
    cycle(), setting n_batches > 14 silently stops at 14 regardless.

    Reference: Izmailov et al. 2018, Stochastic Weight Averaging.
    """
    from itertools import cycle as itertools_cycle
    model.train()
    with torch.no_grad():
        for batch_idx, (images, _) in enumerate(itertools_cycle(train_loader)):
            if batch_idx >= n_batches:
                break
            images = images.to(DEVICE, non_blocking=True)
            _ = model(images)   # BN running stats update automatically in train mode
    logging.info('BN recalibration complete: %d batches processed.', n_batches)


# ---------------------------------------------------------------------------
# Phase 1.2 -- subject-level metrics
# ---------------------------------------------------------------------------

def compute_subject_level_metrics(
    test_df: pd.DataFrame,
    all_preds: list,
    pred_col_label: str,
) -> pd.DataFrame:
    """Compute subject-level (majority vote) accuracy from foot-level predictions.

    For each subject: both feet correct -> subject correct; both wrong -> subject wrong;
    L/R disagree -> split case.

    Args:
        test_df:       The test manifest DataFrame (52 rows, L+R per subject).
        all_preds:     Foot-level integer predictions aligned with test_df rows.
        pred_col_label: Label for the prediction source (e.g. 'single', 'tta', 'ensemble').

    Returns:
        DataFrame with one row per subject.
    """
    test_df = test_df.copy()
    test_df['pred_idx'] = all_preds
    test_df['pred_name'] = [CLASS_NAMES_3[p] for p in all_preds]
    test_df['true_3class'] = test_df['model_class'].map(SEVERITY_MAP)
    test_df['correct'] = test_df['pred_idx'] == test_df['true_3class']

    rows = []
    for subj_id, grp in test_df.groupby('subject_id'):
        grp = grp.reset_index(drop=True)
        true_cls = int(grp['true_3class'].iloc[0])  # L/R labels are always identical
        preds = [int(p) for p in grp['pred_idx'].tolist()]
        sides = grp['side'].tolist()
        pred_by_side = {s: p for s, p in zip(sides, preds)}
        pred_left  = pred_by_side.get('L', None)
        pred_right = pred_by_side.get('R', None)
        both_correct = all(p == true_cls for p in preds)
        both_wrong   = all(p != true_cls for p in preds)
        split_case   = not both_correct and not both_wrong
        rows.append({
            'subject_id': subj_id,
            'true_3class': CLASS_NAMES_3[true_cls],
            f'pred_left_{pred_col_label}':  CLASS_NAMES_3[pred_left]  if pred_left  is not None else '',
            f'pred_right_{pred_col_label}': CLASS_NAMES_3[pred_right] if pred_right is not None else '',
            f'subject_correct_{pred_col_label}': both_correct,
            'split_case': split_case,
        })
    return pd.DataFrame(rows)


def log_subject_level_summary(subject_df: pd.DataFrame, pred_col_label: str) -> None:
    """Log subject-level accuracy summary to console."""
    col = f'subject_correct_{pred_col_label}'
    n_subjects = len(subject_df)
    n_correct  = subject_df[col].sum()
    n_wrong    = (~subject_df[col] & ~subject_df['split_case']).sum()
    n_split    = subject_df['split_case'].sum()
    logging.info(
        'Subject-level [%s]: %d/%d correct (%.1f%%) | %d fully wrong | %d split',
        pred_col_label, n_correct, n_subjects,
        100.0 * n_correct / n_subjects if n_subjects > 0 else 0.0,
        n_wrong, n_split,
    )
    logging.info('Phase 1.1 reference: 16/26 correct, 6/26 wrong, 4/26 split')


def run_mcnemar_test(
    phase2_preds_df: pd.DataFrame,
    phase1_2_preds_csv_path: str,
    out_json_path: str,
) -> None:
    """Run McNemar's paired test comparing Phase 2 ViT vs Phase 1.2 CNN on the identical 52 test feet.

    Enforces composite key alignment on ['subject_id', 'side'] to guarantee
    exact sample-by-sample matching between separate phase prediction files.
    """
    if not os.path.exists(phase1_2_preds_csv_path):
        logging.warning('Phase 1.2 predictions not found at %s. Skipping McNemar test.', phase1_2_preds_csv_path)
        return

    p12_df = pd.read_csv(phase1_2_preds_csv_path)
    assert len(p12_df) == 52, f"Phase 1.2 predictions expected 52 rows, got {len(p12_df)}."

    # Key-based alignment on ['subject_id', 'side'] (guards against row-order divergence)
    merged = pd.merge(
        phase2_preds_df[['subject_id', 'side', 'true_3class', 'predicted_3class']],
        p12_df[['subject_id', 'side', 'true_3class', 'predicted_3class']],
        on=['subject_id', 'side'],
        suffixes=('_p2', '_p12'),
        how='inner',
    )
    assert len(merged) == 52, (
        f"Key alignment error: matched {len(merged)}/52 feet between Phase 2 and Phase 1.2 predictions. "
        "Check subject_id and side keys for divergence."
    )
    assert (merged['true_3class_p2'] == merged['true_3class_p12']).all(), (
        "Ground truth label divergence detected between Phase 2 and Phase 1.2 test files!"
    )

    p2_correct = (merged['predicted_3class_p2'] == merged['true_3class_p2']).tolist()
    p12_correct = (merged['predicted_3class_p12'] == merged['true_3class_p12']).tolist()

    both_correct = sum(p2 and p12 for p2, p12 in zip(p2_correct, p12_correct))
    p2_correct_p12_wrong = sum(p2 and not p12 for p2, p12 in zip(p2_correct, p12_correct))
    p2_wrong_p12_correct = sum(not p2 and p12 for p2, p12 in zip(p2_correct, p12_correct))
    both_wrong = sum(not p2 and not p12 for p2, p12 in zip(p2_correct, p12_correct))

    discordant = p2_correct_p12_wrong + p2_wrong_p12_correct
    if discordant == 0:
        p_val_exact = 1.0
        chi2_stat = 0.0
        p_val_chi2 = 1.0
    else:
        binom_res = stats.binomtest(p2_correct_p12_wrong, n=discordant, p=0.5, alternative='two-sided')
        p_val_exact = float(binom_res.pvalue)
        chi2_stat = float(((abs(p2_correct_p12_wrong - p2_wrong_p12_correct) - 1.0) ** 2) / discordant)
        p_val_chi2 = float(stats.chi2(df=1).sf(chi2_stat))

    mcnemar_results = {
        'comparison': 'Phase 2 ViT-Tiny vs Phase 1.2 EfficientNet-B0 (Single Checkpoint)',
        'n_test_feet': 52,
        'contingency_table': {
            'both_correct_a': int(both_correct),
            'p2_correct_p12_wrong_b': int(p2_correct_p12_wrong),
            'p2_wrong_p12_correct_c': int(p2_wrong_p12_correct),
            'both_wrong_d': int(both_wrong),
        },
        'discordant_pairs_b_plus_c': int(discordant),
        'exact_binomial_p_value': round(p_val_exact, 6),
        'mcnemar_chi2_statistic': round(chi2_stat, 6),
        'mcnemar_chi2_p_value': round(p_val_chi2, 6),
        'statistically_significant_alpha_0_05': bool(p_val_exact < 0.05),
        'interpretation': (
            "Performance difference is statistically significant (p < 0.05)"
            if p_val_exact < 0.05
            else f"Performance difference is NOT statistically significant (p = {p_val_exact:.4f} >= 0.05). "
                 f"The difference ({p2_correct_p12_wrong} vs {p2_wrong_p12_correct} discordant predictions) is consistent with random sampling noise on n=52."
        )
    }

    os.makedirs(os.path.dirname(out_json_path), exist_ok=True)
    with open(out_json_path, 'w') as f_out:
        json.dump(mcnemar_results, f_out, indent=2)
    logging.info('McNemar paired statistical test saved: %s', out_json_path)
    logging.info('McNemar result: %s', mcnemar_results['interpretation'])


# ---------------------------------------------------------------------------
# Phase 1.2 -- training curves plot with dual-loss caption
# ---------------------------------------------------------------------------

def plot_training_curves_1_2(log_csv_path: str, out_path: str) -> None:
    """Plot Phase 1.2 training curves with dual-loss formulation note.

    train_loss uses OrdinalWeightedCELoss (inflated up to 5x vs val_loss).
    train_loss_unweighted uses plain CE for apples-to-apples comparison with val_loss.
    Both are plotted on the same axis with a caption noting the formulation difference.
    Overfitting diagnosis uses the val_acc / val_wF1 gap, not the loss curves.
    """
    if not os.path.exists(log_csv_path):
        logging.warning('Training log not found, skipping training curves: %s', log_csv_path)
        return

    df = pd.read_csv(log_csv_path)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('Phase 1.2 Training Curves -- EfficientNet-B0 Regional', fontsize=13)

    stage_b_start = df[df['stage'] == 'B']['epoch'].min() if 'B' in df['stage'].values else None

    # --- Loss ---
    ax = axes[0]
    ax.plot(df['epoch'], df['train_loss'],             label='train_loss (OrdinalCE)', color='tomato',      linewidth=1.5)
    ax.plot(df['epoch'], df['train_loss_unweighted'],   label='train_loss_unweighted (plain CE)', color='salmon',   linewidth=1.0, linestyle='--')
    ax.plot(df['epoch'], df['val_loss'],                label='val_loss (plain CE)',   color='steelblue',   linewidth=1.5)
    if stage_b_start is not None:
        ax.axvline(x=stage_b_start, color='gray', linestyle=':', label=f'Stage B start (ep {stage_b_start})')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Loss')
    ax.legend(fontsize=7)
    ax.text(0.01, 0.01,
            'NOTE: train_loss (OrdinalCE) inflated up to 5x vs val_loss (plain CE).\n'
            'Use train_loss_unweighted for apples-to-apples comparison.\n'
            'Overfitting diagnosis: use accuracy/F1 gap, not loss curves.',
            transform=ax.transAxes, fontsize=6, verticalalignment='bottom',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))

    # --- Accuracy ---
    ax = axes[1]
    ax.plot(df['epoch'], df['train_acc'], label='train_acc', color='tomato',    linewidth=1.5)
    ax.plot(df['epoch'], df['val_acc'],   label='val_acc',   color='steelblue', linewidth=1.5)
    if stage_b_start is not None:
        ax.axvline(x=stage_b_start, color='gray', linestyle=':')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.set_title('Accuracy')
    ax.legend()
    ax.set_ylim(0, 1)

    # --- F1 ---
    ax = axes[2]
    ax.plot(df['epoch'], df['val_weighted_f1'], label='val_weighted_F1', color='steelblue', linewidth=1.5)
    ax.plot(df['epoch'], df['val_macro_f1'],    label='val_macro_F1',    color='navy',      linewidth=1.0, linestyle='--')
    if stage_b_start is not None:
        ax.axvline(x=stage_b_start, color='gray', linestyle=':', label=f'Stage B start (ep {stage_b_start})')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('F1')
    ax.set_title('Validation F1')
    ax.legend()
    ax.set_ylim(0, 1)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close()
    logging.info('Training curves saved: %s', out_path)


# ---------------------------------------------------------------------------
# Phase 2 Swin-Tiny & FastViT-SA12 Helpers
# ---------------------------------------------------------------------------


EXPECTED_TEST_FEET = 52
ANTI_MIRROR_BALANCED_MAX_PCT = 50.0
PHASE1_1_UNDER_RATE_PCT = 87.5


@dataclass(frozen=True)
class _Phase2BenchmarkSpec:
    """Uniform phase specification for Swin-Tiny and FastViT-SA12 evaluation."""

    dataset_phase: str
    display_name: str
    builder: Callable[[Mapping[str, Any]], nn.Module]


@dataclass(frozen=True)
class _EvalRuntime:
    """Execution context holding seed, device, and AMP toggle for evaluation."""

    seed: int
    device: torch.device
    use_amp: bool


@dataclass(frozen=True)
class _BenchmarkTestContext:
    """Bundled test dataset, loader, labels, and phase config for checkpoint runs."""

    phase: str
    phase_cfg: Mapping[str, Any]
    spec: _Phase2BenchmarkSpec
    runtime: _EvalRuntime
    test_ds: ThermalDataset
    test_loader: DataLoader[Any]
    expected_labels_3: list[int]
    all_labels_6: list[int]


def _build_swin_benchmark_model(phase_cfg: Mapping[str, Any]) -> nn.Module:
    """Instantiate SwinTinyThermal (2.0 or 2.1) from a phase config block."""
    raw_bottleneck_dim = phase_cfg.get('head_bottleneck_dim')
    raw_dropout_1 = phase_cfg.get('head_dropout_1')
    raw_dropout_2 = phase_cfg.get('head_dropout_2')
    raw_drop_path = phase_cfg.get('drop_path_rate')
    return build_swin_tiny(
        model_name=str(phase_cfg['model']),
        num_classes=int(phase_cfg['num_classes']),
        pretrained=False,
        dropout=float(phase_cfg['dropout']),
        pad_width=(int(phase_cfg['pad_left']), int(phase_cfg['pad_right'])),
        pad_height=(int(phase_cfg['pad_top']), int(phase_cfg['pad_bottom'])),
        pool_type=str(phase_cfg.get('pool_type', 'gap')),
        head_type=str(phase_cfg.get('head_type', 'linear')),
        head_bottleneck_dim=int(raw_bottleneck_dim) if raw_bottleneck_dim is not None else None,
        head_dropout_1=float(raw_dropout_1) if raw_dropout_1 is not None else None,
        head_dropout_2=float(raw_dropout_2) if raw_dropout_2 is not None else None,
        drop_path_rate=float(raw_drop_path) if raw_drop_path is not None else None,
    )


def _build_fastvit_benchmark_model(phase_cfg: Mapping[str, Any]) -> nn.Module:
    """Instantiate FastViTThermal from a phase config block."""
    return build_fastvit(
        model_name=str(phase_cfg['model']),
        num_classes=int(phase_cfg['num_classes']),
        pretrained=False,
        dropout=float(phase_cfg['dropout']),
        pad_width=(int(phase_cfg['pad_left']), int(phase_cfg['pad_right'])),
        pad_height=(int(phase_cfg['pad_top']), int(phase_cfg['pad_bottom'])),
    )


PHASE2_BENCHMARK_SPECS: dict[str, _Phase2BenchmarkSpec] = {
    'phase2_swin': _Phase2BenchmarkSpec(
        dataset_phase='2_swin',
        display_name='Phase 2 Swin-Tiny',
        builder=_build_swin_benchmark_model,
    ),
    'phase2_1_swin': _Phase2BenchmarkSpec(
        dataset_phase='2_1_swin',
        display_name='Phase 2.1 Swin-Tiny',
        builder=_build_swin_benchmark_model,
    ),
    'phase2_fastvit': _Phase2BenchmarkSpec(
        dataset_phase='2_fastvit',
        display_name='Phase 2 FastViT-SA12',
        builder=_build_fastvit_benchmark_model,
    ),
}

CHECKPOINT_CONFIG_KEYS: dict[str, str] = {
    'overall': 'out_checkpoint_best',
    'stage_a': 'out_checkpoint_best_stage_a',
    'stage_b': 'out_checkpoint_best_stage_b',
}


def _get_phase2_benchmark_spec(phase: str) -> _Phase2BenchmarkSpec:
    """Look up the benchmark specification for Swin-Tiny or FastViT-SA12."""
    if phase not in PHASE2_BENCHMARK_SPECS:
        valid = ', '.join(sorted(PHASE2_BENCHMARK_SPECS))
        raise ValueError(f"Unsupported benchmark phase '{phase}'. Expected one of: {valid}")
    return PHASE2_BENCHMARK_SPECS[phase]


def resolve_checkpoint_scopes(checkpoint_arg: str) -> list[str]:
    """Resolve CLI --checkpoint argument into an ordered list of scopes."""
    if checkpoint_arg == 'all':
        return ['overall', 'stage_a', 'stage_b']
    if checkpoint_arg in CHECKPOINT_CONFIG_KEYS:
        return [checkpoint_arg]
    valid = ', '.join([*CHECKPOINT_CONFIG_KEYS.keys(), 'all'])
    raise ValueError(f"Unsupported checkpoint scope '{checkpoint_arg}'. Expected one of: {valid}")


def build_phase2_benchmark_model(phase: str, phase_cfg: Mapping[str, Any]) -> nn.Module:
    """Instantiate Swin-Tiny (2.0 / 2.1) or FastViT-SA12 purely from config.yaml parameters."""
    return _get_phase2_benchmark_spec(phase).builder(phase_cfg)


def _autocast_context(device: torch.device, use_amp: bool) -> AbstractContextManager[Any]:
    """Return CUDA FP16 autocast context when enabled on CUDA, else nullcontext."""
    if use_amp and device.type == 'cuda':
        return torch.amp.autocast('cuda')
    return nullcontext()


@torch.no_grad()
def evaluate_tta_views(
    model: nn.Module,
    dataset: Dataset[Any],
    phase_cfg: Mapping[str, Any],
    seed: int,
    device: torch.device,
    use_amp: bool,
) -> tuple[list[int], list[int], list[int]]:
    """Run seeded TTA once per image for both averaged and per-view confusion matrices.

    Generates `tta_n_augments` views per sample (view 0 is always the un-augmented
    original image followed by `tta_n_augments - 1` transforms from
    `build_tta_transforms(phase_cfg)`). Both returned prediction lists derive from
    the exact same forward pass over the identical seeded views.
    """
    n_augments = int(phase_cfg['tta_n_augments'])
    if n_augments < 1:
        raise ValueError(f'tta_n_augments must be >= 1, got {n_augments}')

    model.eval()
    tta_transforms = build_tta_transforms(dict(phase_cfg))

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda' and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tta_avg_preds: list[int] = []
    tta_per_view_labels: list[int] = []
    tta_per_view_preds: list[int] = []

    sample_count = len(dataset)  # type: ignore[arg-type]
    if sample_count == 0:
        raise ValueError('TTA dataset contains 0 samples.')

    for idx in range(sample_count):
        image, label = dataset[idx]
        views = [image] + [tta_transforms(image) for _ in range(n_augments - 1)]
        views_batch = torch.stack(views, dim=0).to(device, non_blocking=True)

        with _autocast_context(device, use_amp):
            logits = model(views_batch)
        if not torch.isfinite(logits).all():
            raise RuntimeError(f'Non-finite logits encountered during TTA inference on sample {idx}.')

        probs = torch.softmax(logits.float(), dim=1)
        avg_pred = int(probs.mean(dim=0).argmax().item())
        view_preds = [int(pred_idx) for pred_idx in probs.argmax(dim=1).cpu().tolist()]

        tta_avg_preds.append(avg_pred)
        tta_per_view_labels.extend([int(label)] * n_augments)
        tta_per_view_preds.extend(view_preds)

    return tta_avg_preds, tta_per_view_labels, tta_per_view_preds


def _format_stage_provenance(
    ckpt: Mapping[str, Any],
    phase_cfg: Mapping[str, Any],
) -> tuple[int, str]:
    """Extract checkpoint epoch and format human-readable Stage A/B provenance."""
    ckpt_epoch = int(ckpt.get('epoch', -1))
    stage_a_cutoff = int(phase_cfg['stage_a_epochs'])
    stage_b_total = int(phase_cfg['stage_b_epochs'])
    ckpt_stage = ckpt.get('stage')
    is_stage_a = (ckpt_stage == 'A') or (ckpt_stage is None and ckpt_epoch <= stage_a_cutoff)
    if is_stage_a:
        return ckpt_epoch, f'Stage A (Linear Probe / Backbone Frozen, Epoch {ckpt_epoch}/{stage_a_cutoff})'
    return ckpt_epoch, f'Stage B (Selective Fine-Tuning, Epoch {ckpt_epoch - stage_a_cutoff}/{stage_b_total})'


@torch.no_grad()
def _run_single_pass_inference(
    model: nn.Module,
    loader: DataLoader[Any],
    runtime: _EvalRuntime,
) -> tuple[list[int], list[int]]:
    """Run deterministic un-augmented single-pass inference across a DataLoader."""
    model.eval()
    all_labels: list[int] = []
    all_preds: list[int] = []
    for images, labels in loader:
        images = images.to(runtime.device, non_blocking=True)
        with _autocast_context(runtime.device, runtime.use_amp):
            logits = model(images)
        if not torch.isfinite(logits).all():
            raise RuntimeError('Non-finite logits encountered during single-pass test inference.')
        preds = logits.argmax(dim=1)
        all_preds.extend(int(pred_idx) for pred_idx in preds.cpu().tolist())
        all_labels.extend(int(lbl) for lbl in labels.tolist())
    return all_labels, all_preds


def _save_anti_mirror_summary(
    phase: str,
    ckpt_epoch: int,
    stage_provenance: str,
    all_labels: list[int],
    all_preds: list[int],
    subj_df: pd.DataFrame,
    out_path: str,
    checkpoint_scope: str | None = None,
) -> dict[str, Any]:
    """Compute and save clinical anti-mirror safety metrics JSON (without TTA)."""
    acc = accuracy_score(all_labels, all_preds)
    wf1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    mf1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

    logging.info('--- Anti-mirror safety check ---')
    under_count = sum(1 for true_cls, pred_cls in zip(all_labels, all_preds) if true_cls > pred_cls)
    over_count = sum(1 for true_cls, pred_cls in zip(all_labels, all_preds) if pred_cls > true_cls)
    error_count = sum(1 for true_cls, pred_cls in zip(all_labels, all_preds) if true_cls != pred_cls)
    under_rate = (100.0 * under_count / error_count) if error_count > 0 else 0.0

    rep = classification_report(
        all_labels,
        all_preds,
        labels=list(range(len(CLASS_NAMES_3))),
        target_names=CLASS_NAMES_3,
        output_dict=True,
        zero_division=0,
    )
    healthy_rec = rep['Healthy']['recall'] * 100.0
    low_rec = rep['Low_Severity']['recall'] * 100.0
    high_rec = rep['High_Severity']['recall'] * 100.0

    anti_mirror_balanced = bool(under_rate <= ANTI_MIRROR_BALANCED_MAX_PCT)
    beats_phase1_1 = bool(under_rate < PHASE1_1_UNDER_RATE_PCT) if error_count > 0 else True
    logging.info(
        'Anti-mirror [%s]: errors=%d (under=%d, over=%d) | under-rate=%.1f%% | '
        'balanced_gate (<=%.1f%%)=%s | beats_phase1_1 (<%.1f%%)=%s',
        checkpoint_scope or phase,
        error_count,
        under_count,
        over_count,
        under_rate,
        ANTI_MIRROR_BALANCED_MAX_PCT,
        anti_mirror_balanced,
        PHASE1_1_UNDER_RATE_PCT,
        beats_phase1_1,
    )

    n_subj = len(subj_df)
    pair_correct = int(subj_df['subject_correct_single'].sum())
    pair_wrong = int((~subj_df['subject_correct_single'] & ~subj_df['split_case']).sum())
    split_count = int(subj_df['split_case'].sum())

    summary_data: dict[str, Any] = {'phase': phase}
    if checkpoint_scope is not None:
        summary_data['checkpoint_scope'] = checkpoint_scope
    summary_data.update({
        'checkpoint_epoch': ckpt_epoch,
        'stage_provenance': stage_provenance,
        'total_test_feet': len(all_labels),
        'total_test_subjects': n_subj,
        'test_accuracy': round(float(acc), 6),
        'test_weighted_f1': round(float(wf1), 6),
        'test_macro_f1': round(float(mf1), 6),
        'high_severity_recall_pct': round(float(high_rec), 2),
        'low_severity_recall_pct': round(float(low_rec), 2),
        'healthy_recall_pct': round(float(healthy_rec), 2),
        'total_errors': int(error_count),
        'under_estimation_errors': int(under_count),
        'over_estimation_errors': int(over_count),
        'under_estimation_rate_pct': round(float(under_rate), 2),
    })
    if checkpoint_scope is None:
        summary_data['anti_mirror_check_passed'] = anti_mirror_balanced
    summary_data.update({
        'anti_mirror_balanced_gate': anti_mirror_balanced,
        'beats_phase1_1_baseline_gate': beats_phase1_1,
        'subject_level': {
            'both_feet_correct': pair_correct,
            'both_feet_wrong': pair_wrong,
            'split_discordant': split_count,
            'subject_accuracy_pct': round(100.0 * pair_correct / n_subj, 2) if n_subj > 0 else 0.0,
        },
    })
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as json_file:
        json.dump(summary_data, json_file, indent=2)
    logging.info('Anti-mirror summary JSON saved (%s): %s', checkpoint_scope or phase, out_path)
    return summary_data


def _evaluate_single_pass_reports(
    model: nn.Module,
    ctx: _BenchmarkTestContext,
    scope: str,
    ckpt: Mapping[str, Any],
    eval_out: Mapping[str, Any],
) -> tuple[list[int], dict[str, Any]]:
    """Run single-pass evaluation, enforce alignment, and save CSV, JSON, and standard CM."""
    ckpt_epoch, stage_provenance = _format_stage_provenance(ckpt, ctx.phase_cfg)
    logging.info(
        'Evaluating [%s] checkpoint: Epoch=%d -> %s, Val Weighted-F1=%.4f',
        scope,
        ckpt_epoch,
        stage_provenance,
        ckpt.get('val_weighted_f1', ckpt.get('best_val_f1', float('nan'))),
    )

    all_labels, all_preds = _run_single_pass_inference(model, ctx.test_loader, ctx.runtime)
    assert len(all_preds) == len(ctx.test_ds.df) == EXPECTED_TEST_FEET, (
        f'Sample count mismatch: {len(all_preds)} predictions vs {len(ctx.test_ds.df)} manifest rows.'
    )
    assert all_labels == ctx.expected_labels_3, (
        'CRITICAL INVARIANT VIOLATION: DataLoader labels do not match test_ds.df sequence! '
        'Risk of silent subject_id-to-prediction misalignment.'
    )

    label_names = CLASS_NAMES_3
    label_indices = list(range(len(label_names)))
    logging.info(
        '\nClassification Report (%s [%s] single-pass):\n%s',
        ctx.phase,
        scope,
        classification_report(
            all_labels,
            all_preds,
            labels=label_indices,
            target_names=label_names,
            zero_division=0,
        ),
    )

    save_classification_report_csv(
        all_labels,
        all_preds,
        label_names,
        project_path(str(eval_out['test_report'])),
    )
    save_test_predictions_csv_1_1(
        ctx.test_ds.df,
        all_labels,
        all_preds,
        ctx.all_labels_6,
        project_path(str(eval_out['test_preds'])),
    )

    subj_df = compute_subject_level_metrics(ctx.test_ds.df, all_preds, 'single')
    log_subject_level_summary(subj_df, 'single')
    subject_report_path = project_path(str(eval_out['subject_report']))
    os.makedirs(os.path.dirname(subject_report_path), exist_ok=True)
    subj_df.to_csv(subject_report_path, index=False)
    logging.info('Subject-level report CSV saved (%s): %s', scope, subject_report_path)

    summary_data = _save_anti_mirror_summary(
        phase=ctx.phase,
        ckpt_epoch=ckpt_epoch,
        stage_provenance=stage_provenance,
        all_labels=all_labels,
        all_preds=all_preds,
        subj_df=subj_df,
        out_path=project_path(str(eval_out['anti_mirror_json'])),
        checkpoint_scope=scope,
    )

    cm_std = confusion_matrix(all_labels, all_preds, labels=label_indices)
    save_confusion_matrix(
        cm_std,
        project_path(str(eval_out['cm_plot'])),
        label_names,
        title=f'{ctx.spec.display_name} [{scope}] -- Standard Test CM (n={len(all_labels)} feet)',
    )
    return all_labels, summary_data


def _evaluate_and_plot_tta(
    model: nn.Module,
    ctx: _BenchmarkTestContext,
    scope: str,
    all_labels: list[int],
    eval_out: Mapping[str, Any],
) -> None:
    """Run seeded TTA once and render prob-averaged and pooled per-view CM PNGs."""
    label_names = CLASS_NAMES_3
    label_indices = list(range(len(label_names)))
    n_feet = len(all_labels)
    n_augments = int(ctx.phase_cfg['tta_n_augments'])

    tta_avg_preds, tta_view_labels, tta_view_preds = evaluate_tta_views(
        model=model,
        dataset=ctx.test_ds,
        phase_cfg=ctx.phase_cfg,
        seed=ctx.runtime.seed,
        device=ctx.runtime.device,
        use_amp=ctx.runtime.use_amp,
    )
    assert len(tta_avg_preds) == n_feet == EXPECTED_TEST_FEET, (
        f'TTA prob-avg count mismatch: expected {EXPECTED_TEST_FEET}, got {len(tta_avg_preds)}'
    )
    assert len(tta_view_preds) == len(tta_view_labels) == n_feet * n_augments, (
        f'TTA per-view count mismatch: expected {n_feet * n_augments}, got {len(tta_view_preds)}'
    )

    cm_tta_avg = confusion_matrix(all_labels, tta_avg_preds, labels=label_indices)
    save_confusion_matrix(
        cm_tta_avg,
        project_path(str(eval_out['cm_tta_avg_plot'])),
        label_names,
        title=(
            f'{ctx.spec.display_name} [{scope}] -- Prob-Averaged TTA CM '
            f'(n={n_feet} feet, {n_augments}x views)'
        ),
    )

    n_views = len(tta_view_preds)
    cm_tta_views = confusion_matrix(tta_view_labels, tta_view_preds, labels=label_indices)
    save_confusion_matrix(
        cm_tta_views,
        project_path(str(eval_out['cm_tta_per_view_plot'])),
        label_names,
        title=(
            f'{ctx.spec.display_name} [{scope}] -- Pooled Per-View TTA CM '
            f'(n={n_views} views: {n_feet} feet x {n_augments} TTA)'
        ),
    )


def run_phase2_benchmark_evaluation(
    cfg_all: Mapping[str, Any],
    phase: str,
    checkpoint_arg: str,
    device: torch.device | None = None,
) -> dict[str, dict[str, Any]]:
    """Run Phase 2 Swin-Tiny or FastViT-SA12 evaluation across selected checkpoints."""
    spec = _get_phase2_benchmark_spec(phase)
    eval_device = device if device is not None else DEVICE
    phase_cfg = cfg_all[phase]
    scopes = resolve_checkpoint_scopes(checkpoint_arg)
    runtime = _EvalRuntime(
        seed=int(cfg_all['seed']),
        device=eval_device,
        use_amp=bool(phase_cfg.get('use_amp', False)) and (eval_device.type == 'cuda'),
    )

    logging.info(
        'Phase: %s | Checkpoints: %s | Device: %s | AMP: %s',
        phase,
        scopes,
        runtime.device,
        runtime.use_amp,
    )
    logging.info('=' * 60)

    ckpt_paths: dict[str, str] = {}
    for scope in scopes:
        ckpt_path = project_path(str(phase_cfg[CHECKPOINT_CONFIG_KEYS[scope]]))
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(
                f'Checkpoint not found ({scope}): {ckpt_path}\n'
                'Run the corresponding train script first.'
            )
        ckpt_paths[scope] = ckpt_path

    manifest_path = project_path(str(cfg_all['phase0_outputs']['preprocessing_manifest']))
    test_ds = ThermalDataset('test', manifest_path, augment=False, phase=spec.dataset_phase)
    test_loader: DataLoader[Any] = DataLoader(
        test_ds,
        batch_size=int(phase_cfg['batch_size']),
        shuffle=False,
        num_workers=int(phase_cfg['num_workers']),
        pin_memory=bool(phase_cfg['pin_memory']),
        drop_last=False,
    )

    ctx = _BenchmarkTestContext(
        phase=phase,
        phase_cfg=phase_cfg,
        spec=spec,
        runtime=runtime,
        test_ds=test_ds,
        test_loader=test_loader,
        expected_labels_3=[SEVERITY_MAP[cls_name] for cls_name in test_ds.df['model_class']],
        all_labels_6=[CLASS_NAMES.index(cls_name) for cls_name in test_ds.df['model_class']],
    )
    model = build_phase2_benchmark_model(phase, phase_cfg).to(runtime.device)

    results: dict[str, dict[str, Any]] = {}
    for scope in scopes:
        ckpt = torch.load(ckpt_paths[scope], map_location=runtime.device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()

        eval_out = phase_cfg['eval_outputs'][scope]
        all_labels, summary_data = _evaluate_single_pass_reports(model, ctx, scope, ckpt, eval_out)
        _evaluate_and_plot_tta(model, ctx, scope, all_labels, eval_out)
        results[scope] = summary_data

    logging.info('%s evaluation complete (%s).', spec.display_name, ', '.join(scopes))
    return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for phase-aware test-set evaluation."""
    parser = argparse.ArgumentParser(description='ThermoGuard-DFU Phase-Aware Evaluation')
    parser.add_argument(
        '--phase', type=str, default='phase1_0',
        help=(
            "Config key to use (e.g. 'phase1_0', 'phase1_1', 'phase1_2', "
            "'phase2', 'phase2_swin', 'phase2_1_swin', 'phase2_fastvit'). Default: phase1_0"
        ),
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        choices=['overall', 'stage_a', 'stage_b', 'all'],
        default='all',
        help='Phase 2 Swin/FastViT checkpoint scope to evaluate (default: all).',
    )
    parser.add_argument(
        '--use-tta', action='store_true',
        help='Phase 1.2: apply test-time augmentation (8 views, half training range).',
    )
    parser.add_argument(
        '--use-prob-ensemble', action='store_true',
        help='Phase 1.2: average softmax across plateau checkpoints (primary ensemble method).',
    )
    parser.add_argument(
        '--use-weight-avg', action='store_true',
        help='Phase 1.2: weight-average plateau checkpoints + BN recalibration (secondary).',
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@torch.no_grad()
def main() -> None:
    """Run test-set evaluation using the best checkpoint for the specified phase."""
    args = parse_args()

    with open(project_path('config.yaml')) as f:
        cfg = yaml.safe_load(f)

    if args.phase not in cfg:
        raise KeyError(
            f"Phase key '{args.phase}' not found in config.yaml. "
            f"Available keys: {list(cfg.keys())}"
        )

    if args.phase in PHASE2_BENCHMARK_SPECS:
        run_phase2_benchmark_evaluation(cfg, args.phase, args.checkpoint, device=DEVICE)
        return

    phase_cfg  = cfg[args.phase]
    phase0_out = cfg['phase0_outputs']
    is_phase11 = (args.phase == 'phase1_1')
    is_phase12 = (args.phase == 'phase1_2')
    is_phase2  = (args.phase == 'phase2')

    manifest_path   = project_path(phase0_out['preprocessing_manifest'])
    checkpoint_path = project_path(phase_cfg['out_checkpoint_best'])
    out_cm_path     = project_path(phase_cfg['out_cm_plot'])
    out_report_csv  = project_path(phase_cfg['out_test_report'])
    out_preds_csv   = project_path(phase_cfg['out_test_preds'])

    logging.info('Phase: %s | Device: %s | AMP: %s', args.phase, DEVICE, USE_AMP)
    logging.info('=' * 60)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f'Checkpoint not found: {checkpoint_path}\n'
            f'Run the corresponding train script first.'
        )

    ckpt = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)

    # Checkpoint provenance inspection
    ckpt_epoch, stage_provenance = _format_stage_provenance(ckpt, phase_cfg)
    logging.info('Checkpoint loaded: Epoch=%d -> %s, Val Weighted-F1=%.4f',
                 ckpt_epoch, stage_provenance,
                 ckpt.get('val_weighted_f1', ckpt.get('best_val_f1', float('nan'))))

    # --- Build model ---
    if is_phase2:
        label_names = CLASS_NAMES_3
        model = build_vit_tiny(
            num_classes=phase_cfg['num_classes'],
            pretrained=False,
            dropout=phase_cfg['dropout'],
            pad_width=(phase_cfg['pad_left'], phase_cfg['pad_right']),
        )
    elif is_phase12:
        label_names = CLASS_NAMES_3
        model = build_efficientnet_b0_v3(
            num_classes=phase_cfg['num_classes'], pretrained=False, cfg=phase_cfg,
        )
    elif is_phase11:
        label_names = CLASS_NAMES_3
        model = build_efficientnet_b0_v2(
            num_classes=phase_cfg['num_classes'], pretrained=False, cfg=phase_cfg,
        )
    else:
        label_names = CLASS_NAMES
        model = build_efficientnet_b0(
            num_classes=phase_cfg['num_classes'], pretrained=False,
        )

    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(DEVICE)
    model.eval()

    # --- Dataset ---
    if is_phase2:
        dataset_phase = '2'
    elif is_phase12:
        dataset_phase = '1_2'
    elif is_phase11:
        dataset_phase = '1_1'
    else:
        dataset_phase = '1_0'

    test_ds = ThermalDataset('test', manifest_path, augment=False, phase=dataset_phase)
    test_loader = DataLoader(
        test_ds,
        batch_size=phase_cfg['batch_size'],
        shuffle=False,
        num_workers=phase_cfg['num_workers'],
        pin_memory=phase_cfg['pin_memory'],
        drop_last=False,
    )

    # ---------------------------------------------------------------------------
    # Standard single-checkpoint evaluation (all phases)
    # ---------------------------------------------------------------------------
    all_preds, all_labels = [], []
    for images, labels in test_loader:
        images = images.to(DEVICE, non_blocking=True)
        preds  = model(images).argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.tolist())

    # Strict alignment assertion tripwires (fixes Round 1 review bug)
    assert len(all_preds) == len(test_ds.df) == 52, (
        f"Sample count mismatch: {len(all_preds)} predictions vs {len(test_ds.df)} manifest rows."
    )
    if is_phase2 or is_phase11 or is_phase12:
        expected_labels_3 = [SEVERITY_MAP[c] for c in test_ds.df['model_class']]
        assert all_labels == expected_labels_3, (
            "CRITICAL INVARIANT VIOLATION: DataLoader labels do not match test_ds.df sequence! "
            "Risk of silent subject_id-to-prediction misalignment."
        )

    logging.info(
        '\nClassification Report (single checkpoint):\n%s',
        classification_report(all_labels, all_preds, target_names=label_names, zero_division=0),
    )
    acc = accuracy_score(all_labels, all_preds)
    wf1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    mf1 = f1_score(all_labels, all_preds, average='macro',    zero_division=0)
    logging.info('Test Accuracy:     %.4f', acc)
    logging.info('Test Weighted-F1:  %.4f', wf1)
    logging.info('Test Macro-F1:     %.4f', mf1)

    save_confusion_matrix(confusion_matrix(all_labels, all_preds), out_cm_path, label_names)
    save_classification_report_csv(all_labels, all_preds, label_names, out_report_csv)

    # ---------------------------------------------------------------------------
    # Phase 2 Specific Output Handling
    # ---------------------------------------------------------------------------
    if is_phase2:
        all_labels_6 = [
            CLASS_NAMES.index(row['model_class']) for _, row in test_ds.df.iterrows()
        ]
        # Foot-level predictions CSV
        preds_df = pd.DataFrame({
            'subject_id':        test_ds.df['subject_id'].values,
            'side':              test_ds.df['side'].values,
            'true_6class':       [CLASS_NAMES[i]   for i in all_labels_6],
            'true_3class':       [CLASS_NAMES_3[i] for i in all_labels],
            'predicted_3class':  [CLASS_NAMES_3[i] for i in all_preds],
        })
        os.makedirs(os.path.dirname(project_path(out_preds_csv)), exist_ok=True)
        preds_df.to_csv(project_path(out_preds_csv), index=False)
        logging.info('Foot-level predictions CSV saved: %s (%d rows)', out_preds_csv, len(preds_df))

        # Subject-level aggregated report CSV
        subj_df = compute_subject_level_metrics(test_ds.df, all_preds, 'single')
        log_subject_level_summary(subj_df, 'single')
        subject_report_path = project_path(phase_cfg['out_subject_report'])
        os.makedirs(os.path.dirname(subject_report_path), exist_ok=True)
        subj_df.to_csv(subject_report_path, index=False)
        logging.info('Subject-level report CSV saved: %s', subject_report_path)

        # Anti-mirror clinical safety check & persistent JSON summary
        anti_mirror_json_path = project_path(
            phase_cfg.get('out_anti_mirror_json', 'outputs/phase2_vit/metrics/phase2_anti_mirror_summary.json')
        )
        _save_anti_mirror_summary(
            phase=args.phase,
            ckpt_epoch=ckpt_epoch,
            stage_provenance=stage_provenance,
            all_labels=all_labels,
            all_preds=all_preds,
            subj_df=subj_df,
            out_path=anti_mirror_json_path,
            checkpoint_scope=None,
        )

        # Paired McNemar's significance test against Phase 1.2 CNN baseline (key-based alignment)
        phase1_2_preds_csv = project_path(cfg['phase1_2']['out_test_preds'])
        mcnemar_json_path  = project_path(phase_cfg.get('out_mcnemar_json', 'outputs/phase2_vit/metrics/phase2_mcnemar_significance_vs_phase1_2.json'))
        run_mcnemar_test(preds_df, phase1_2_preds_csv, mcnemar_json_path)

        logging.info('Phase 2 baseline evaluation complete.')
        return

    # ---------------------------------------------------------------------------
    # Phase 1.0 / 1.1 specific outputs (no further steps)
    # ---------------------------------------------------------------------------
    if is_phase11:
        all_labels_6 = [
            CLASS_NAMES.index(row['model_class']) for _, row in test_ds.df.iterrows()
        ]
        save_test_predictions_csv_1_1(
            test_ds.df, all_labels, all_preds, all_labels_6, out_preds_csv,
        )
        return

    if not is_phase12:
        save_test_predictions_csv_1_0(test_ds.df, all_labels, all_preds, out_preds_csv)
        return

    # ---------------------------------------------------------------------------
    # Phase 1.2 -- TTA and/or probability ensemble
    # ---------------------------------------------------------------------------
    all_labels_6 = [
        CLASS_NAMES.index(row['model_class']) for _, row in test_ds.df.iterrows()
    ]

    # Initialise per-sample probability containers
    all_preds_tta      = []
    all_preds_ensemble = []

    tta_transforms = build_tta_transforms(phase_cfg)
    n_augments     = phase_cfg['tta_n_augments']

    # Find available plateau checkpoints
    ckpt_dir = project_path(os.path.dirname(phase_cfg['out_checkpoint_best']))
    plateau_epoch_keys = phase_cfg['stage_b_checkpoint_epochs']
    stage_b_start_abs  = phase_cfg['stage_a_epochs']
    plateau_paths = []
    for rel_ep in plateau_epoch_keys:
        abs_ep   = stage_b_start_abs + rel_ep
        ckpt_p   = os.path.join(ckpt_dir, f'phase1_2_stage_b_ep{abs_ep}.pth')
        if os.path.exists(ckpt_p):
            plateau_paths.append(ckpt_p)
    if plateau_paths:
        logging.info('Found %d plateau checkpoints for ensemble.', len(plateau_paths))
    else:
        logging.warning(
            'No plateau checkpoints found in %s -- '
            'probability ensemble and weight averaging will be skipped.', ckpt_dir,
        )

    # Load all plateau state dicts once (avoid 52 x N disk reads)
    ensemble_state_dicts = load_ensemble_state_dicts(plateau_paths, DEVICE) if plateau_paths else []

    # Per-image inference
    for i in range(len(test_ds)):
        image, _ = test_ds[i]
        image = image.to(DEVICE)

        # TTA prediction
        if args.use_tta:
            probs_tta = predict_with_tta(model, image, n_augments, tta_transforms)
            all_preds_tta.append(probs_tta.argmax().item())

        # Probability ensemble prediction (primary; also applies TTA if --use-tta is set)
        if args.use_prob_ensemble and ensemble_state_dicts:
            probs_ensemble = predict_with_checkpoint_ensemble(
                model, image, ensemble_state_dicts, DEVICE,
            )
            if args.use_tta:
                # Combined: average across checkpoints AND augmented views
                tta_probs_per_ckpt = []
                for sd in ensemble_state_dicts:
                    model.load_state_dict(sd)
                    model.eval()
                    probs_ckpt = predict_with_tta(model, image, n_augments, tta_transforms)
                    tta_probs_per_ckpt.append(probs_ckpt)
                probs_ensemble = torch.stack(tta_probs_per_ckpt).mean(dim=0)
            all_preds_ensemble.append(probs_ensemble.argmax().item())

    # Restore best checkpoint weights for any post-loop code
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # ---------------------------------------------------------------------------
    # Phase 1.2 -- weight averaging + BN recalibration (secondary comparison)
    # ---------------------------------------------------------------------------
    all_preds_weight_avg = []
    if args.use_weight_avg and plateau_paths:
        logging.info('Running weight averaging + BN recalibration (secondary method)...')
        train_ds = ThermalDataset('train', manifest_path, augment=True, phase='1_2')
        train_loader_recal = DataLoader(
            train_ds,
            batch_size=phase_cfg['batch_size'],
            shuffle=True,
            num_workers=phase_cfg['num_workers'],
            pin_memory=phase_cfg['pin_memory'],
            drop_last=True,
        )
        load_averaged_checkpoint(model, plateau_paths, DEVICE)
        recalibrate_bn_after_averaging(model, train_loader_recal, n_batches=phase_cfg['bn_recal_n_batches'])
        # Save averaged checkpoint
        avg_ckpt_path = project_path(phase_cfg['out_checkpoint_avg'])
        os.makedirs(os.path.dirname(avg_ckpt_path), exist_ok=True)
        torch.save({'model_state_dict': model.state_dict(), 'source': 'weight_average_bn_recal'}, avg_ckpt_path)
        logging.info('Weight-averaged + BN-recalibrated checkpoint saved: %s', avg_ckpt_path)

        model.eval()
        with torch.no_grad():
            for images, _ in test_loader:
                images = images.to(DEVICE, non_blocking=True)
                preds  = model(images).argmax(dim=1)
                all_preds_weight_avg.extend(preds.cpu().tolist())
        logging.info(
            'Weight avg test Weighted-F1: %.4f',
            f1_score(all_labels, all_preds_weight_avg, average='weighted', zero_division=0),
        )

    # ---------------------------------------------------------------------------
    # Phase 1.2 -- foot-level predictions CSV (all inference modes)
    # ---------------------------------------------------------------------------
    preds_df = pd.DataFrame({
        'subject_id':        test_ds.df['subject_id'].values,
        'side':              test_ds.df['side'].values,
        'true_6class':       [CLASS_NAMES[i]   for i in all_labels_6],
        'true_3class':       [CLASS_NAMES_3[i] for i in all_labels],
        'predicted_3class':  [CLASS_NAMES_3[i] for i in all_preds],
    })
    if all_preds_tta:
        preds_df['predicted_3class_tta'] = [CLASS_NAMES_3[i] for i in all_preds_tta]
    if all_preds_ensemble:
        preds_df['predicted_3class_ensemble'] = [CLASS_NAMES_3[i] for i in all_preds_ensemble]
    if all_preds_weight_avg:
        preds_df['predicted_3class_weight_avg'] = [CLASS_NAMES_3[i] for i in all_preds_weight_avg]
    os.makedirs(os.path.dirname(project_path(out_preds_csv)), exist_ok=True)
    preds_df.to_csv(project_path(out_preds_csv), index=False)
    logging.info('Foot-level predictions CSV saved: %s', out_preds_csv)

    # ---------------------------------------------------------------------------
    # Phase 1.2 -- subject-level metrics
    # ---------------------------------------------------------------------------
    subj_dfs = []
    subj_df_single = compute_subject_level_metrics(test_ds.df, all_preds, 'single')
    log_subject_level_summary(subj_df_single, 'single')
    subj_dfs.append(subj_df_single)

    if all_preds_tta:
        subj_df_tta = compute_subject_level_metrics(test_ds.df, all_preds_tta, 'tta')
        log_subject_level_summary(subj_df_tta, 'tta')
        subj_dfs.append(subj_df_tta.drop(columns=['true_3class', 'split_case']))

    if all_preds_ensemble:
        subj_df_ens = compute_subject_level_metrics(test_ds.df, all_preds_ensemble, 'ensemble')
        log_subject_level_summary(subj_df_ens, 'ensemble')
        subj_dfs.append(subj_df_ens.drop(columns=['true_3class', 'split_case']))

    if all_preds_weight_avg:
        subj_df_wavg = compute_subject_level_metrics(test_ds.df, all_preds_weight_avg, 'weight_avg')
        log_subject_level_summary(subj_df_wavg, 'weight_avg')
        subj_dfs.append(subj_df_wavg.drop(columns=['true_3class', 'split_case']))

    import functools
    subject_report = functools.reduce(
        lambda l, r: l.merge(r, on='subject_id'), subj_dfs,
    )
    subject_report_path = project_path(phase_cfg['out_subject_report'])
    os.makedirs(os.path.dirname(subject_report_path), exist_ok=True)
    subject_report.to_csv(subject_report_path, index=False)
    logging.info('Subject-level report CSV saved: %s', subject_report_path)

    # ---------------------------------------------------------------------------
    # Phase 1.2 -- training curves
    # ---------------------------------------------------------------------------
    log_csv_path = project_path(phase_cfg['out_metrics_log'])
    plot_training_curves_1_2(log_csv_path, project_path(phase_cfg['out_curves_plot']))

    # ---------------------------------------------------------------------------
    # Phase 1.2 -- anti-mirror safety check (acceptance threshold)
    # ---------------------------------------------------------------------------
    logging.info('--- Anti-mirror safety check ---')
    under_count = sum(1 for t, p in zip(all_labels, all_preds) if t > p)
    over_count  = sum(1 for t, p in zip(all_labels, all_preds) if p > t)
    error_count = sum(1 for t, p in zip(all_labels, all_preds) if t != p)
    logging.info(
        'Errors: total=%d | under-estimation=%d | over-estimation=%d',
        error_count, under_count, over_count,
    )
    if over_count > under_count:
        logging.warning(
            'ANTI-MIRROR CHECK FAILED: over-estimation (%d) > under-estimation (%d). '
            'Ordinal loss may have flipped the bias. Consider reducing ordinal_under_penalty.',
            over_count, under_count,
        )
    elif error_count > 0 and under_count / error_count >= 0.875:
        logging.warning(
            'Under-estimation rate %.1f%% still >= 87.5%% threshold. '
            'Ordinal loss may not have reduced systematic under-estimation.',
            100.0 * under_count / error_count,
        )
    else:
        logging.info(
            'Anti-mirror check passed. Under-estimation rate: %.1f%%.',
            100.0 * under_count / error_count if error_count > 0 else 0.0,
        )

    logging.info('Phase 1.2 evaluation complete.')


if __name__ == '__main__':
    main()
