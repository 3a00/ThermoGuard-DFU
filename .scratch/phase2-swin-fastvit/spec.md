# Phase 2 — Swin Transformer & FastViT Benchmarks for Plantar Thermogram Risk Assessment

**Status:** ready-for-agent

## Problem Statement

Phase 1 established convolutional baselines (EfficientNet-B0, up to 73.08% single-checkpoint / 80.77% TTA+ensemble test accuracy) and Phase 2 established a pure isotropic Vision Transformer baseline (`vit_tiny_patch16_224`, 88.46% test accuracy, 0.8842 weighted F1) on the locked 1-fold split of the IEEE Plantar Thermogram Database. However, isotropic ViTs lack hierarchical multi-scale spatial inductive bias, whereas convolutional backbones lack long-range cross-angiosome attention. Evaluating both a hierarchical shifted-window transformer (**Swin-Tiny**) and a modern hybrid convolutional-attention transformer (**FastViT-SA12**) under a unified, config-driven pipeline on the identical locked 1-fold split will clarify whether hierarchical local-to-global attention or hybrid RepMixer + self-attention improves diabetic foot ulcer (DFU) Severity Grade prediction and clinical under-diagnosis safety on small medical datasets.

## Solution

Implement two sibling Phase 2 tracks — `phase2_swin` (`swin_tiny_patch4_window7_224.ms_in1k`) and `phase2_fastvit` (`fastvit_sa12.apple_in1k`) — on the existing locked 1-fold CSV split (`outputs/phase0_prep/preprocessing_manifest.csv`: 116 train / 25 val / 26 test subjects; 232 / 50 / 52 feet). Each model receives its own dedicated Python model module (containing architectural background, input adaptation, selective freeze helpers, mode tripwires, and training plan), its own standalone training script, its own fully parameterized `config.yaml` section (zero hardcoded hyperparameters, dimensions, or paths), pre-flight contract verification tests, and integrated evaluation sections in `src/evaluate.py`.

## User Stories

1. As an ML researcher, I want a hierarchical Swin Transformer (`swin_tiny_patch4_window7_224.ms_in1k`) and a hybrid FastViT (`fastvit_sa12.apple_in1k`) implemented as standalone model modules with documented architectural background and training plans, so that I can rigorously benchmark hierarchical and hybrid transformers against EfficientNet-B0 and ViT-Tiny.
2. As an ML engineer, I want every model-specific input requirement (resize height/width, horizontal/vertical padding, channel replication, normalization flag) and every hyperparameter and output path declared in `config.yaml` under `phase2_swin:` and `phase2_fastvit:`, so that zero values are hardcoded in Python scripts.
3. As an ML researcher, I want Swin-Tiny to receive symmetric window-aligned padded `224×224` inputs (`224×112` + `56 px` left/right zero-padding) and FastViT-SA12 to receive native unpadded `256×128` inputs (exact 2:1 plantar aspect ratio and stride-32 `8×4` Stage 3 attention grid), so that each architecture operates at its optimal geometric alignment without distorting background zeros.
4. As a clinician, I want both models trained on 3-class Severity Grades (`Healthy`, `Low_Severity`, `High_Severity`) using `OrdinalWeightedCELoss` (`under_penalty=2.0`, `over_penalty=1.0`) with balanced train weights, so that under-diagnosis of high-risk plantar thermograms is penalized twice as heavily as over-diagnosis.
5. As an ML engineer, I want a two-stage `AdamW` transfer learning schedule (Stage A: 8 epochs frozen backbone in `eval()`; Stage B: 45 epochs unfreezing the final stage + norm/final_conv + head) guarded by strict per-epoch mode tripwires (including `BatchNorm2d` protection and `drop_last=True` for FastViT), so that pretrained features and BatchNorm statistics remain intact on 232 training feet.
6. As an ML engineer, I want separate training scripts (`src/train_phase2_swin.py`, `src/train_phase2_fastvit.py`) that save the best Stage A checkpoint, best Stage B checkpoint, overall best checkpoint across all stages, and final epoch checkpoint, so that I can compare linear-probe versus fine-tuned versus overall peak performance.
7. As an ML engineer, I want automated pre-flight test suites verifying 1-channel and 3-channel forward shapes, Stage A/B gradient and `train()`/`eval()` mode boundaries, tripwire exceptions, and `<3.5 GB` FP16 peak VRAM on the NVIDIA GTX 1650 before launching 53-epoch training runs.
8. As a project evaluator, I want `src/evaluate.py` extended with `--phase phase2_swin` and `--phase phase2_fastvit` and `--checkpoint {overall,stage_a,stage_b,all}` (default `all`), generating all standard foot-level, contralateral foot pair (subject-level), and anti-mirror safety metrics (without McNemar's test), alongside three confusion matrices: standard single-pass (52 feet), probability-averaged TTA (52 feet), and pooled per-view TTA (`52 × 8 = 416` views), where TTA is strictly confined to the extra confusion matrix plots and never alters scalar metrics.

## Implementation Decisions

### 1. Phase Identity, Config Keys & Directory Segregation
- **Config sections (`config.yaml`):** `phase2_swin` and `phase2_fastvit` (keeps `phase3` reserved for custom Hybrid CNN + ViT).
- **Segregated output roots:** `outputs/phase2_swin/` and `outputs/phase2_fastvit/`, each containing `checkpoints/`, `metrics/`, `metrics/stage_a/`, `metrics/stage_b/`, `plots/`, `plots/stage_a/`, `plots/stage_b/`, and `tensorboard/`.
- **Source & test files:**
  - `src/models/swin_tiny.py` (`SwinTinyThermal`, `build_swin_tiny`, stage helpers, mode tripwires)
  - `src/models/fastvit.py` (`FastViTThermal`, `build_fastvit`, stage helpers, mode tripwires)
  - `src/datasets/thermal_dataset.py` (extended to accept `'2_swin'` and `'2_fastvit'` phase keys mapped to `config['phase2_swin']` and `config['phase2_fastvit']`, reading `resize_h`, `resize_w`, `in_channels`, and augmentation parameters from config)
  - `src/train_phase2_swin.py` and `src/train_phase2_fastvit.py`
  - `src/evaluate.py` (extended with `--phase phase2_swin`, `--phase phase2_fastvit`, and `--checkpoint`)
  - `tests/test_phase2_swin.py` and `tests/test_phase2_fastvit.py`
- **Hardware roadmap note:** Both backbones exceed EfficientNet-B0's 5.3M parameter count (Swin-Tiny: 27.52M; FastViT-SA12: 10.56M) and are explicitly supervisor-approved as Phase 2 sibling benchmarks. Verified GTX 1650 FP16 Stage B peak VRAM at `batch_size=16`: ~0.46 GB (Swin-Tiny) and ~0.13 GB (FastViT-SA12), well below the 3.5 GB VRAM gate.

### 2. Model Architectures & Per-Model Input Adaptation
- **Shared preprocessing invariants (both tracks):**
  - Read locked `128×64` float32 `.npy` plantar thermograms from `outputs/phase0_prep/preprocessing_manifest.csv` (116 train / 25 val / 26 test subjects; Phase 0 files read-only).
  - Hard binary foreground mask derived from original `128×64` array (`arr > 0.0`), NEAREST-resized to `(resize_h, resize_w)`, multiplied with bilinear-resized temperatures so background pixels remain strictly `0.0`.
  - Dynamic 3-class Severity Grade mapping (`Healthy=0`, `Low_Severity=1`, `High_Severity=2`) via `SEVERITY_MAP`.
  - 3-channel replication (`in_channels: 3` in `config.yaml`) in `ThermalDataset`, plus defensive 1-to-3 channel expansion in each model's `forward()` so standalone `[B, 1, H, W]` and `[B, 3, H, W]` inputs both succeed.
  - Locked physical `[0, 1]` scale (`normalize_mean_std: false`) — ImageNet mean/std subtraction is excluded to preserve exact `0.0` masked background.
- **Track A — `phase2_swin` (`swin_tiny_patch4_window7_224.ms_in1k`):**
  - **Backbone:** `timm.create_model(model_name, pretrained=pretrained, num_classes=0)` → 768-dim pooled representation (27.52M params, ImageNet-1k).
  - **Input geometry (`config.yaml`):** `resize_h: 224`, `resize_w: 112`, `pad_left: 56`, `pad_right: 56`, `pad_top: 0`, `pad_bottom: 0`. Internal zero-padding inside `SwinTinyThermal.forward()` expands `[B, 3, 224, 112]` → `[B, 3, 224, 224]`. Because $56 = 14 \times 4 = 2 \times 28$, symmetric padding aligns cleanly to both the 4 px patch stride and Stage 0/1 $7 \times 7$ window boundaries (Swin-Tiny strictly rejects `224×112` inputs).
  - **Classification Head:** `Dropout(p=dropout)` → `Linear(768, num_classes)` (`dropout: 0.3`, `num_classes: 3`).
  - **Selective unfreeze (`unfreeze_stages: 1`):**
    - Stage A: All of `backbone` (`patch_embed`, `layers[0..3]`, `norm`) frozen (`requires_grad=False`) in `eval()`; `head` trainable in `train()`.
    - Stage B: `patch_embed` and `layers[0..2]` remain frozen in `eval()`; `layers[3]` (15.37M params: `PatchMerging` downsample + 2 W-MSA/SW-MSA blocks), `backbone.norm`, and `head` trainable in `train()`.
- **Track B — `phase2_fastvit` (`fastvit_sa12.apple_in1k`):**
  - **Backbone:** `timm.create_model(model_name, pretrained=pretrained, num_classes=0)` → 1024-dim pooled representation (10.56M params, ImageNet-1k). Stages 0–2 use reparameterizable depthwise-conv `RepMixerBlock`; Stage 3 (`stages[3]`) uses `RepConditionalPosEnc` (7×7 depthwise conv CPE) + 2 multi-head self-attention `AttentionBlock`s, followed by `final_conv`.
  - **Input geometry (`config.yaml`):** `resize_h: 256`, `resize_w: 128`, `pad_left: 0`, `pad_right: 0`, `pad_top: 0`, `pad_bottom: 0`. Because FastViT uses convolutional CPE rather than a fixed 2D position table, `256×128` preserves the exact 2:1 anatomical aspect ratio and yields an exact stride-32 `8×4` Stage 3 attention grid with zero wasted padding tokens (optional config-driven padding still supported in `forward()` when non-zero).
  - **Classification Head:** `Dropout(p=dropout)` → `Linear(1024, num_classes)` (`dropout: 0.3`, `num_classes: 3`).
  - **Selective unfreeze (`unfreeze_stages: 1`) & BatchNorm2d safety:**
    - FastViT contains `BatchNorm2d` across `stem`, `stages[0..3]`, and `final_conv`.
    - Stage A: Entire `backbone` frozen (`requires_grad=False`) in `eval()` (freezing all BN running stats); `head` trainable in `train()`.
    - Stage B: `stem` and `stages[0..2]` frozen in `eval()` (true BN freeze); `stages[3]` (6.68M params: `downsample` + `pos_emb` + 2 `AttentionBlock`s), `final_conv` (0.15M), and `head` trainable in `train()`.
    - Training DataLoader sets `drop_last: true` (read from `config.yaml`) to prevent `BatchNorm2d` batch-size-1 crashes.

### 3. Optimization, Loss, Transfer Learning Schedule & Checkpointing
- **Training loop contract (NON-NEGOTIABLE for both scripts):**
  - Never call `model.train()` anywhere in the training loop (recursive `.train()` silently defeats frozen Stage A/B `.eval()` and corrupts FastViT's frozen `BatchNorm2d` running stats).
  - Call `restore_stage_modes(model, stage, unfreeze_stages)` and the tripwire `assert_stage_a_modes(model)` / `assert_stage_b_modes(model, unfreeze_stages)` at the start of every epoch.
- **Schedule:** Stage A = 8 epochs (`lr_stage_a: 1.0e-3`, `weight_decay_stage_a: 1.0e-4`), Stage B = 45 epochs (`lr_stage_b: 1.0e-4`, `weight_decay_stage_b: 1.0e-2`, `max_grad_norm: 1.0`).
- **Optimizer:** `AdamW` (`optimizer: "adamw"` read from `config.yaml`; helper dispatches `"adamw"` / `"adam"` without hardcoding).
- **Scheduler:** `CosineAnnealingLR` per stage (`scheduler: "cosine"`, `eta_min: 1.0e-6`).
- **Loss:** `OrdinalWeightedCELoss(class_weights, under_penalty=2.0, over_penalty=1.0)` on train with dynamically computed sklearn balanced 3-class weights from train split counts (`Healthy: 62`, `Low_Severity: 60`, `High_Severity: 110`); plain `CrossEntropyLoss()` on val (plus `train_loss_unweighted` logged every epoch). Guard `assert torch.isfinite(loss)` before backward.
- **Augmentation (train split only):** Identical anatomical-safe transforms to Phase 1.1/1.2/2 (`±10°` rotation NEAREST, `±5%` translation, `0.95–1.05` scale, random erasing `p=0.1` scale `0.02–0.05` ratio `0.3–3.3` value `0`, Gaussian noise `σ=0.01`). Horizontal and vertical flips permanently disabled (no config keys). Val/test splits: zero augmentation.
- **DataLoader & Precision:** GTX 1650 defaults (`batch_size: 16`, `num_workers: 2`, `pin_memory: true`, FP16 AMP via `torch.amp.autocast('cuda')` / `GradScaler`, `_worker_init_fn` for worker RNG diversity; `drop_last: false` for Swin, `drop_last: true` for FastViT, read from `config.yaml`).
- **Checkpoints saved per model (4 files, all paths in `config.yaml`):**
  1. `out_checkpoint_best_stage_a`: Best `val_weighted_f1` during Stage A (epochs 1–8).
  2. `out_checkpoint_best_stage_b`: Best `val_weighted_f1` during Stage B (epochs 9–53).
  3. `out_checkpoint_best`: Best `val_weighted_f1` overall across all 53 epochs (Stage A + Stage B combined), storing `stage`, `epoch`, `model_state_dict`, `optimizer_state_dict`, and `val_weighted_f1`.
  4. `out_checkpoint_last`: Final epoch checkpoint.
- **Observability:** TensorBoard scalar logs (`loss/*`, `metrics/*`, `lr/*`), CSV training log (including `low_severity_recall_pct` and `high_severity_recall_pct`), and dual-panel training curves PNG.

### 4. Evaluation Pipeline (`src/evaluate.py`)
- **CLI interface:**
  - `--phase phase2_swin` and `--phase phase2_fastvit` added alongside existing phases (`phase1_0`, `phase1_1`, `phase1_2`, `phase2`) without breaking backwards compatibility.
  - `--checkpoint {overall,stage_a,stage_b,all}` (default: `all` for `phase2_swin` and `phase2_fastvit`).
  - `overall` writes to primary `metrics/` and `plots/` paths; `stage_a` and `stage_b` write to segregated `metrics/stage_a/`, `plots/stage_a/` and `metrics/stage_b/`, `plots/stage_b/` paths (all paths read from `config.yaml`).
- **Standard Metrics (computed strictly from un-augmented single-pass test evaluation on 52 feet):**
  - Foot-level accuracy, weighted F1, macro F1, per-class precision/recall/F1 CSV (`out_test_report*`), foot-level predictions CSV (`out_test_preds*` with `true_6class`, `true_3class`, `predicted_3class`).
  - Contralateral foot pair (subject-level) agreement CSV (`out_subject_report*`, 26 subjects: both correct, both wrong, split discordant).
  - Anti-mirror clinical safety JSON (`out_anti_mirror_json*`: `anti_mirror_balanced_gate <= 50.0%`, `beats_phase1_1_baseline_gate < 87.5%`, checkpoint provenance).
  - **McNemar's test is excluded** (not computed or written for `phase2_swin` or `phase2_fastvit`).
- **Three Confusion Matrix PNGs per evaluated checkpoint (all paths in `config.yaml`):**
  1. **Standard CM (`out_cm_plot*`):** Row-normalized confusion matrix from single-pass un-augmented predictions (52 test feet).
  2. **Probability-Averaged TTA CM (`out_cm_tta_avg_plot*`):** Softmax probabilities averaged across `tta_n_augments: 8` views per foot (1 original + 7 conservative transforms: `tta_rotation_deg: 5`, `tta_translate: 0.03`, `tta_scale_min: 0.97`, `tta_scale_max: 1.03`) → 52 predictions → row-normalized CM PNG.
  3. **Pooled Per-View TTA CM (`out_cm_tta_per_view_plot*`):** Every individual augmented view scored independently (`52 × 8 = 416` `(true_label, pred_label)` pairs) using the exact same seeded 8 views generated for CM #2 → row-normalized CM PNG measuring per-augmentation stability.
- **Strict TTA Isolation Invariant:** TTA is used **only** to render the two extra confusion matrix PNGs (#2 and #3). None of the scalar scores (accuracy, weighted F1, macro F1, classification report CSV, predictions CSV, subject-level CSV, anti-mirror JSON) may incorporate TTA predictions. A deterministic seed from `config.yaml['seed']` must be set before TTA generation so both TTA confusion matrices are reproducible and share identical augmented views.

## Testing Decisions

- Tests assert external module contracts rather than internal variable names.
- **Pre-flight contract suites (`tests/test_phase2_swin.py` and `tests/test_phase2_fastvit.py`):**
  1. **Config & Dataset contract:** Verify `config.yaml` contains all required keys under `phase2_swin` / `phase2_fastvit`, and `ThermalDataset(..., phase='2_swin')` / `phase='2_fastvit'` yields exact `[3, 224, 112]` / `[3, 256, 128]` float32 tensors in `[0, 1]` with background pinned to `0.0` and valid 3-class labels.
  2. **Forward pass shape contract:** Both 1-channel (`[B, 1, H, W]`) and 3-channel (`[B, 3, H, W]`) inputs produce `[B, 3]` logits with zero NaNs/Infs.
  3. **Stage A gradient & mode boundary:** Only `head` parameters receive non-zero gradients; all backbone parameters have `requires_grad=False`, `grad is None`, and `.training is False` (including FastViT's `BatchNorm2d` buffers unchanged across forward passes).
  4. **Stage B gradient & mode boundary:** Unfrozen final stage (`layers[3]` + `norm` for Swin; `stages[3]` + `final_conv` for FastViT) + `head` receive non-zero gradients in `.train()` mode; earlier stages (`patch_embed` + `layers[0..2]` for Swin; `stem` + `stages[0..2]` for FastViT) have `grad is None` and `.training is False` (and FastViT's frozen `BatchNorm2d` running means/vars remain bit-exact unchanged).
  5. **Tripwire footgun tests:** Calling `model.train()` after `freeze_backbone()` or `unfreeze_stage_b()` must cause `assert_stage_a_modes()` / `assert_stage_b_modes()` to raise `RuntimeError`.
  6. **Peak VRAM gate:** Stage B forward + backward + `AdamW` step at `batch_size=16` under FP16 AMP uses `<3.5 GB` VRAM on CUDA (with clean CPU fallback if CUDA unavailable).
- **Evaluation integrity checks:** Assert `len(all_preds) == len(test_ds.df) == 52`, label sequence alignment with `test_ds.df`, exact `52` predictions for prob-averaged TTA CM, exact `416` (`52 × tta_n_augments`) predictions for pooled per-view TTA CM, and that all 3 checkpoint evaluation folders (`overall`, `stage_a`, `stage_b`) exist after running `--checkpoint all`.

## Out of Scope

- **5-fold cross-validation system:** Deferred to a separate future project-wide spec covering all Phase 1 and Phase 2 architectures together.
- **McNemar's paired significance test:** Explicitly excluded from `phase2_swin` and `phase2_fastvit` evaluation.
- **Modifying Phase 0 files:** All preprocessed `.npy` arrays and manifests under `data/` and `outputs/phase0_prep/` remain strictly read-only.
- **Phase 3 custom Hybrid CNN + ViT (`src/models/hybrid_cnn_vit.py`):** Remains reserved for Phase 3.
- **Epoch-plateau checkpoint ensembles / weight averaging:** Out of scope for these baseline tracks.
- **TTA-modified scalar metrics:** TTA outputs are restricted strictly to the two extra confusion matrix PNGs.

## Further Notes

- Training scripts should isolate dataset/DataLoader construction cleanly so a future project-wide 5-fold CV spec can wrap or parameterize split selection without rewriting model architectures or training loops.
- After Ticket 08 completes, propose an update to `.agents/AGENTS.md` (Phase Workflow table, folder structure, and roadmap approval note for Swin-Tiny / FastViT-SA12) for supervisor sign-off.
