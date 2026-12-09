# 10: Swin 2.1 Config, Differential-LR Training & Evaluation Pipeline Wiring

**What to build:** Wire the `phase2_1_swin` track end-to-end across `config.yaml`, `src/datasets/thermal_dataset.py`, `src/train_phase2_swin.py`, `src/evaluate.py`, and pre-flight verification tests — using segregated `outputs/phase2_1_swin/` output directories, `--phase` CLI selection (avoiding script duplication while keeping `phase2_swin` Run 0 untouched), and Stage B **differential learning rates** (`lr_stage_b_backbone: 2.0e-5`, `lr_stage_b_head: 1.0e-4`).

**Blocked by:** 09: Swin 2.1 Model Optimization — Foreground-Masked ConcatPool, Bottleneck Head & Top-Block Unfreeze

**Type:** task

**Status:** done

**Design contract:**
- **`config.yaml` — new `phase2_1_swin:` block (placed immediately after `phase2_swin:`, leaving `phase2_swin:` untouched):**
  - Architecture & Head:
    - `model: "swin_tiny_patch4_window7_224.ms_in1k"`, `pretrained: true`, `num_classes: 3`
    - `drop_path_rate: 0.2`
    - `pool_type: "masked_concat"`
    - `head_type: "bottleneck"`, `head_bottleneck_dim: 256`, `head_dropout_1: 0.4`, `head_dropout_2: 0.3`, `dropout: 0.3`
    - `unfreeze_stages: 1`, `unfreeze_top_blocks: 1`
  - Input contract (identical centered window-aligned geometry):
    - `in_channels: 3`, `resize_h: 224`, `resize_w: 112`, `pad_left: 56`, `pad_right: 56`, `pad_top: 0`, `pad_bottom: 0`, `normalize_mean_std: false`
  - Two-stage schedule & Differential-LR `AdamW`:
    - `stage_a_epochs: 8`, `stage_b_epochs: 45`, `optimizer: "adamw"`
    - `lr_stage_a: 1.0e-3`, `lr_stage_b: 1.0e-4`, `lr_stage_b_backbone: 2.0e-5`, `lr_stage_b_head: 1.0e-4`
    - `weight_decay_stage_a: 1.0e-4`, `weight_decay_stage_b: 1.0e-2`, `max_grad_norm: 1.0`
    - `scheduler: "cosine"`, `eta_min: 1.0e-6`
  - DataLoader, Precision, Augmentation, Loss & TTA:
    - `batch_size: 16`, `num_workers: 2`, `pin_memory: true`, `drop_last: false`, `use_amp: true`
    - Identical train augmentation keys (`±10°` rot, `±5%` shift, `0.95–1.05` scale, erasing `p=0.1`, noise `0.01`, no flips)
    - `ordinal_under_penalty: 2.0`, `ordinal_over_penalty: 1.0`
    - `tta_n_augments: 8`, `tta_rotation_deg: 5`, `tta_translate: 0.03`, `tta_scale_min: 0.97`, `tta_scale_max: 1.03`
  - Segregated outputs (all project-relative under `outputs/phase2_1_swin/`, zero overlap with `outputs/phase2_swin/`):
    - `out_checkpoint_best`, `out_checkpoint_best_stage_a`, `out_checkpoint_best_stage_b`, `out_checkpoint_last`, `out_metrics_log`, `out_curves_plot`, `out_tensorboard_dir`
    - `eval_outputs` for `overall`, `stage_a`, and `stage_b` (`test_report`, `test_preds`, `subject_report`, `anti_mirror_json`, `cm_plot`, `cm_tta_avg_plot`, `cm_tta_per_view_plot`; no McNemar key)
- **`src/datasets/thermal_dataset.py`:**
  - Add `'2_1_swin': 'phase2_1_swin'` to `PHASE_CONFIG_MAP` (using the same bilinear + NEAREST original-array binary mask + 3-class `SEVERITY_MAP` pipeline).
- **`src/train_phase2_swin.py`:**
  - Add `--phase` CLI flag (`choices=('phase2_swin', 'phase2_1_swin')`, default `'phase2_swin'`) mapped cleanly to dataset phase (`'2_swin'` vs `'2_1_swin'`) and `cfg_all[phase_key]`.
  - Pass optional Swin `2.1` architecture config keys (`pool_type`, `head_type`, `head_bottleneck_dim`, `head_dropout_1`, `head_dropout_2`, `drop_path_rate`) into `build_swin_tiny(...)` and `unfreeze_top_blocks` (`cfg.get('unfreeze_top_blocks')`) into `restore_stage_modes` / `assert_stage_b_modes`.
  - **Differential LR optimizer groups in Stage B:** When `lr_stage_b_backbone` and `lr_stage_b_head` are defined in `cfg`, construct 2 parameter groups in `build_optimizer` (group 0: trainable `model.backbone` params at `lr=lr_stage_b_backbone`; group 1: trainable `model.head` params at `lr=lr_stage_b_head`, both using `weight_decay=weight_decay_stage_b` and decaying smoothly to `eta_min` under `CosineAnnealingLR`). Log actual `lr_backbone` and `lr_head` from their respective param groups to CSV and TensorBoard every epoch. Fall back cleanly to single-group `lr_stage_b` when differential keys are absent (`phase2_swin`).
  - Maintain the non-negotiable mode contract: **never call `model.train()`**.
- **`src/evaluate.py`:**
  - Register `'phase2_1_swin'` in `PHASE2_BENCHMARK_SPECS` (mapping to dataset phase `'2_1_swin'` and forwarding Swin's optional `pool_type`, `head_type`, `head_bottleneck_dim`, `head_dropout_1`, `head_dropout_2`, `drop_path_rate` config keys when building Swin models in `build_phase2_benchmark_model` without altering `build_fastvit` calls).
- **Pre-flight & unit verification:**
  - Extend `tests/test_phase2_swin.py`, `tests/test_train_phase2_swin.py`, `tests/test_thermal_dataset.py`, and `tests/test_evaluate_swin_fastvit.py` to test `phase2_1_swin` config loading, `'2_1_swin'` dataset shapes, Stage B differential LR (`2e-5` vs `1e-4`) param groups, `unfreeze_top_blocks=1` gradient/mode boundaries, `evaluate.py --phase phase2_1_swin` checkpoint loading & 3-CM output generation, and `<3.5 GB` FP16 CUDA VRAM check on GTX 1650.

- [x] `phase2_1_swin:` block added to `config.yaml` with full segregated `outputs/phase2_1_swin/` paths (`phase2_swin:` left completely unchanged)
- [x] `'2_1_swin'` added to `PHASE_CONFIG_MAP` in `src/datasets/thermal_dataset.py`
- [x] `src/train_phase2_swin.py` updated with `--phase {phase2_swin,phase2_1_swin}` CLI support, `unfreeze_top_blocks` propagation, and Stage B 2-group differential LR (`lr_stage_b_backbone=2e-5`, `lr_stage_b_head=1e-4`) without calling `model.train()`
- [x] `src/evaluate.py` updated to support `--phase phase2_1_swin --checkpoint {overall,stage_a,stage_b,all}` with config-driven Swin `2.1` pooling/head construction
- [x] All unit and pre-flight verification suites (`test_thermal_dataset.py`, `test_phase2_swin.py`, `test_train_phase2_swin.py`, `test_evaluate_swin_fastvit.py`) pass with exit code 0 and `<3.5 GB` peak FP16 VRAM
