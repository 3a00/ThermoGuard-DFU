# 03: Config Schema & Dataset Input Support for Swin and FastViT

**What to build:** Complete, non-hardcoded configuration sections `phase2_swin:` and `phase2_fastvit:` in `config.yaml`, plus config-driven phase support in `src/datasets/thermal_dataset.py` so `ThermalDataset` serves each model's exact declared spatial dimensions, channel replication count, normalization mode, and augmentation parameters without modifying any Phase 0 files or breaking Phase 1.0–2 backwards compatibility.

**Blocked by:** None (can start immediately)

**Type:** task

**Status:** ready-for-agent

**Design contract:**
- **`config.yaml` — `phase2_swin:` block:**
  - Architecture: `model: "swin_tiny_patch4_window7_224.ms_in1k"`, `pretrained: true`, `num_classes: 3`, `dropout: 0.3`, `unfreeze_stages: 1`
  - Input contract: `in_channels: 3`, `resize_h: 224`, `resize_w: 112`, `pad_left: 56`, `pad_right: 56`, `pad_top: 0`, `pad_bottom: 0`, `normalize_mean_std: false`
  - Schedule & Optimizer: `stage_a_epochs: 8`, `stage_b_epochs: 45`, `optimizer: "adamw"`, `lr_stage_a: 1.0e-3`, `lr_stage_b: 1.0e-4`, `weight_decay_stage_a: 1.0e-4`, `weight_decay_stage_b: 1.0e-2`, `max_grad_norm: 1.0`, `scheduler: "cosine"`, `eta_min: 1.0e-6`
  - DataLoader: `batch_size: 16`, `num_workers: 2`, `pin_memory: true`, `drop_last: false`
  - Augmentation (train split only; identical to Phase 1.1/1.2/2; NO flip keys): `augment_rotation_deg: 10`, `augment_translate: 0.05`, `augment_scale_min: 0.95`, `augment_scale_max: 1.05`, `augment_erasing_p: 0.1`, `augment_erasing_scale_min: 0.02`, `augment_erasing_scale_max: 0.05`, `augment_erasing_ratio_min: 0.3`, `augment_erasing_ratio_max: 3.3`, `augment_erasing_value: 0`, `augment_noise_std: 0.01`
  - Loss: `ordinal_under_penalty: 2.0`, `ordinal_over_penalty: 1.0`
  - TTA (for visual confusion matrices ONLY): `tta_n_augments: 8`, `tta_rotation_deg: 5`, `tta_translate: 0.03`, `tta_scale_min: 0.97`, `tta_scale_max: 1.03`
  - Outputs (all project-relative under `outputs/phase2_swin/`):
    - Checkpoints: `out_checkpoint_best`, `out_checkpoint_best_stage_a`, `out_checkpoint_best_stage_b`, `out_checkpoint_last`
    - Training logs & plots: `out_metrics_log`, `out_curves_plot`, `out_tensorboard_dir`
    - Evaluation outputs (overall primary + segregated `stage_a` and `stage_b` paths or structured `eval_outputs` dict per checkpoint key `overall`/`stage_a`/`stage_b`): `test_report`, `test_preds`, `subject_report`, `anti_mirror_json`, `cm_plot`, `cm_tta_avg_plot`, `cm_tta_per_view_plot` (NO McNemar key)
- **`config.yaml` — `phase2_fastvit:` block:**
  - Same schema as `phase2_swin:` with model-specific values: `model: "fastvit_sa12.apple_in1k"`, `in_channels: 3`, `resize_h: 256`, `resize_w: 128`, `pad_left: 0`, `pad_right: 0`, `pad_top: 0`, `pad_bottom: 0`, `drop_last: true` (BN safety), and all output paths segregated under `outputs/phase2_fastvit/`.
- **`src/datasets/thermal_dataset.py` updates:**
  - Extend accepted `phase` values to include `'2_swin'` → `'phase2_swin'` and `'2_fastvit'` → `'phase2_fastvit'` (preserving `'1_0'`, `'1_1'`, `'1_2'`, `'2'` identically).
  - Read `in_channels = cfg.get('in_channels', 3)` so channel replication (`tensor.repeat(self.in_channels, 1, 1)` when `> 1`) is config-driven rather than hardcoded to `3`.
  - Reuse the locked bilinear resize + hard NEAREST original-array binary mask + dynamic 3-class `SEVERITY_MAP` pipeline for `'2_swin'` and `'2_fastvit'`.

- [ ] `config.yaml` updated with complete `phase2_swin:` block (zero hardcoded training/input/eval/output paths left to scripts)
- [ ] `config.yaml` updated with complete `phase2_fastvit:` block (`resize_h: 256`, `resize_w: 128`, zero padding, `drop_last: true`, segregated `outputs/phase2_fastvit/` paths)
- [ ] Existing `config.yaml` blocks (`data`, `tci`, `preprocessing`, `training`, `phase0_outputs`, `phase1_0`, `phase1_1`, `phase1_2`, `phase2`, `phase3`) left completely intact
- [ ] `src/datasets/thermal_dataset.py` extended to support `phase='2_swin'` and `phase='2_fastvit'` and config-driven `in_channels`
- [ ] `python src/datasets/thermal_dataset.py` runs cleanly and logs verified shapes for `'1_0'`, `'1_1'`, `'1_2'`, `'2'`, `'2_swin'` (`[3, 224, 112]`), and `'2_fastvit'` (`[3, 256, 128]`)
