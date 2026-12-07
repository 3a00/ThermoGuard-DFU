# 06: Phase 2 FastViT-SA12 Training Script

**What to build:** Standalone training pipeline `src/train_phase2_fastvit.py` reading all hyperparameters, input settings, and output paths exclusively from `config.yaml['phase2_fastvit']`. Trains `FastViTThermal` (`fastvit_sa12.apple_in1k`) on the locked 1-fold split (`train=232, val=50, test=52`) at native `256×128` resolution using `OrdinalWeightedCELoss`, two-stage `AdamW` + `CosineAnnealingLR`, FP16 AMP, `BatchNorm2d`-safe `drop_last=True` DataLoader, TensorBoard logging, CSV metrics logging, training curves plot, and 4 checkpoints (`best_stage_a`, `best_stage_b`, `best_overall`, `last_epoch`).

**Blocked by:** 04: Pre-flight Verification Test Suites (Swin-Tiny & FastViT-SA12)

**Type:** task

**Status:** ready-for-agent

**Training loop contract (NON-NEGOTIABLE):**
- Do NOT call `model.train()` anywhere in `src/train_phase2_fastvit.py`. Because FastViT uses `BatchNorm2d` inside `stem` and `stages[0..2]`, an accidental `model.train()` immediately corrupts frozen early-stage running statistics.
- Call `restore_stage_modes(model, stage, unfreeze_stages=CFG['unfreeze_stages'])` and `assert_stage_a_modes(model)` / `assert_stage_b_modes(model, unfreeze_stages=CFG['unfreeze_stages'])` at the top of every epoch.
- Zero hardcoded hyperparameters, dimensions, or file paths — read `model`, `pretrained`, `num_classes`, `dropout`, `unfreeze_stages`, `pad_left`, `pad_right`, `pad_top`, `pad_bottom`, `optimizer`, `lr_stage_*`, `weight_decay_stage_*`, `stage_*_epochs`, `eta_min`, `max_grad_norm`, `batch_size`, `num_workers`, `pin_memory`, `drop_last` (`true` in config for BN safety), `ordinal_*_penalty`, and all `out_*` paths from `config.yaml['phase2_fastvit']`.
- Optimizer builder dispatches from `CFG['optimizer']` (`adamw` default with `wd_a=1e-4`, `wd_b=1e-2`, also supporting `adam`).
- Compute 3-class balanced weights dynamically from train split sample counts (`Healthy=62, Low_Severity=60, High_Severity=110`) via sklearn balanced formula.
- Assert `torch.isfinite(loss)` before backpropagation every batch.
- Supply `_worker_init_fn` to training `DataLoader` for augmentation RNG diversity.
- Isolate dataset/DataLoader construction into a clean helper function so a future 5-fold CV spec can reuse or wrap the pipeline cleanly.

**Checkpoint saving contract (4 checkpoints):**
- Track `best_val_wf1_stage_a`, `best_val_wf1_stage_b`, and `best_val_wf1_overall` independently.
- Save `out_checkpoint_best_stage_a` whenever Stage A `val_wf1` improves.
- Save `out_checkpoint_best_stage_b` whenever Stage B `val_wf1` improves.
- Save `out_checkpoint_best` whenever `val_wf1` improves across ANY stage (recording `'stage'` and `'epoch'` inside checkpoint metadata).
- Save `out_checkpoint_last` every epoch.

- [ ] `src/train_phase2_fastvit.py` implemented with `if __name__ == "__main__"` entrypoint, module docstring, and `logging` output (no `print()`, no emojis)
- [ ] All model, input, optimizer, loss, DataLoader (`drop_last` from config), and output settings loaded from `config.yaml['phase2_fastvit']` (zero hardcoding)
- [ ] Pre-flight split count assertion verified (`train=232, val=50, test=52`)
- [ ] Two-stage `AdamW` + `CosineAnnealingLR` + `OrdinalWeightedCELoss` + FP16 AMP + Stage B gradient clipping implemented WITHOUT calling `model.train()`
- [ ] `restore_stage_modes` and `assert_stage_*_modes` tripwires enforced at the start of every epoch (protecting frozen `BatchNorm2d` layers)
- [ ] All 4 checkpoints saved (`out_checkpoint_best_stage_a`, `out_checkpoint_best_stage_b`, `out_checkpoint_best`, `out_checkpoint_last`) with `epoch`, `stage`, `val_weighted_f1`, `model_state_dict`, `optimizer_state_dict`
- [ ] TensorBoard `SummaryWriter` (`outputs/phase2_fastvit/tensorboard/`), CSV metrics log (with `low_severity_recall_pct` & `high_severity_recall_pct`), and dual-panel training curves PNG implemented
- [ ] Smoke check (1-epoch dry run or syntax/import check) passes cleanly without errors
