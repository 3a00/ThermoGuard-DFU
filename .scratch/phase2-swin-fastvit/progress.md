# Phase 2 — Swin-Tiny & FastViT-SA12 Progress & Optimization Log

**Tracks:** `phase2_swin` (`swin_tiny_patch4_window7_224.ms_in1k`) & `phase2_fastvit` (`fastvit_sa12.apple_in1k`)  
**Spec:** [spec.md](./spec.md) | **Config:** [config.yaml](../../config.yaml)  
**Locked 1-Fold Dataset:** `116` train / `25` val / `26` test subjects (`232` / `50` / `52` plantar thermograms) via `outputs/phase0_prep/preprocessing_manifest.csv`  
**Hardware:** NVIDIA GeForce GTX 1650 (4 GB VRAM)  
**Baseline Status:** **Run 0 (Tickets 01–08, `a2d8665` → `a22c158`, 2026-12-07) & Swin 2.1 Run 1 (Tickets 09–11, 2026-12-09) Complete**

---

## 1. Purpose of This Log

This file is the single reference log for tracking how `phase2_swin` and `phase2_fastvit` evolve across optimization iterations (head design, backbone unfreeze depth, loss weighting, optimizer/learning-rate schedules, and regularization) against the Phase 1 and Phase 2 ViT-Tiny benchmarks.

---

## 2. What Has Been Built (Baseline Infrastructure)

All 8 implementation tickets (`01`–`08`) under `.scratch/phase2-swin-fastvit/issues/` are marked **done** and committed on `main`:

| Component | Path | Purpose & Key Design |
|---|---|---|
| Swin-Tiny Model | `src/models/swin_tiny.py` | `SwinTinyThermal` wrapping `swin_tiny_patch4_window7_224.ms_in1k` (`27.52M` params, `768`-dim pooled output). Symmetric `(56, 56)` horizontal zero-padding (`224×112` → `224×224`) aligned to `patch=4` and `7×7` windows; 1→3 ch broadcast; `Dropout(0.3) -> Linear(768, 3)`; `freeze_backbone()`, `unfreeze_stage_b()`, `assert_stage_*_modes()`. |
| FastViT-SA12 Model | `src/models/fastvit.py` | `FastViTThermal` wrapping `fastvit_sa12.apple_in1k` (`10.56M` params, `1024`-dim pooled output). Native unpadded `256×128` input via convolutional `RepConditionalPosEnc` (`8×4` Stage 3 attention grid); 1→3 ch broadcast; `Dropout(0.3) -> Linear(1024, 3)`; `BatchNorm2d`-safe freeze helpers (`74` BN layers total, `64` kept in `.eval()` during Stage B) + mode tripwires. |
| Config & Dataset | `config.yaml`, `src/datasets/thermal_dataset.py` | Config sections `phase2_swin` and `phase2_fastvit` (zero hardcoded parameters/paths). `ThermalDataset` extended with `'2_swin'` (`[3, 224, 112]`) and `'2_fastvit'` (`[3, 256, 128]`), bilinear resize + hard NEAREST original-array foreground mask (`0.0` background), config-driven `in_channels`. |
| Pre-flight & Unit Tests | `tests/test_phase2_swin.py`, `tests/test_phase2_fastvit.py` (+ module/script unit suites) | Verifies forward shapes, NaN/Inf absence, Stage A/B gradient & `.eval()`/`.train()` boundaries, frozen `BatchNorm2d` running-stat immutability, tripwire `RuntimeError`s, and `<3.5 GB` GTX 1650 VRAM headroom. |
| Training Scripts | `src/train_phase2_swin.py`, `src/train_phase2_fastvit.py` | Two-stage training (8 Stage A + 45 Stage B = 53 epochs), `OrdinalWeightedCELoss(2.0, 1.0)`, `AdamW`, `CosineAnnealingLR`, TensorBoard scalars, CSV logs, curve plots, and 4 checkpoints per model (`best_stage_a`, `best_stage_b`, `best_overall`, `last_epoch`) without calling `model.train()`. |
| Evaluation Pipeline | `src/evaluate.py` | Extended with `--phase phase2_swin | phase2_fastvit` and `--checkpoint overall | stage_a | stage_b | all` (default `all`). Saves classification report CSV, foot-level predictions CSV, contralateral foot pair subject-level CSV, anti-mirror JSON (no McNemar), and 3 CM PNGs (standard `[52]`, prob-avg TTA `[52]`, pooled per-view TTA `[416]`) with TTA isolated from scalar scores. |

### Hardware & Precision Notes Discovered During Implementation
- **Swin-Tiny (`phase2_swin`):** Runs cleanly in FP16 AMP (`use_amp: true`, `batch_size=16`, `drop_last=false`), peaking around `~0.36 GB` VRAM on GTX 1650.
- **FastViT-SA12 (`phase2_fastvit`):** Config sets `use_amp: false` (FP32, `~0.18 GB` peak VRAM) to avoid a GTX 1650 TU117 cuDNN 9.1.0 FP16 NaN in `Conv2d(512, 128, 1x1)`, and `drop_last: true` to prevent `BatchNorm2d` batch-size-1 crashes in active Stage 3 / `final_conv`.

---

## 3. Cross-Architecture Benchmark Snapshot (52 Test Feet / 26 Subjects)

| Model | Phase / Track | Checkpoint / Mode | Foot Acc | Weighted F1 | Macro F1 | High-Sev Recall | Low-Sev Recall | Healthy Recall | Under-Est Rate | Subject Acc |
|---|---|---|---|---|---|---|---|---|---|---|
| EfficientNet-B0 v2 | `phase1_1` | Single Best (`ep10`) | 69.23% (36/52) | 0.7024 | 0.6791 | 66.67% | — | — | 87.50% (14/16) | 61.54% (16/26) |
| EfficientNet-B0 v3 | `phase1_2` | Single Best | 73.08% (38/52) | 0.7329 | 0.7288 | 62.50% | — | — | 92.86% (13/14) | 61.54% (16/26) |
| EfficientNet-B0 v3 | `phase1_2` | TTA + Ensemble | 80.77% (42/52) | 0.8104 | 0.7993 | 75.00% | — | — | 100.00% (10/10) | 73.08% (19/26) |
| ViT-Tiny (`vit_tiny_patch16_224`) | `phase2` | Single Best (`ep35`, Stage B) | **88.46% (46/52)** | **0.8842** | **0.8774** | 87.50% (21/24) | 78.57% (11/14) | 100.00% (14/14) | 83.33% (5/6) | **76.92% (20/26)** |
| **Swin-Tiny (`swin_tiny_patch4_window7_224.ms_in1k`)** | **`phase2_swin`** | **Run 0 Overall/Stage B (`ep18`)** | **71.15% (37/52)** | **0.7071** | **0.7258** | **45.83% (11/24)** | **85.71% (12/14)** | **100.00% (14/14)** | **100.00% (15/15)** | **61.54% (16/26)** |
| **FastViT-SA12 (`fastvit_sa12.apple_in1k`)** | **`phase2_fastvit`** | **Run 0 Overall/Stage B (`ep9`)** | **57.69% (30/52)** | **0.4749** | **0.4224** | **100.00% (24/24)** | **0.00% (0/14)** | **42.86% (6/14)** | **4.55% (1/22)** | **57.69% (15/26)** |
| **Swin-Tiny (`swin_tiny_patch4_window7_224.ms_in1k`)** | **`phase2_1_swin`** | **Run 1 Overall/Stage B (`ep39`)** | **55.77% (29/52)** | **0.5466** | **0.5180** | **50.00% (12/24)** | **21.43% (3/14)** | **100.00% (14/14)** | **100.00% (23/23)** | **42.31% (11/26)** |

---

## 4. Swin-Tiny (`phase2_swin`) — Detailed Run History & Diagnostics

### Run 0 — Baseline (Executed 2026-12-07)

**Configuration Snapshot:**
- **Backbone:** `swin_tiny_patch4_window7_224.ms_in1k` (`pretrained=true`, `unfreeze_stages=1` → `layers[3]` + `norm`, `15.37M` Stage B trainable params)
- **Input:** `224×112` bilinear+mask → padded `(56, 56)` to `224×224`, `3` channels, `[0, 1]` scale
- **Head:** `Dropout(0.3) -> Linear(768, 3)`
- **Training:** Stage A `8` ep (`AdamW`, `lr=1e-3`, `wd=1e-4`), Stage B `45` ep (`AdamW`, `lr=1e-4`, `wd=1e-2`, `CosineAnnealingLR`, `eta_min=1e-6`, `max_grad_norm=1.0`, `use_amp=true`)
- **Loss:** `OrdinalWeightedCELoss(under_penalty=2.0, over_penalty=1.0)` + sklearn balanced train class weights

**Training Dynamics (`outputs/phase2_swin/metrics/phase2_swin_training_log.csv`):**
- **Stage A peak (Epoch 3):** `train_acc=0.6207`, `val_acc=0.6400`, `val_wF1=0.5467`, `val_mF1=0.4949` (`low_rec=0.0%`, `high_rec=81.8%`).
- **Stage A end (Epoch 8):** `train_acc=0.7069`, `val_acc=0.5400`, `val_wF1=0.4692`, `val_loss=0.9976`.
- **Stage B / Overall peak (Epoch 18, Stage B 10/45):** `train_acc=0.8319`, `val_acc=0.7000`, `val_wF1=0.7050`, `val_mF1=0.6964` (`low_rec=64.3%`, `high_rec=68.2%`).
- **Stage B end (Epoch 53):** `train_acc=0.9569` vs `val_acc=0.6400`, `val_wF1=0.6372`, `train_loss=0.2136` (`raw=0.1078`) vs `val_loss=0.9626` → clear overfitting past Epoch 18.

**Test-Set Results (52 Feet / 26 Subjects):**

| Checkpoint | Epoch / Stage | Foot Acc | Weighted F1 | Macro F1 | Healthy P / R / F1 | Low_Sev P / R / F1 | High_Sev P / R / F1 | Errors (Under / Over) | Subject Acc |
|---|---|---|---|---|---|---|---|---|---|
| `stage_a` | Ep 3 (Stage A 3/8) | 53.85% (28/52) | 0.4690 | 0.4181 | 0.400 / 100.0% / 0.571 | 0.000 / 0.0% / 0.000 | 0.824 / 58.3% / 0.683 | 24 (21 / 3, 87.5%) | 50.00% (13/26, 11 wrong, 2 split) |
| `stage_b` / `overall` | Ep 18 (Stage B 10/45) | **71.15% (37/52)** | **0.7071** | **0.7258** | 0.875 / 100.0% / 0.933 | 0.480 / 85.7% / 0.615 | 1.000 / 45.8% / 0.629 | 15 (15 / 0, 100.0%) | 61.54% (16/26, 5 wrong, 5 split) |

**Test Confusion Matrix — `overall` / `stage_b` (Ep 18):**

| True \ Pred | Healthy | Low_Severity | High_Severity | Support |
|---|---|---|---|---|
| **Healthy** | 14 | 0 | 0 | 14 |
| **Low_Severity** | 2 | 12 | 0 | 14 |
| **High_Severity** | 0 | **13** | 11 | 24 |

**Run 0 Diagnosis (What to Optimize):**
1. **Severe High→Low under-diagnosis:** `13/24` (`54.2%`) of `High_Severity` feet were misclassified as `Low_Severity`, causing `100%` under-estimation rate (`15/15` errors) and failing both anti-mirror gates (`balanced_gate=false`, `beats_phase1_1_gate=false`).
2. **Stage B capacity vs. dataset size:** `layers[3]` has `15.37M` parameters (more than half the entire Swin-Tiny network) being fine-tuned on `232` feet, driving `train_acc` to `95.7%` while `val_wF1` stalls after Epoch 18 (`0.7050` → `0.6372`).
3. **Single-head bottleneck / representation:** A bare `Dropout(0.3) -> Linear(768, 3)` head struggles in Stage A (`0.0%` `Low_Severity` recall at Ep 3) before Stage B adapts `layers[3]`.

### Run 1 — Swin 2.1 (Executed 2026-12-09)

**Configuration Changes vs Run 0 (`config.yaml['phase2_1_swin']`):**
- **Pooling & Head:** `pool_type="masked_concat"` (foreground-masked GAP + GMP over `7×7` Stage 3 tokens → `1536`-dim, eliminating `(56, 56)` padding/background dilution) + `head_type="bottleneck"` (`Dropout(0.4) -> Linear(1536, 256) -> LayerNorm(256) -> GELU -> Dropout(0.3) -> Linear(256, 3)`, `394,755` head params).
- **Regularization & Unfreezing:** `drop_path_rate=0.2` (up from `0.1`), `unfreeze_top_blocks=1` (Stage B unfreezes only `layers[3].blocks[1]` + `backbone.norm` + `head` = `7,488,219` trainable params vs `15.37M` in Run 0, keeping `layers[3].downsample` and `layers[3].blocks[0]` frozen in `.eval()`).
- **Differential Stage B Learning Rates:** `lr_stage_b_backbone=2.0e-5`, `lr_stage_b_head=1.0e-4` (with `CosineAnnealingLR` decaying both groups smoothly to `eta_min=1.0e-6`).

**Training Dynamics (`outputs/phase2_1_swin/metrics/phase2_1_swin_training_log.csv`):**
- **Stage A peak (Epoch 2, 2/8):** `train_acc=0.4784`, `val_acc=0.6600`, `val_wF1=0.5521`, `val_mF1=0.5102` (`low_rec=0.0%`, `high_rec=100.0%`, `val_loss=1.0400`).
- **Stage A end (Epoch 8, 8/8):** `train_acc=0.6638`, `val_acc=0.4400`, `val_wF1=0.3652`, `val_loss=1.0319`.
- **Stage B / Overall peak (Epoch 39, Stage B 31/45):** `lr_backbone=5.19e-6`, `lr_head=2.28e-5`, `train_acc=0.8276`, `val_acc=0.6600`, `val_wF1=0.6361`, `val_mF1=0.6010` (`low_rec=21.4%`, `high_rec=72.7%`, `train_loss=0.9405` / `raw=0.5374`, `val_loss=0.9110`).
- **Stage B end (Epoch 53, Stage B 45/45):** `lr_backbone=1.00e-6`, `lr_head=1.00e-6`, `train_acc=0.8060`, `val_acc=0.6400`, `val_wF1=0.6056`, `val_mF1=0.5646`, `train_loss=0.9441` (`raw=0.5311`), `val_loss=0.9449`.
- **Overfitting check past peak (Ep 39 → Ep 53):** Overfitting was suppressed relative to Run 0 (`val_loss` ticked up by only `+0.0338` from `0.9110` to `0.9449`, and `train_acc` stayed in the `75.86%–83.19%` range: `82.76%` at Ep 39 → `80.60%` at Ep 53 vs Run 0's `95.69%`), but Stage B under-adapted: `Low_Severity` validation recall stayed `0.0%` through Ep 13 and peaked at `21.4%`.

**Test-Set Results (52 Feet / 26 Subjects):**

| Checkpoint | Epoch / Stage | Foot Acc | Weighted F1 | Macro F1 | Healthy P / R / F1 | Low_Sev P / R / F1 | High_Sev P / R / F1 | Errors (Under / Over) | Subject Acc |
|---|---|---|---|---|---|---|---|---|---|
| `stage_a` | Ep 2 (Stage A 2/8) | **67.31% (35/52)** | **0.5710** | **0.5256** | 0.846 / 78.6% / 0.815 | 0.000 / 0.0% / 0.000 | 0.615 / 100.0% / 0.762 | 17 (2 / 15, 11.76%) | **61.54% (16/26, 7 wrong, 3 split)** |
| `stage_b` / `overall` | Ep 39 (Stage B 31/45) | 55.77% (29/52) | 0.5466 | 0.5180 | 0.400 / 100.0% / 0.571 | 0.600 / 21.4% / 0.316 | 1.000 / 50.0% / 0.667 | 23 (23 / 0, 100.0%) | 42.31% (11/26, 8 wrong, 7 split) |

**Test Confusion Matrix — `overall` / `stage_b` (Ep 39):**

| True \ Pred | Healthy | Low_Severity | High_Severity | Support |
|---|---|---|---|---|
| **Healthy** | 14 | 0 | 0 | 14 |
| **Low_Severity** | **11** | 3 | 0 | 14 |
| **High_Severity** | **10** | 2 | 12 | 24 |

**Delta vs Run 0 (`overall` / `stage_b`) & Clinical Safety:**
- **Foot Acc / Weighted F1 / Macro F1:** `71.15% → 55.77%` (`-15.38 pp`), `0.7071 → 0.5466` (`-0.1605`), `0.7258 → 0.5180` (`-0.2078`).
- **`High_Severity` Recall:** `45.83% (11/24) → 50.00% (12/24)` (**`+4.17 pp`**), preserving `100.0%` `High_Severity` precision.
- **`Low_Severity` Recall & Healthy-Shift:** Collapsed from `85.71% (12/14)` down to `21.43% (3/14)` (`-64.29 pp`), with `11/14` `Low_Severity` and `10/24` `High_Severity` feet predicted as `Healthy` (`35/52` total `Healthy` predictions).
- **Anti-Mirror Under-Estimation Rate:** Unchanged at **`100.0%`** (`15/15` in Run 0 → `23/23` in Run 1; `0.0 pp` delta), failing both `anti_mirror_balanced_gate` (`<= 50.0%`) and `beats_phase1_1_baseline_gate` (`< 87.5%`), with errors shifting from `High→Low` (`13` in Run 0) to severe `High/Low→Healthy` (`21` in Run 1).
- **Stage A Note:** Frozen-backbone `stage_a` (Ep 2: `67.31%` acc, `0.5710` wF1, `61.54%` subject acc) outperformed `stage_b`/`overall` on test accuracy, wF1, and subject accuracy, though with `0.0%` `Low_Severity` recall (`12/14` Low predicted as High).

**Next-Step Conclusions:**
1. **Stage B under-adaptation caused by compounded throttling:** Freezing `layers[3].downsample` (`PatchMerging`) + `layers[3].blocks[0]` while throttling `layers[3].blocks[1]` to `lr_backbone=2.0e-5`, raising `drop_path_rate=0.2`, and adding a `0.4/0.3` bottleneck (`394K` params vs `2.3K` linear) prevented Stage B from adapting `layers[3]` representations (`train_loss_unweighted` stalled at `0.53` vs Run 0's `0.11`).
2. **Isolate variables in Run 2 (`phase2_2_swin`):** Decouple the architectural and optimization levers instead of stacking all 4 at once — test `masked_concat` with either (a) a lighter linear/single-dropout head and/or full `layers[3]` (`unfreeze_stages=1`, `unfreeze_top_blocks=null`) at intermediate backbone LR (`4e-5`–`5e-5`), or (b) keeping `unfreeze_top_blocks=1` with `lr_backbone=5e-5` and `drop_path_rate=0.1` so Stage B has enough gradient signal to separate `Low_Severity` from `Healthy`.

---

## 5. FastViT-SA12 (`phase2_fastvit`) — Detailed Run History & Diagnostics

### Run 0 — Baseline (Executed 2026-12-07)

**Configuration Snapshot:**
- **Backbone:** `fastvit_sa12.apple_in1k` (`pretrained=true`, `unfreeze_stages=1` → `stages[3]` + `final_conv`, `6.83M` Stage B trainable params)
- **Input:** `256×128` bilinear+mask, unpadded (`pad=(0,0)`), `3` channels, `[0, 1]` scale
- **Head:** `Dropout(0.3) -> Linear(1024, 3)`
- **Training:** Stage A `8` ep (`AdamW`, `lr=1e-3`, `wd=1e-4`), Stage B `45` ep (`AdamW`, `lr=1e-4`, `wd=1e-2`, `CosineAnnealingLR`, `eta_min=1e-6`, `max_grad_norm=1.0`, `drop_last=true`, `use_amp=false` FP32)
- **Loss:** `OrdinalWeightedCELoss(under_penalty=2.0, over_penalty=1.0)` + sklearn balanced train class weights

**Training Dynamics (`outputs/phase2_fastvit/metrics/phase2_fastvit_training_log.csv`):**
- **Stage A peak (Epoch 5):** `train_acc=0.7143`, `val_acc=0.5200`, `val_wF1=0.4255`, `val_mF1=0.3856` (`low_rec=0.0%`, `high_rec=90.9%`).
- **Stage A end (Epoch 8):** `train_acc=0.7232`, `val_acc=0.5200`, `val_wF1=0.4255`, `val_loss=1.0441`.
- **Stage B / Overall peak (Epoch 9, Stage B 1/45):** `train_acc=0.5491`, `val_acc=0.5600`, `val_wF1=0.4669`, `val_mF1=0.4309` (`low_rec=0.0%`, `high_rec=95.5%`).
- **Stage B end (Epoch 53):** `train_acc=0.9821` vs `val_acc=0.5200`, `val_wF1=0.4092`, `train_loss=0.1941` (`raw=0.0764`) vs `val_loss=1.9812` → severe Stage B memorization immediately after Epoch 9.

**Test-Set Results (52 Feet / 26 Subjects):**

| Checkpoint | Epoch / Stage | Foot Acc | Weighted F1 | Macro F1 | Healthy P / R / F1 | Low_Sev P / R / F1 | High_Sev P / R / F1 | Errors (Under / Over) | Subject Acc |
|---|---|---|---|---|---|---|---|---|---|
| `stage_a` | Ep 5 (Stage A 5/8) | **61.54% (32/52)** | **0.5181** | **0.4704** | 0.750 / 64.3% / 0.692 | 0.000 / 0.0% / 0.000 | 0.575 / 95.8% / 0.719 | 20 (3 / 17, 15.0%) | 57.69% (15/26, 9 wrong, 2 split) |
| `stage_b` / `overall` | Ep 9 (Stage B 1/45) | 57.69% (30/52) | 0.4749 | 0.4224 | 0.857 / 42.9% / 0.571 | 0.000 / 0.0% / 0.000 | 0.533 / 100.0% / 0.696 | 22 (1 / 21, 4.55%) | 57.69% (15/26, 11 wrong, 0 split) |

**Test Confusion Matrix — `overall` / `stage_b` (Ep 9):**

| True \ Pred | Healthy | Low_Severity | High_Severity | Support |
|---|---|---|---|---|
| **Healthy** | 6 | 0 | **8** | 14 |
| **Low_Severity** | 1 | **0** | **13** | 14 |
| **High_Severity** | 0 | 0 | 24 | 24 |

**Run 0 Diagnosis (What to Optimize):**
1. **Total `Low_Severity` collapse (`0.0%` recall in both Stage A and Stage B):** `45/52` test predictions collapsed onto `High_Severity` (`40/52` in Stage A). Note that `stage_a` (Ep 5, `61.54%` acc, `0.5181` wF1) actually outperformed `stage_b` / `overall` (Ep 9, `57.69%`, `0.4749` wF1) on the test set!
2. **Immediate Stage B overfitting (`Ep 9` peak = Epoch 1 of Stage B):** Unfreezing `stages[3]` + `final_conv` (`6.83M` params, including `10` active `BatchNorm2d` layers) at `lr_stage_b=1e-4` caused `train_acc` to reach `98.21%` while `val_loss` diverged to `1.9812`.
3. **ImageNet BN mismatch / input sensitivity:** Frozen early `stem` and `stages[0..2]` (`64` `BatchNorm2d` layers) retain ImageNet mean/var statistics while receiving `[0, 1]` thermal arrays (where `0.0` background dominates edges) without ImageNet channel normalization or Conv-adapter calibration, likely saturating activations toward `High_Severity` under `OrdinalWeightedCELoss(2.0, 1.0)`.

---

## 6. Optimization Run Log (Append Here for Every Experiment)

Use this table to record every subsequent tuning run cleanly before modifying `config.yaml` or model code:

| Run ID | Model | Date | What Changed (Head / Backbone / Loss / Hyperparams) | Best Ep (Stage) | Val wF1 | Test Acc | Test wF1 | Test mF1 | High-Sev Rec | Low-Sev Rec | Under-Est Rate | Subject Acc | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Run 0 | `phase2_swin` | 2026-12-07 | Baseline (Spec v1) | Ep 18 (B) | 0.7050 | 71.15% | 0.7071 | 0.7258 | 45.83% | 85.71% | 100.0% | 61.54% | Baseline |
| Run 0 | `phase2_fastvit` | 2026-12-07 | Baseline (Spec v1, FP32) | Ep 9 (B) | 0.4669 | 57.69% | 0.4749 | 0.4224 | 100.00% | 0.00% | 4.55% | 57.69% | Baseline (`stage_a` Ep 5: 61.54% / 0.5181) |
| Run 1 | `phase2_1_swin` | 2026-12-09 | `masked_concat` + `bottleneck` (`256`, `0.4/0.3`) + `drop_path=0.2` + `unfreeze_top_blocks=1` + diff LR (`2e-5`/`1e-4`) | Ep 39 (B) | 0.6361 | 55.77% | 0.5466 | 0.5180 | 50.00% | 21.43% | 100.0% | 42.31% | Regressed vs Run 0 (under-adapted Stage B; `stage_a` Ep 2: 67.31% / 0.5710) |

---

## 7. Candidate Optimization Levers (Not Yet Executed — Requires Supervisor Approval)

### For Swin-Tiny (`phase2_swin`)
1. **Granular Stage B Unfreezing (`[Executed in Run 1 -> under-adapted]`):** Tested `unfreeze_top_blocks=1` (`layers[3].blocks[1]`, `7.49M` Stage B params) with `drop_path_rate=0.2` and differential LR (`2e-5` backbone / `1e-4` head); suppressed memorization but throttled `Low_Severity` learning. Candidate for Run 2: decouple `unfreeze_stages=1` or raise `lr_backbone` to `4e-5`–`5e-5` with `drop_path_rate=0.1`.
2. **Classification Head Upgrade (`[Executed in Run 1 -> regressed]`):** Tested `masked_concat` (`1536`-dim) + `Linear(1536, 256) -> LayerNorm -> GELU -> Dropout(0.4/0.3)`; candidate for Run 2: test `masked_concat` with a simpler linear/single-dropout head or lighter regularization.
3. **Ordinal Penalty & Class Balance Calibration:** `13/24` High_Severity errors fell into `Low_Severity`; test `ordinal_under_penalty` tuning (`2.0` → `2.5` or `3.0`) or label smoothing / focal-ordinal weighting, and check whether unpadded/aspect-preserving windowing or `swin_tiny` `drop_path_rate` regularization helps.

### For FastViT-SA12 (`phase2_fastvit`)
1. **Unfreezing Depth & BN Adaptation (`stem` / `stages[2..3]`):** Because `stem` + `stages[0..2]` hold ImageNet `BatchNorm2d` stats calibrated on natural RGB images (`mean/std` normalized), keeping all `64` early BN layers frozen on `[0, 1]` thermograms may severely distort features. Test:
   - Unfreezing `stages[2]` + `stages[3]` (or gradual BN recalibration / smaller `lr_stage_b` e.g. `3e-5` with higher `weight_decay` or `drop_path`), **or**
   - Unfreezing **only** `stages[3].blocks` + `final_conv` + `head` (keeping `stages[3].downsample` frozen) to reduce Stage B memorization (`98.2%` train acc).
2. **Input / Channel Adaptation for Early Conv Stem:** Compare `[0, 1]` input vs. foreground-aware normalization or a learnable `1×1` input adapter (`Conv2d(1, 3, 1)` / `BatchNorm2d` stem adapter) so ImageNet-pretrained `stem` convolutions receive well-scaled activations without losing zeroed background.
3. **Head Regularization & Loss Calibration:** Test a bottleneck head (`Linear(1024, 256) -> LayerNorm/BN1d -> GELU -> Dropout(0.4/0.3) -> Linear(256, 3)`) and tune `ordinal_under_penalty` (`2.0` → `1.5` or `1.0` plain weighted CE) to fix the `Low_Severity` `0.0%` recall collapse caused by over-predicting `High_Severity`.
4. **Lighter Variant Check (if SA12 remains unstable on 232 samples):** Compare `fastvit_t12` (`6.53M`) or `fastvit_sa12.apple_dist_in1k` under the same pipeline.
