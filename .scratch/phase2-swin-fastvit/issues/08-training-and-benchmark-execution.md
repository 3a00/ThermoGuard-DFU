# 08: Training Execution, Test Evaluation & Cross-Architecture Benchmark

**What to build:** Execute the complete 53-epoch (8 Stage A + 45 Stage B) training runs for both `phase2_swin` (`src/train_phase2_swin.py`) and `phase2_fastvit` (`src/train_phase2_fastvit.py`) on the locked 1-fold split, run `src/evaluate.py` across all saved checkpoints (`--checkpoint all`) for both models, verify every generated artifact (4 checkpoints, training logs/curves, TensorBoard events, standard metrics, anti-mirror JSONs, and all 3 confusion matrices per checkpoint), and record a structured cross-architecture benchmark table comparing EfficientNet-B0 (Phase 1.1/1.2), ViT-Tiny (Phase 2), Swin-Tiny (`phase2_swin`), and FastViT-SA12 (`phase2_fastvit`).

**Blocked by:** 05: Phase 2 Swin-Tiny Training Script, 06: Phase 2 FastViT-SA12 Training Script, 07: Phase-Aware Evaluation Extensions for Swin-Tiny and FastViT-SA12

**Type:** task

**Status:** done

**Execution & verification steps:**
1. Run `python src/train_phase2_swin.py` (53 epochs, GTX 1650 FP16 AMP) — confirm zero NaNs, zero mode-tripwire failures, and all 4 checkpoints written under `outputs/phase2_swin/checkpoints/`.
2. Run `python src/evaluate.py --phase phase2_swin --checkpoint all` — confirm `overall`, `stage_a`, and `stage_b` metrics, anti-mirror JSONs, and all 3 CM PNGs (`standard`, `tta_avg` [52], `tta_per_view` [416]) are generated without McNemar files.
3. Run `python src/train_phase2_fastvit.py` (53 epochs, `use_amp: false` FP32 per `config.yaml` / Ticket 04) — confirm zero NaNs, zero BN/mode-tripwire failures, and all 4 checkpoints written under `outputs/phase2_fastvit/checkpoints/`.
4. Run `python src/evaluate.py --phase phase2_fastvit --checkpoint all` — confirm `overall`, `stage_a`, and `stage_b` metrics, anti-mirror JSONs, and all 3 CM PNGs (`standard`, `tta_avg` [52], `tta_per_view` [416]) are generated without McNemar files.
5. Append verified benchmark metrics and cross-architecture comparison table (EfficientNet-B0 v2/v3 vs ViT-Tiny vs Swin-Tiny vs FastViT-SA12, plus Stage A vs Stage B vs Overall breakdown for both new models) under a `## Benchmark Results` section in this ticket.
6. Draft proposed `.agents/AGENTS.md` Phase Workflow and Folder Structure updates for supervisor approval (do not edit `AGENTS.md` without supervisor sign-off).

- [x] `phase2_swin` 53-epoch training completed cleanly; 4 checkpoints, CSV log, TensorBoard logs, and curves plot verified under `outputs/phase2_swin/`
- [x] `phase2_swin` test evaluation (`--checkpoint all`) completed cleanly; standard metrics, subject-level CSV, anti-mirror JSON, and 3 CM PNGs verified for `overall`, `stage_a`, and `stage_b`
- [x] `phase2_fastvit` 53-epoch training completed cleanly; 4 checkpoints, CSV log, TensorBoard logs, and curves plot verified under `outputs/phase2_fastvit/`
- [x] `phase2_fastvit` test evaluation (`--checkpoint all`) completed cleanly; standard metrics, subject-level CSV, anti-mirror JSON, and 3 CM PNGs verified for `overall`, `stage_a`, and `stage_b`
- [x] Cross-architecture benchmark table recorded (foot accuracy, weighted F1, macro F1, High-Severity recall, under-estimation rate, subject-level accuracy across Phase 1.1, Phase 1.2, Phase 2 ViT-Tiny, `phase2_swin`, and `phase2_fastvit`)
- [x] Proposed `.agents/AGENTS.md` update presented to supervisor for approval

## Benchmark Results

Executed 2026-12-07 on NVIDIA GeForce GTX 1650 (4 GB VRAM) using locked splits (`train=232, val=50, test=52` feet; `26` test subjects) and offline-cached pretrained weights (`HF_HUB_OFFLINE=1`).

### Cross-Architecture Benchmark Comparison (52 Test Feet / 26 Test Subjects)

| Architecture | Phase / Track | Inference / Checkpoint | Foot Acc | Weighted F1 | Macro F1 | High-Sev Recall | Under-Est Rate | Subject Acc |
|---|---|---|---|---|---|---|---|---|
| EfficientNet-B0 v2 | `phase1_1` | Single Best (`ep10`) | 69.23% (36/52) | 0.7024 | 0.6791 | 66.67% (16/24) | 87.50% (14/16) | 61.54% (16/26) |
| EfficientNet-B0 v3 | `phase1_2` | Single Best (`phase1_2` current CSV) | 73.08% (38/52) | 0.7329 | 0.7288 | 62.50% (15/24) | 92.86% (13/14) | 61.54% (16/26) |
| EfficientNet-B0 v3 | `phase1_2` | TTA + Ensemble (`HEAD` / `AGENTS.md`) | 80.77% (42/52) | 0.8104 | 0.7993 | 75.00% (18/24) | 100.00% (10/10) | 73.08% (19/26) |
| ViT-Tiny (`vit_tiny_patch16_224`) | `phase2` | Single Best (`ep35`, Stage B) | 88.46% (46/52) | 0.8842 | 0.8774 | 87.50% (21/24) | 83.33% (5/6) | 76.92% (20/26) |
| **Swin-Tiny (`swin_tiny_patch4_window7_224.ms_in1k`)** | **`phase2_swin`** | **Overall / Stage B Best (`ep18`)** | **71.15% (37/52)** | **0.7071** | **0.7258** | **45.83% (11/24)** | **100.00% (15/15)** | **61.54% (16/26)** |
| **FastViT-SA12 (`fastvit_sa12.apple_in1k`)** | **`phase2_fastvit`** | **Overall / Stage B Best (`ep9`)** | **57.69% (30/52)** | **0.4749** | **0.4224** | **100.00% (24/24)** | **4.55% (1/22)** | **57.69% (15/26)** |

### Stage A vs Stage B vs Overall Breakdown (`phase2_swin` & `phase2_fastvit`)

- **`phase2_swin` (FP16 AMP, `batch_size=16`, `drop_last=false`, zero NaNs, zero tripwire failures):**
  - `overall` (Epoch 18, Stage B 10/45, val wF1 `0.7050`): Test Acc `71.15%` (37/52), wF1 `0.7071`, mF1 `0.7258` | Recall: Healthy `100.00%`, Low `85.71%`, High `45.83%` | Errors: `15` (`15` under, `0` over, rate `100.0%`; `anti_mirror_balanced_gate=false`, `beats_phase1_1_baseline_gate=false`) | Subject: `16/26` (`61.54%`, `5` wrong, `5` split).
  - `stage_a` (Epoch 3, Stage A 3/8, val wF1 `0.5467`): Test Acc `53.85%` (28/52), wF1 `0.4690`, mF1 `0.4181` | Recall: Healthy `100.00%`, Low `0.00%`, High `58.33%` | Errors: `24` (`21` under, `3` over, rate `87.5%`; `anti_mirror_balanced_gate=false`, `beats_phase1_1_baseline_gate=false`) | Subject: `13/26` (`50.00%`, `11` wrong, `2` split).
  - `stage_b` (Epoch 18, Stage B 10/45, val wF1 `0.7050`): Identical to `overall` above.
- **`phase2_fastvit` (FP32 `use_amp: false` per `config.yaml` / Ticket 04, `batch_size=16`, `drop_last=true`, zero NaNs, zero BN/tripwire failures):**
  - `overall` (Epoch 9, Stage B 1/45, val wF1 `0.4669`): Test Acc `57.69%` (30/52), wF1 `0.4749`, mF1 `0.4224` | Recall: Healthy `42.86%`, Low `0.00%`, High `100.00%` | Errors: `22` (`1` under, `21` over, rate `4.55%`; `anti_mirror_balanced_gate=true`, `beats_phase1_1_baseline_gate=true`, driven by High_Severity over-prediction with `0.0%` Low_Severity recall) | Subject: `15/26` (`57.69%`, `11` wrong, `0` split).
  - `stage_a` (Epoch 5, Stage A 5/8, val wF1 `0.4255`): Test Acc `61.54%` (32/52), wF1 `0.5181`, mF1 `0.4704` | Recall: Healthy `64.29%`, Low `0.00%`, High `95.83%` | Errors: `20` (`3` under, `17` over, rate `15.0%`; `anti_mirror_balanced_gate=true`, `beats_phase1_1_baseline_gate=true`) | Subject: `15/26` (`57.69%`, `9` wrong, `2` split).
  - `stage_b` (Epoch 9, Stage B 1/45, val wF1 `0.4669`): Identical to `overall` above.

### Verification Summary

- All 28 artifacts under `outputs/phase2_swin/` and 28 artifacts under `outputs/phase2_fastvit/` verified (`4` `.pth` checkpoints, CSV log, TensorBoard `events.out.tfevents.*`, training curves PNG, and `overall`/`stage_a`/`stage_b` classification report CSV, predictions CSV, subject-level CSV, anti-mirror JSON, and 3 CM PNGs: standard, `tta_avg`, `tta_per_view`). Zero McNemar files generated.

### Proposed `.agents/AGENTS.md` Update (Pending Supervisor Sign-Off)

Do not apply to `.agents/AGENTS.md` until supervisor approves:

1. **Hardware defaults / Banned operations & AMP note:**
   - Note supervisor-approved Phase 2 sibling benchmark exceptions (`swin_tiny_patch4_window7_224.ms_in1k`: 27.52M params, FP16 AMP, ~0.356 GB peak VRAM; `fastvit_sa12.apple_in1k`: 10.56M params, FP32 `use_amp: false` to avoid GTX 1650 TU117 cuDNN 9.1.0 FP16 NaN in `Conv2d(512, 128, 1x1)`, ~0.180 GB peak VRAM).
2. **Phase workflow table (add after `2 | - | ViT-Tiny`):**
   - `| 2 | 2 (Swin) | Swin-Tiny hierarchical transformer (phase2_swin, 3-class, Ordinal Loss, FP16 AMP): sibling benchmark | Done (overall/stage_b: acc=71.15%, wF1=0.7071; stage_a: acc=53.85%, wF1=0.4690) |`
   - `| 2 | 2 (FastViT) | FastViT-SA12 hybrid transformer (phase2_fastvit, 3-class, Ordinal Loss, FP32): sibling benchmark | Done (overall/stage_b: acc=57.69%, wF1=0.4749; stage_a: acc=61.54%, wF1=0.5181) |`
3. **Output rules & Folder structure:**
   - Add `outputs/phase2_swin/` and `outputs/phase2_fastvit/` (`checkpoints/`, `metrics/{,stage_a/,stage_b/}`, `plots/{,stage_a/,stage_b/}`, `tensorboard/`).
   - Add `.scratch/phase2-swin-fastvit/`, `src/models/swin_tiny.py`, `src/models/fastvit.py`, `src/train_phase2_swin.py`, `src/train_phase2_fastvit.py`, extended `src/datasets/thermal_dataset.py` (`2_swin`, `2_fastvit`), extended `src/evaluate.py` (`--phase phase2_swin | phase2_fastvit`, `--checkpoint`), and Phase 2 Swin/FastViT unit/preflight suites under `tests/`.
