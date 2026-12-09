# 11: Swin 2.1 Training Rerun, Multi-Checkpoint Evaluation & Progress Benchmark Update

**What to build:** Execute the full 53-epoch (`8` Stage A + `45` Stage B) training run for `phase2_1_swin` on the locked 1-fold split, evaluate all saved checkpoints (`overall`, `stage_a`, `stage_b`) on the 52 held-out test feet (26 subjects), verify all 28 segregated artifacts under `outputs/phase2_1_swin/` while confirming Run 0 (`outputs/phase2_swin/`) remains completely untouched, and update `.scratch/phase2-swin-fastvit/progress.md` with the complete Run 1 (`phase2_1_swin`) results, confusion matrices, and head-to-head comparison against Run 0 (`71.15%` acc, `0.7071` wF1, `45.83%` High-Sev recall) and Phase 2 ViT-Tiny (`88.46%` acc, `0.8842` wF1).

**Blocked by:** 10: Swin 2.1 Config, Differential-LR Training & Evaluation Pipeline Wiring

**Type:** task

**Status:** done

**Execution & verification steps:**
1. Run pre-flight tests (`pytest tests/test_swin_tiny.py tests/test_phase2_swin.py tests/test_train_phase2_swin.py tests/test_evaluate_swin_fastvit.py`) and confirm 100% pass before launching training.
2. Execute `python src/train_phase2_swin.py --phase phase2_1_swin` (53 epochs, GTX 1650 FP16 AMP) — confirm:
   - Differential Stage B LRs (`lr_backbone` starting at `2.0e-5`, `lr_head` starting at `1.0e-4`) recorded in `outputs/phase2_1_swin/metrics/phase2_1_swin_training_log.csv` and TensorBoard.
   - Zero NaN/Inf losses and zero mode-tripwire failures.
   - All 4 checkpoints (`best_val_f1`, `best_stage_a_val_f1`, `best_stage_b_val_f1`, `last_epoch`) saved under `outputs/phase2_1_swin/checkpoints/`.
3. Execute `python src/evaluate.py --phase phase2_1_swin --checkpoint all` — confirm `overall`, `stage_a`, and `stage_b` classification report CSVs, foot-level predictions CSVs, contralateral foot pair subject-level CSVs, anti-mirror JSONs, and all 3 confusion matrix PNGs (`standard` [52], `tta_avg` [52], `tta_per_view` [416]) exist under `outputs/phase2_1_swin/`, with zero McNemar files and zero modifications to `outputs/phase2_swin/`.
4. Update `.scratch/phase2-swin-fastvit/progress.md`:
   - Append **Run 1 (`phase2_1_swin`)** row to Section 6 (`Optimization Run Log`) and Section 3 (`Cross-Architecture Benchmark Snapshot`).
   - Add a `### Run 1 — Swin 2.1` subsection under Section 4 documenting config changes, Stage A/B training dynamics (overfitting check past peak epoch), `stage_a` / `stage_b` / `overall` test metrics, exact 3×3 test confusion matrix, `High_Severity` recall and anti-mirror under-estimation rate delta vs Run 0, and next-step conclusions.
5. Append a concise `## Benchmark Results` summary to this ticket (`11-swin-2-1-training-rerun-and-benchmark.md`).

- [x] Pre-flight & unit test suites pass cleanly prior to training
- [x] `python src/train_phase2_swin.py --phase phase2_1_swin` completes all 53 epochs cleanly with differential Stage B LRs (`2e-5` / `1e-4`), saving 4 checkpoints, CSV log, TensorBoard events, and training curves under `outputs/phase2_1_swin/`
- [x] `python src/evaluate.py --phase phase2_1_swin --checkpoint all` completes cleanly, generating all `overall`, `stage_a`, and `stage_b` metrics, anti-mirror JSONs, and 3 CM PNGs (`28` total artifacts under `outputs/phase2_1_swin/`)
- [x] Confirmed `outputs/phase2_swin/` (Run 0 baseline artifacts) remains completely unmodified
- [x] `.scratch/phase2-swin-fastvit/progress.md` and this ticket updated with verified Run 1 (`phase2_1_swin`) metrics, 3×3 confusion matrix, and delta analysis vs Swin Run 0 and ViT-Tiny

## Benchmark Results

Executed 2026-12-09 on NVIDIA GeForce GTX 1650 (4 GB VRAM) using locked splits (`train=232, val=50, test=52` feet; `26` test subjects) and offline-cached weights (`HF_HUB_OFFLINE=1`).

- **Training (`phase2_1_swin`, 53 epochs, FP16 AMP, differential Stage B LRs `2.0e-5` backbone / `1.0e-4` head, `7,488,219` Stage B trainable params):** Zero NaN/Inf losses, zero mode-tripwire failures.
  - Stage A best: Epoch 2 (`val_acc=0.6600`, `val_wF1=0.5521`, `val_mF1=0.5102`).
  - Stage B / Overall best: Epoch 39, Stage B 31/45 (`val_acc=0.6600`, `val_wF1=0.6361`, `val_mF1=0.6010`).
  - Epoch 53 end: `train_acc=0.8060`, `val_acc=0.6400`, `val_wF1=0.6056`, `val_loss=0.9449` (vs `0.9110` at Ep 39, `+0.0338` — overfitting suppressed relative to Run 0, Stage B under-adapted).
- **Test Evaluation (`52` feet / `26` subjects):**
  - `overall` / `stage_b` (Ep 39): Foot Acc `55.77%` (`29/52`), wF1 `0.5466`, mF1 `0.5180` | Recall: Healthy `100.00%` (`14/14`), Low `21.43%` (`3/14`), High `50.00%` (`12/24`) | Errors: `23` (`23` under, `0` over, rate `100.0%`; `anti_mirror_balanced_gate=false`, `beats_phase1_1_baseline_gate=false`) | Subject Acc: `42.31%` (`11/26` correct, `8` wrong, `7` split).
  - `stage_a` (Ep 2): Foot Acc `67.31%` (`35/52`), wF1 `0.5710`, mF1 `0.5256` | Recall: Healthy `78.57%`, Low `0.00%`, High `100.00%` | Errors: `17` (`2` under, `15` over, rate `11.76%`; `anti_mirror_balanced_gate=true`, `beats_phase1_1_baseline_gate=true`) | Subject Acc: `61.54%` (`16/26` correct, `7` wrong, `3` split).
- **3×3 Test Confusion Matrix (`overall` / `stage_b`, Ep 39):**
  - `Healthy`: `[14, 0, 0]` (14) | `Low_Severity`: `[11, 3, 0]` (14) | `High_Severity`: `[10, 2, 12]` (24).
- **Head-to-Head Delta:**
  - vs Swin Run 0 (`71.15%` acc, `0.7071` wF1, `45.83%` High-Sev recall, `100.0%` under-est): `-15.38 pp` acc, `-0.1605` wF1, `+4.17 pp` High-Sev recall, `-64.29 pp` Low-Sev recall, `0.0 pp` under-est rate delta (`100.0%`).
  - vs Phase 2 ViT-Tiny (`88.46%` acc, `0.8842` wF1): `-32.69 pp` acc, `-0.3377` wF1.
- **Artifact & Isolation Verification:** Confirmed all `28` segregated artifacts under `outputs/phase2_1_swin/` (`4` `.pth` checkpoints, CSV log, TensorBoard event, curves PNG, and `overall`/`stage_a`/`stage_b` report CSVs, predictions CSVs, subject CSVs, anti-mirror JSONs, and 3 CM PNGs each), zero McNemar files, and `28/28` SHA-256 checksums unchanged under `outputs/phase2_swin/`.
