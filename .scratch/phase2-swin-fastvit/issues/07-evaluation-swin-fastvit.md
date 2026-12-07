# 07: Phase-Aware Evaluation Extensions for Swin-Tiny and FastViT-SA12

**What to build:** Extend `src/evaluate.py` with dedicated evaluation sections for `--phase phase2_swin` and `--phase phase2_fastvit` plus a `--checkpoint {overall,stage_a,stage_b,all}` CLI flag (default: `all` for these two tracks). Evaluates each selected checkpoint on the locked 52-foot (26-subject) held-out test split, produces all standard foot-level, contralateral foot pair (subject-level), and anti-mirror clinical safety artifacts (explicitly omitting McNemar's test), and renders three distinct confusion matrix PNGs per evaluated checkpoint: standard single-pass (52 feet), probability-averaged TTA (52 feet), and pooled per-view TTA (`52 × 8 = 416` views).

**Blocked by:** 04: Pre-flight Verification Test Suites (Swin-Tiny & FastViT-SA12)

**Type:** task

**Status:** ready-for-agent

**Evaluation contract (CRITICAL INVARIANTS):**
- **Backwards compatibility:** Existing `--phase phase1_0`, `phase1_1`, `phase1_2`, and `phase2` behavior and CLI flags remain completely unchanged.
- **Model & dataset dispatch:**
  - `--phase phase2_swin` builds `build_swin_tiny(...)` from `config.yaml['phase2_swin']` and loads `ThermalDataset('test', manifest_path, augment=False, phase='2_swin')`.
  - `--phase phase2_fastvit` builds `build_fastvit(...)` from `config.yaml['phase2_fastvit']` and loads `ThermalDataset('test', manifest_path, augment=False, phase='2_fastvit')`.
- **Multi-checkpoint evaluation (`--checkpoint overall|stage_a|stage_b|all`, default `all`):**
  - `overall` evaluates `out_checkpoint_best` → primary `metrics/` & `plots/` paths from `config.yaml`.
  - `stage_a` evaluates `out_checkpoint_best_stage_a` → segregated `stage_a` paths from `config.yaml`.
  - `stage_b` evaluates `out_checkpoint_best_stage_b` → segregated `stage_b` paths from `config.yaml`.
  - `all` runs `overall`, `stage_a`, and `stage_b` sequentially in one invocation.
- **Standard metrics (single-pass un-augmented ONLY):**
  - Strict alignment assertions: `len(all_preds) == len(test_ds.df) == 52` and `all_labels == expected_labels_3`.
  - Save classification report CSV, foot-level predictions CSV (`true_6class`, `true_3class`, `predicted_3class`), contralateral foot pair subject-level CSV, and anti-mirror clinical safety JSON (`anti_mirror_balanced_gate <= 50.0%`, `beats_phase1_1_baseline_gate < 87.5%`, checkpoint epoch & stage provenance).
  - **Do NOT compute or save McNemar's test** for `phase2_swin` or `phase2_fastvit`.
- **Three Confusion Matrix PNGs per checkpoint (all paths from `config.yaml`):**
  1. **Standard CM (`cm_plot`):** Row-normalized CM from single-pass un-augmented predictions (52 feet).
  2. **Probability-Averaged TTA CM (`cm_tta_avg_plot`):** For each of the 52 test feet, generate `tta_n_augments` (8) views (1 original + 7 conservative transforms via `build_tta_transforms(phase_cfg)`), average softmax probabilities across the 8 views → 1 prediction per foot (52 predictions) → row-normalized CM PNG.
  3. **Pooled Per-View TTA CM (`cm_tta_per_view_plot`):** Using the **exact same 8 views** per foot (seeded deterministically with `cfg['seed']`), take the argmax prediction of every individual view → `52 × 8 = 416` `(true_label, pred_label)` pairs → row-normalized CM PNG showing per-augmentation stability (title clearly notes `n=416 views: 52 feet x 8 TTA`).
- **Strict TTA Isolation Invariant:** TTA predictions are used **exclusively** to plot the two extra confusion matrix PNGs (#2 and #3). None of the reported scalar scores (test accuracy, weighted F1, macro F1, classification report CSV, predictions CSV, subject-level CSV, anti-mirror JSON) may be modified or replaced by TTA outputs.

- [ ] `src/evaluate.py` imports `build_swin_tiny` and `build_fastvit` and dispatches `--phase phase2_swin` and `--phase phase2_fastvit` with config-driven parameters
- [ ] `--checkpoint {overall,stage_a,stage_b,all}` CLI flag added (default `all` for `phase2_swin` and `phase2_fastvit`)
- [ ] Helper implemented to run seeded TTA once per image and return both probability-averaged predictions (`len == 52`) and pooled per-view predictions (`len == 52 * tta_n_augments == 416`)
- [ ] Three distinct confusion matrix PNGs saved per evaluated checkpoint (`standard`, `tta_avg` [n=52], `tta_per_view` [n=416]) with distinct descriptive titles and zero impact on scalar scores
- [ ] Standard classification report CSV, predictions CSV, subject-level CSV, and anti-mirror JSON saved for each evaluated checkpoint; McNemar's test omitted
- [ ] Existing `--phase phase1_0`, `phase1_1`, `phase1_2`, and `phase2` evaluation paths verified completely unaffected
