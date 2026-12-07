# 08: Training Execution, Test Evaluation & Cross-Architecture Benchmark

**What to build:** Execute the complete 53-epoch (8 Stage A + 45 Stage B) training runs for both `phase2_swin` (`src/train_phase2_swin.py`) and `phase2_fastvit` (`src/train_phase2_fastvit.py`) on the locked 1-fold split, run `src/evaluate.py` across all saved checkpoints (`--checkpoint all`) for both models, verify every generated artifact (4 checkpoints, training logs/curves, TensorBoard events, standard metrics, anti-mirror JSONs, and all 3 confusion matrices per checkpoint), and record a structured cross-architecture benchmark table comparing EfficientNet-B0 (Phase 1.1/1.2), ViT-Tiny (Phase 2), Swin-Tiny (`phase2_swin`), and FastViT-SA12 (`phase2_fastvit`).

**Blocked by:** 05: Phase 2 Swin-Tiny Training Script, 06: Phase 2 FastViT-SA12 Training Script, 07: Phase-Aware Evaluation Extensions for Swin-Tiny and FastViT-SA12

**Type:** task

**Status:** ready-for-agent

**Execution & verification steps:**
1. Run `python src/train_phase2_swin.py` (53 epochs, GTX 1650 FP16 AMP) — confirm zero NaNs, zero mode-tripwire failures, and all 4 checkpoints written under `outputs/phase2_swin/checkpoints/`.
2. Run `python src/evaluate.py --phase phase2_swin --checkpoint all` — confirm `overall`, `stage_a`, and `stage_b` metrics, anti-mirror JSONs, and all 3 CM PNGs (`standard`, `tta_avg` [52], `tta_per_view` [416]) are generated without McNemar files.
3. Run `python src/train_phase2_fastvit.py` (53 epochs, GTX 1650 FP16 AMP) — confirm zero NaNs, zero BN/mode-tripwire failures, and all 4 checkpoints written under `outputs/phase2_fastvit/checkpoints/`.
4. Run `python src/evaluate.py --phase phase2_fastvit --checkpoint all` — confirm `overall`, `stage_a`, and `stage_b` metrics, anti-mirror JSONs, and all 3 CM PNGs (`standard`, `tta_avg` [52], `tta_per_view` [416]) are generated without McNemar files.
5. Append verified benchmark metrics and cross-architecture comparison table (EfficientNet-B0 v2/v3 vs ViT-Tiny vs Swin-Tiny vs FastViT-SA12, plus Stage A vs Stage B vs Overall breakdown for both new models) under a `## Benchmark Results` section in this ticket.
6. Draft proposed `.agents/AGENTS.md` Phase Workflow and Folder Structure updates for supervisor approval (do not edit `AGENTS.md` without supervisor sign-off).

- [ ] `phase2_swin` 53-epoch training completed cleanly; 4 checkpoints, CSV log, TensorBoard logs, and curves plot verified under `outputs/phase2_swin/`
- [ ] `phase2_swin` test evaluation (`--checkpoint all`) completed cleanly; standard metrics, subject-level CSV, anti-mirror JSON, and 3 CM PNGs verified for `overall`, `stage_a`, and `stage_b`
- [ ] `phase2_fastvit` 53-epoch training completed cleanly; 4 checkpoints, CSV log, TensorBoard logs, and curves plot verified under `outputs/phase2_fastvit/`
- [ ] `phase2_fastvit` test evaluation (`--checkpoint all`) completed cleanly; standard metrics, subject-level CSV, anti-mirror JSON, and 3 CM PNGs verified for `overall`, `stage_a`, and `stage_b`
- [ ] Cross-architecture benchmark table recorded (foot accuracy, weighted F1, macro F1, High-Severity recall, under-estimation rate, subject-level accuracy across Phase 1.1, Phase 1.2, Phase 2 ViT-Tiny, `phase2_swin`, and `phase2_fastvit`)
- [ ] Proposed `.agents/AGENTS.md` update presented to supervisor for approval
