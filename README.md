# ThermoGuard-DFU

ThermoGuard-DFU predicts diabetic foot ulcer risk from plantar thermograms across 167 subjects (334 feet). Colormap PNGs throw away the absolute °C scale when each image is normalized on its own. Instead, this pipeline reads raw temperature CSVs, scales them to a fixed 15 to 35°C physical range, keeps both feet of each patient in the same split, and trains CNN and Vision Transformer models under an asymmetric loss that penalizes missed high-risk feet twice as hard.

Everything runs on a single 4 GB GTX 1650 with FP16 mixed precision, reaching 88.46% test accuracy (46/52 feet, 0.8842 weighted F1) and 100.0% Healthy recall.

![Dataset Thermogram and Angiosome Preview](assets/dataset_thermogram_preview.png)

## Quick start

Environment setup:

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Raw dataset paths in [`config.yaml`](config.yaml):

```yaml
data:
  extracted_root: "IEE data port(original)/ThermoDataBase(IEE data port)/ThermoDataBase"
  excel_path:     "IEE data port(original)/ThermoDataBase(IEE data port)/ThermoDataBase/Plantar Thermogram Database.xlsx"
```

Run Phase 0 data preparation (TCI scoring, subject split, `.npy` preprocessing, class weights):

```bash
python src/pipeline/tci_labeling.py
python src/pipeline/data_split.py
python src/pipeline/preprocessing.py
python src/pipeline/compute_class_weights.py
```

Train and evaluate the Regional CNN (Phase 1.2):

```bash
python src/train_phase1_2.py
python src/evaluate.py --phase phase1_2 --use-tta --use-prob-ensemble
```

Train and evaluate the Vision Transformer (Phase 2):

```bash
python src/train_phase2.py
python src/evaluate.py --phase phase2
```

Run the test suite and inspect TensorBoard logs:

```bash
pytest tests/
tensorboard --logdir outputs/phase2_vit/tensorboard/
```

## Documentation

* Clinical and technical glossary, [`CONTEXT.md`](CONTEXT.md)
* Project rules, hardware limits, and phase log, [`.agents/AGENTS.md`](.agents/AGENTS.md)
* Hyperparameters and file paths, [`config.yaml`](config.yaml)
* 3-class severity grouping decision, [`docs/adr/0001-three-class-severity-grouping.md`](docs/adr/0001-three-class-severity-grouping.md)
* Asymmetric ordinal loss decision, [`docs/adr/0002-ordinal-weighted-cross-entropy-loss.md`](docs/adr/0002-ordinal-weighted-cross-entropy-loss.md)
* Phase 2 spec and ticket map, [`.scratch/phase2-vit/spec.md`](.scratch/phase2-vit/spec.md) and [`.scratch/phase2-vit/map.md`](.scratch/phase2-vit/map.md)

## Completed work

### Phase 0, TCI labels and physical preprocessing

* **TCI ground-truth check in [`src/pipeline/tci_labeling.py`](src/pipeline/tci_labeling.py).** Computed Thermal Change Index (TCI) scores for all 167 subjects (122 diabetic, 45 control; 334 feet) across the four angiosomes (`LPA`, `MPA`, `LCA`, `MCA`) against the reference vector `[26.1, 25.7, 26.4, 25.8]`°C. Scores matched the published IEEE spreadsheet across all 334 feet with `MAE = 1.10e-11` and zero mismatches.
* **Subject-level split in [`src/pipeline/data_split.py`](src/pipeline/data_split.py).** Stratified subjects with seed 42 into 116 train (232 feet), 25 val (50 feet), and 26 test (52 feet). Left and right feet from the same subject stay in the same split to prevent data leakage.
* **Fixed physical normalization in [`src/pipeline/preprocessing.py`](src/pipeline/preprocessing.py).** Read raw temperature CSVs rather than colormapped PNGs, mapped values linearly to `[15.0°C, 35.0°C]`, flipped left feet horizontally for consistent orientation, zero-masked background pixels, and wrote `128x64` `float32` `.npy` arrays to `data/processed/arrays/`.
* **Class weights and pixel statistics in [`src/pipeline/compute_class_weights.py`](src/pipeline/compute_class_weights.py).** Computed balanced inverse-frequency weights and train-only channel statistics (`pixel_mean = 0.5007`, `foreground_pixel_mean = 0.6862`). [`src/datasets/thermal_dataset.py`](src/datasets/thermal_dataset.py) applies spatial and noise augmentations only to the training split on the fly.

### Phase 1, convolutional baselines and regional pooling

![Phase 1.2 Regional CNN Architecture](assets/phase1_2_cnn_architecture.png)

Regional CNN architecture (Phase 1.2):

```text
+---------------------------------------------------------------------------------+
|                   PHASE 1.2: REGIONAL CNN ARCHITECTURE                          |
+---------------------------------------------------------------------------------+

                              [ Raw Thermogram (CSV) ]
                                         |
                                         v
+---------------------------------------------------------------------------------+
|  Phase 0 Preprocessing Pipeline:                                                |
|   - Fixed Physical Normalization: [15°C, 35°C] (Preserves absolute gradients)   |
|   - Anatomical Alignment: Horizontal flip for Left feet (Canonical orientation) |
|   - Background Zero-Masking: Explicitly set non-foot pixels to 0.0              |
+-------------------------------------+-------------------------------------------+
                                      |
                                      v
                     [ Canonical Array: 128 x 64 x 1 ]
                                      |
                                      v
                  +---------------------------------------+
                  |   EfficientNet-B0 Backbone (Stage B)  |
                  |   - Pretrained on ImageNet-1k         |
                  |   - features[0..6], [8]: Frozen       |
                  |   - features[7] + Head:  LR = 1e-4    |
                  +-------------------+-------------------+
                                      |
                                      v
                     [ Spatial Feature Map: 7 x 4 x 1280 ]
                                      |
                                      v
                  +---------------------------------------+
                  |      SpatialConcatPool2d (2 x 2)      |
                  |   Splits into 4 Anatomical Quadrants: |
                  |    * Forefoot Medial/Lateral (MPA/LPA)|
                  |    * Heel Medial/Lateral     (MCA/LCA)|
                  +-------------------+-------------------+
                                      |
                 +--------------------+--------------------+
                 |                                         |
                 v                                         v
    +-------------------------+               +-------------------------+
    |  Regional Avg Pooling   |               |   Regional Max Pooling  |
    |  (4 regions x 1280-d)   |               |   (4 regions x 1280-d)  |
    +------------+------------+               +------------+------------+
                 |                                         |
                 +--------------------+--------------------+
                                      |
                                      v
                  [ Concatenated Regional Vector: 10,240-d ]
                                      |
                                      v
                  +---------------------------------------+
                  |      2-Layer Bottleneck Head          |
                  |   - Linear(10240 -> 256) + BN1d + ReLU|
                  |   - Dropout(0.3) -> Linear(256 -> 3)  |
                  +-------------------+-------------------+
                                      |
    - - - - - - - - - - - - - - - - - + - - - - - - - - - - - - - - - - -
    | Training Objective              | Inference Pipeline
    v                                 v
  +---------------------------+     +-----------------------------------------+
  |  Ordinal Weighted CELoss  |     |  Test-Time Augmentation (TTA)           |
  |   - Class-balanced weights|     |   + Probability Checkpoint Ensemble     |
  |   - Under-penalty: 2.0x   |     +--------------------+--------------------+
  |   - Over-penalty:  1.0x   |                          |
  +---------------------------+                          v
                                    +-----------------------------------------+
                                    |       3-Class Risk Stratification       |
                                    |  [0] Healthy        -> 100.0% Recall    |
                                    |  [1] Low Severity   -> 76.9% P / 71.4% R|
                                    |  [2] High Severity  -> 100.0% Precision |
                                    |  Overall Test: 80.77% Acc | 0.8104 wF1  |
                                    +-----------------------------------------+
```

* **Phase 1.0, 6-class baseline in [`src/train_phase1_0.py`](src/train_phase1_0.py).** `EfficientNet-B0` with nearest-neighbor resize and unweighted cross-entropy across all 6 classes (`Healthy`, `DM_Grade0` to `DM_Grade4`) scored 38.46% test accuracy and 0.3267 weighted F1. Grades 0 to 2 hit 0.00 F1 because each had only 7 to 12 training subjects.
* **Phase 1.1, 3-class and ConcatPool in [`src/train_phase1_1.py`](src/train_phase1_1.py).** Merged the 6 labels into 3 Severity Grades (`Healthy`, `Low_Severity`, `High_Severity`, ADR-0001), switched to bilinear resize with hard `INTER_NEAREST` masking, added `ConcatPool2d` (`GAP + GMP`, 2,560 dims), and unfroze only `features[7]` in Stage B. Test accuracy jumped to 69.23% (0.7024 weighted F1), though 14 of 16 errors under-predicted severity.
* **Phase 1.2, regional CNN and ordinal loss in [`src/train_phase1_2.py`](src/train_phase1_2.py).** Replaced global pooling with `SpatialConcatPool2d` (`2x2` quadrant `GAP + GMP`, 10,240 dims) in [`src/models/efficientnet.py`](src/models/efficientnet.py) to separate forefoot/heel and medial/lateral angiosomes, and added `OrdinalWeightedCELoss` (ADR-0002, 2.0x penalty on under-prediction, 1.0x on over-prediction) in [`src/utils/losses.py`](src/utils/losses.py). Single-checkpoint evaluation scored 73.08% (0.7329 weighted F1); 8-view TTA plus plateau checkpoint probability ensembling reached 80.77% (42/52 feet, 0.8104 weighted F1).

### Phase 2, Vision Transformer baseline (`ViTTinyThermal`)

![Phase 2 ViT-Tiny Vision Transformer Architecture](assets/phase2_vit_architecture.png)

Vision Transformer architecture (Phase 2):

```text
+---------------------------------------------------------------------------------+
|                   PHASE 2: ViT-TINY VISION TRANSFORMER                          |
+---------------------------------------------------------------------------------+

                         [ Canonical Array: 128 x 64 x 1 ]
                                          |
                                          v
+---------------------------------------------------------------------------------+
|  Aspect-Ratio Preserving Adaptation:                                            |
|   1. Bilinear Interpolation: 128 x 64  ----->  224 x 112 (Preserves 2:1 anatomy)|
|   2. 3-Channel Replication:  1 x 224x112 --->  3 x 224 x 112 (RGB-equivalent)   |
|   3. Asymmetric Zero-Padding: 224 x 112 ---->  224 x 224 (+48L / +64R zeros)    |
+-------------------------------------+-------------------------------------------+
                                      |
                                      v
+---------------------------------------------------------------------------------+
|  Patch Embedding Layer (timm: vit_tiny_patch16_224):                            |
|   - 16 x 16 Non-overlapping Patches    ----->  196 Patch Tokens (14 x 14 grid)  |
|   - Prepend Learnable [CLS] Token      ----->  197 Total Tokens                 |
|   - Add 1D Learnable Positional Embeds ----->  Embedding Dimension D = 192      |
+-------------------------------------+-------------------------------------------+
                                      |
                                      v
+---------------------------------------------------------------------------------+
|  12 Transformer Encoder Blocks (Selective Fine-Tuning):                         |
|   - Multi-Head Self-Attention (MHSA: 3 heads per block, head dimension = 64)    |
|   - Blocks 0..9 frozen in eval(); Blocks 10..11 + final norm fine-tuned         |
|   - Models global thermal relationships across all foot angiosomes              |
+-------------------------------------+-------------------------------------------+
                                      |
                                      v
                  [ Extract [CLS] Token Representation (192-d) ]
                                      |
                                      v
                  +---------------------------------------+
                  |       Linear Classification Head      |
                  |   - Dropout(0.3) -> Linear(192 -> 3)  |
                  |   - Evaluated under FP16 AMP          |
                  +-------------------+-------------------+
                                      |
    - - - - - - - - - - - - - - - - - + - - - - - - - - - - - - - - - - -
    | Loss Optimization               | Benchmark Evaluation
    v                                 v
  +---------------------------+     +-----------------------------------------+
  |  Ordinal Weighted CELoss  |     |  Test Benchmark Performance (52 feet):  |
  |   - Balanced class weights|     |   * Accuracy:          88.46% (46 / 52) |
  |   - Under-penalty: 2.0x   |     |   * Weighted F1:       0.8842           |
  |   - Over-penalty:  1.0x   |     |   * Healthy Recall:   100.0%  (14 / 14) |
  +---------------------------+     |   * High-Sev Precision: 95.5% (21 / 22) |
                                    +-----------------------------------------+
```

* **Patch-aligned input layout in [`src/models/vit_tiny.py`](src/models/vit_tiny.py).** Wraps timm's `vit_tiny_patch16_224` (5,524,995 parameters; 12 blocks, `D = 192`, 3 heads per block) so self-attention can compare forefoot, arch, and heel temperatures directly. Resizing `128x64` to `224x112` keeps the 2:1 foot aspect ratio intact, and asymmetric padding (`48 px` left, `64 px` right) aligns the `112 px` foot to 7 of the 14 patch columns so zero 16 px patches cross the foot-to-border boundary.
* **Two-stage freeze and mode tripwires in [`src/train_phase2.py`](src/train_phase2.py).** Trains under `OrdinalWeightedCELoss` and FP16 AMP. Stage A (8 epochs, `lr = 1e-3`) updates only `Dropout(0.3) -> Linear(192, 3)` with the backbone in `eval()`. Stage B (45 epochs, `lr = 1e-4`) unfreezes `blocks[10..11]`, final `norm`, and `head` (890,691 trainable parameters), while `assert_stage_b_modes()` checks every epoch that blocks `0..9` stay in `eval()`.
* **Baseline test numbers and error audit.** The Epoch 35 checkpoint (val weighted F1 `0.8803`) reached 88.46% test accuracy (46/52 feet), 0.8842 weighted F1, 100.0% Healthy recall (14/14), 87.5% High-Severity recall (21/24), and 95.5% High-Severity precision (21/22). At the subject level, 20 of 26 patients had both feet classified right (76.92%), 0 had both wrong, and 6 split across left and right feet.
* **Open gaps and next work.** Five of the six foot errors still under-estimated severity, and on `n = 52` test feet the 11 vs. 3 discordant edge over Phase 1.2 single checkpoint is not statistically significant (`p = 0.0574`, exact McNemar test). Ticket 05 ablations on patch resolution (`224x112` vs. `224x224`) and unfreeze depth come next.

### Phase 3, hybrid CNN + ViT (planned)

Planned final model that will fuse regional convolutional features with transformer self-attention tokens once Phase 2 Ticket 05 ablations finish. [`config.yaml`](config.yaml) reserves `outputs/phase3_hybrid/` for its runs.

## Benchmark summary

![Benchmark Progression, Confusion Matrix, and Phase 2 Convergence](assets/benchmark_and_evaluation.png)

Model evolution on the locked 52-foot (26-subject) test split:

| Phase | Architecture | Key changes | Test Acc | Weighted F1 | Macro F1 |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Phase 1.0 | `EfficientNet-B0` | 6-class, NEAREST resize, standard CE | 38.46% | 0.3267 | 0.2169 |
| Phase 1.1 | `EfficientNet-B0 v2` | 3-class (ADR-0001), Bilinear+mask, `ConcatPool2d` | 69.23% | 0.7024 | 0.6791 |
| Phase 1.2 (Single) | `EfficientNet-B0 v3` | `SpatialConcatPool2d` (2x2), `OrdinalWeightedCELoss` | 73.08% | 0.7329 | 0.7288 |
| Phase 1.2 (TTA + Ens) | `EfficientNet-B0 v3` | 8-view TTA + plateau checkpoint probability ensemble | 80.77% | 0.8104 | 0.7993 |
| Phase 2.0 (Best Single) | `ViTTinyThermal` | Aspect `224x112` + `48L/64R` pad, selective Stage B | **88.46%** | **0.8842** | **0.8774** |

Phase 2 (`ViTTinyThermal`) per-class test results (`n = 52` feet):

| Severity class | Precision | Recall | F1-score | Support |
| :--- | ---: | ---: | ---: | ---: |
| `Healthy` | 0.8750 | 1.0000 | 0.9333 | 14 |
| `Low_Severity` | 0.7857 | 0.7857 | 0.7857 | 14 |
| `High_Severity` | 0.9545 | 0.8750 | 0.9130 | 24 |
| **Weighted / Total** | **0.8877** | **0.8846** | **0.8842** | **52** |

## Project reference

### Clinical setup
* Severity classes (ADR-0001): `Healthy` (Control), `Low_Severity` (`DM_Grade0` to `DM_Grade2`), `High_Severity` (`DM_Grade3` and `DM_Grade4`).
* TCI grade cutoffs on DM subjects: below `1.0` Grade 0, `1.0` to `2.0` Grade 1, `2.0` to `3.0` Grade 2, `3.0` to `5.0` Grade 3, above `5.0` Grade 4. Control subjects stay `Healthy`.
* Ordinal training loss (ADR-0002): `OrdinalWeightedCELoss` sets `under_penalty = 2.0` and `over_penalty = 1.0` during training only. Validation and test reporting use plain cross-entropy.

### Modules and scripts
* Data pipeline: [`src/pipeline/tci_labeling.py`](src/pipeline/tci_labeling.py), [`src/pipeline/data_split.py`](src/pipeline/data_split.py), [`src/pipeline/preprocessing.py`](src/pipeline/preprocessing.py), [`src/pipeline/compute_class_weights.py`](src/pipeline/compute_class_weights.py).
* Dataset loader: [`src/datasets/thermal_dataset.py`](src/datasets/thermal_dataset.py), applying ±10° rotation, 5% shift, 0.95 to 1.05x zoom, random erasing, and Gaussian noise on the training split only, with horizontal and vertical flips disabled permanently.
* Models and loss: [`src/models/efficientnet.py`](src/models/efficientnet.py), [`src/models/vit_tiny.py`](src/models/vit_tiny.py), [`src/utils/losses.py`](src/utils/losses.py).
* Training and evaluation: [`src/train_phase1_0.py`](src/train_phase1_0.py), [`src/train_phase1_1.py`](src/train_phase1_1.py), [`src/train_phase1_2.py`](src/train_phase1_2.py), [`src/train_phase2.py`](src/train_phase2.py), [`src/evaluate.py`](src/evaluate.py).

### Hardware and training settings
* Platform: NVIDIA GTX 1650 (4 GB VRAM), 16 GB RAM, Intel Core i5 12th Gen.
* Precision and loaders: FP16 AMP via `torch.cuda.amp.autocast`, `batch_size = 16`, `num_workers = 2`, `pin_memory = true`.

### Validation and integrity
* Automated tests: [`tests/test_phase2_vit.py`](tests/test_phase2_vit.py), [`tests/test_train_phase2.py`](tests/test_train_phase2.py), [`tests/test_phase2_evaluation.py`](tests/test_phase2_evaluation.py).
* Audit logs: `outputs/phase0_prep/` for TCI, split, and normalization checks; `outputs/phase2_vit/metrics/phase2_anti_mirror_summary.json` and `outputs/phase2_vit/metrics/phase2_mcnemar_significance_vs_phase1_2.json` for Phase 2 safety and significance tests.

## Repository layout

```text
thermalDFU/
├── README.md                         # Project overview, pipeline, and benchmarks
├── CONTEXT.md                        # Clinical and technical glossary
├── config.yaml                       # Central paths, hardware bounds, and hyperparameters
├── requirements.txt                  # Python dependencies
├── assets/                           # README visual figures (dataset, pipeline, results)
├── .agents/AGENTS.md                 # Project directives and phase workflow
├── .scratch/phase2-vit/              # Phase 2 spec, map, and engineering tickets
├── docs/adr/                         # Architecture Decision Records (0001, 0002)
├── data/
│   ├── subject_manifest.csv          # Locked split (116 train / 25 val / 26 test)
│   ├── file_traceability_manifest.csv
│   └── processed/                    # Generated 128x64 float32 .npy arrays and PNGs
├── outputs/
│   ├── phase0_prep/                  # Phase 0 validation reports, weights, and stats
│   ├── phase1_0_baseline/            # Phase 1.0 EfficientNet-B0 6-class artifacts
│   ├── phase1_1_upgraded/            # Phase 1.1 EfficientNet-B0 3-class artifacts
│   ├── phase1_2_regional/            # Phase 1.2 Regional EfficientNet artifacts
│   ├── phase2_vit/                   # Phase 2 ViT-Tiny checkpoints, metrics, TensorBoard
│   └── phase3_hybrid/                # Phase 3 Hybrid CNN+ViT output directory
├── src/
│   ├── datasets/                     # ThermalDataset with dynamic training augmentation
│   ├── models/                       # efficientnet.py, vit_tiny.py
│   ├── pipeline/                     # Phase 0 TCI, split, preprocessing, class weights
│   ├── utils/                        # OrdinalWeightedCELoss
│   ├── train_phase1_{0,1,2}.py       # Phase 1 training entrypoints
│   ├── train_phase2.py               # Phase 2 ViT-Tiny training entrypoint
│   └── evaluate.py                   # Phase-aware test evaluation and McNemar audit
└── tests/                            # ViT architecture, training, and evaluation tests
```

## Project information

* Project lead: wenalz (Senior Graduation Project)
* Primary dataset: IEEE Plantar Thermogram Database (Hernandez-Contreras et al., 2017 / 2019)
* Primary architecture: `ViTTinyThermal` (`vit_tiny_patch16_224`) + `OrdinalWeightedCELoss`
