# 04: Pre-flight Verification Test Suites (Swin-Tiny & FastViT-SA12)

**What to build:** Two automated pre-flight verification suites (`tests/test_phase2_swin.py` and `tests/test_phase2_fastvit.py`) mirroring `tests/test_phase2_vit.py`. These act as mandatory engineering gates before writing or executing any 53-epoch training runs, verifying config contracts, dataset tensor shapes/masks, 1ch & 3ch forward shapes, Stage A/B gradient and `.eval()`/`.train()` mode boundaries (including FastViT `BatchNorm2d` running-stat immutability), tripwire footgun enforcement, and GTX 1650 `<3.5 GB` FP16 VRAM headroom.

**Blocked by:** 01: Swin-Tiny Thermal Model Architecture, 02: FastViT-SA12 Thermal Model Architecture, 03: Config Schema & Dataset Input Support for Swin and FastViT

**Type:** task

**Status:** done

**Verification gates (both suites runnable via `python -m unittest` or `pytest`, exit code 0):**
- **`tests/test_phase2_swin.py`:**
  1. Config & dataset contract: `config.yaml['phase2_swin']` loads cleanly; `ThermalDataset(..., phase='2_swin')` produces `[3, 224, 112]` float32 tensors in `[0, 1]` with valid 3-class labels.
  2. Forward pass contract: `[16, 1, 224, 112]` and `[16, 3, 224, 112]` both produce `[16, 3]` logits with zero NaNs/Infs under `pad_width=(56, 56)`.
  3. Stage A gradient & mode boundary: Only `head` parameters have non-zero gradients; all backbone params have `requires_grad=False`, `grad is None`, and `backbone.training is False`.
  4. Stage B gradient & mode boundary (`unfreeze_stages=1`): `layers[3]`, `norm`, and `head` have non-zero gradients and `.training is True`; `patch_embed` and `layers[0..2]` have `grad is None` and `.training is False`.
  5. Tripwire tests: Calling `model.train()` after `freeze_backbone()` or `unfreeze_stage_b()` causes `assert_stage_a_modes()` / `assert_stage_b_modes()` to raise `RuntimeError`.
  6. Peak VRAM test: Stage B forward + backward + `AdamW` step at `batch_size=16` under `torch.amp.autocast('cuda')` consumes `<3.5 GB` peak CUDA memory (clean CPU fallback when CUDA unavailable).
- **`tests/test_phase2_fastvit.py`:**
  1. Config & dataset contract: `config.yaml['phase2_fastvit']` loads cleanly (`drop_last: true`); `ThermalDataset(..., phase='2_fastvit')` produces `[3, 256, 128]` float32 tensors in `[0, 1]` with valid 3-class labels.
  2. Forward pass contract: `[16, 1, 256, 128]` and `[16, 3, 256, 128]` both produce `[16, 3]` logits with zero NaNs/Infs under `pad_width=(0, 0)`.
  3. Stage A gradient, mode & BN immutability: Only `head` has non-zero gradients; entire backbone is in `.eval()`, and `BatchNorm2d` `running_mean`/`running_var` across `stem`, `stages[0..3]`, and `final_conv` remain bit-exact unchanged after a forward pass.
  4. Stage B gradient, mode & frozen-BN immutability (`unfreeze_stages=1`): `stages[3]`, `final_conv`, and `head` have non-zero gradients and `.training is True`; `stem` and `stages[0..2]` have `grad is None`, `.training is False`, and bit-exact unchanged `BatchNorm2d` running stats after a forward pass.
  5. Tripwire tests: Calling `model.train()` after `freeze_backbone()` or `unfreeze_stage_b()` causes `assert_stage_a_modes()` / `assert_stage_b_modes()` to raise `RuntimeError`.
  6. Peak VRAM test: Stage B forward + backward + `AdamW` step at `batch_size=16` under `torch.amp.autocast('cuda')` consumes `<3.5 GB` peak CUDA memory (clean CPU fallback when CUDA unavailable).

- [x] `tests/test_phase2_swin.py` created and passing all 6 contract tests with exit code 0
- [x] `tests/test_phase2_fastvit.py` created and passing all 6 contract tests with exit code 0
- [x] Peak CUDA VRAM measurements logged and confirmed `<3.5 GB` for both models on GTX 1650 (Swin-Tiny FP16 AMP: `0.356 GB`; FastViT-SA12 FP32 per supervisor-approved `use_amp: false`: `0.180 GB`)

## Comments

- **GTX 1650 pre-flight verification & FastViT precision resolution:** Under `torch.amp.autocast('cuda')` (`torch 2.6.0+cu124`, `cudnn 90100`, GTX 1650 SM 7.5), `fastvit_sa12.apple_in1k` triggers a cuDNN FP16 `NaN` in `Conv2d(512, 128, kernel_size=(1, 1))` (`backbone.stages[1].blocks[0].mlp.fc2`). Per supervisor decision, `config.yaml['phase2_fastvit']['use_amp']` is set to `false` (FP32 training, 2.35x faster than disabling cuDNN in FP16).
- **Measured Stage B `AdamW` (`batch_size=16`, `pretrained=True`) peak CUDA memory on GTX 1650:**
  - Swin-Tiny (`FP16 AMP`): `0.356 GB` (`< 3.5 GB`)
  - FastViT-SA12 (`FP32`, `use_amp: false`): `0.180 GB` (`< 3.5 GB`)
