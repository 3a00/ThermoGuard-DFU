# 02: FastViT-SA12 Thermal Model Architecture

**What to build:** A standalone PyTorch model module at `src/models/fastvit.py` wrapping `timm`'s `fastvit_sa12.apple_in1k` (hybrid `RepMixerBlock` Stages 0–2 + `AttentionBlock` Stage 3 + `RepConditionalPosEnc`) for 3-class plantar thermogram Severity Grade classification (`Healthy`, `Low_Severity`, `High_Severity`). The module docstring must include full architectural background (why `sa12` is chosen over conv-only `t8`/`t12`/`s12`, convolutional CPE enabling native unpadded `256×128` 2:1 inputs with exact stride-32 `8×4` attention grid, and `BatchNorm2d` freeze discipline), the complete two-stage transfer learning plan, and the non-negotiable training loop mode contract.

**Blocked by:** None (can start immediately)

**Type:** task

**Status:** ready-for-agent

**Design contract:**
- Constructor reads all architecture/input parameters explicitly: `model_name`, `num_classes`, `pretrained`, `dropout`, `pad_width=(pad_left, pad_right)` (default `(0, 0)`), `pad_height=(pad_top, pad_bottom)` (default `(0, 0)`).
- `forward()` defensively accepts `[B, 1, H, W]` (broadcasts 1→3 channels) or `[B, 3, H, W]` (raises `ValueError` otherwise), applies optional config-driven zero-padding only when non-zero, runs `self.backbone` (`num_classes=0` → 1024-dim pooled embedding), and outputs `[B, num_classes]` logits via `Dropout(dropout) -> Linear(embed_dim, num_classes)`.
- **BatchNorm2d freeze discipline (CRITICAL):** FastViT uses `BatchNorm2d` in `stem`, `stages[0..3]`, and `final_conv`. Any accidental `model.train()` corrupts running stats of frozen early stages.
- Stage A helper `freeze_backbone(model)`: freezes all `model.backbone` params (`requires_grad=False`) in `.eval()` mode (freezing all `BatchNorm2d` running stats); sets `model.head` trainable in `.train()` mode.
- Stage B helper `unfreeze_stage_b(model, unfreeze_stages=1)`: freezes full backbone in `.eval()`, then unfreezes the top `unfreeze_stages` stages of `model.backbone.stages` (default `1` → `stages[3]`: `downsample` + `pos_emb` + 2 `AttentionBlock`s, 6.68M params), `model.backbone.final_conv` (0.15M params), and `model.head`, placing only those active modules in `.train()` mode while `stem` and `stages[0..2]` stay strictly in `.eval()`.
- Tripwire helpers `assert_stage_a_modes(model)` and `assert_stage_b_modes(model, unfreeze_stages=1)` verify `stem`, every frozen stage (including all nested `BatchNorm2d` submodules), active stages, `final_conv`, and `head`, raising `RuntimeError` on any violation.

- [ ] Module created at `src/models/fastvit.py` with comprehensive module docstring (architectural background, CPE native `256×128` rationale, BN freeze discipline, 2-stage training plan, mode contract) and `logging` output (no `print()`, no emojis)
- [ ] Class `FastViTThermal` and factory `build_fastvit(...)` implemented using `timm` backbone (`num_classes=0`) and `Dropout -> Linear(embed_dim, num_classes)` head
- [ ] Optional config-driven padding (`pad_left`, `pad_right`, `pad_top`, `pad_bottom`, defaulting to `0`) and defensive 1→3 channel expansion implemented in `forward()`
- [ ] `freeze_backbone(model)` and `unfreeze_stage_b(model, unfreeze_stages=1)` implemented with strict gradient + `BatchNorm2d` `.eval()`/`.train()` separation
- [ ] `assert_stage_a_modes(model)` and `assert_stage_b_modes(model, unfreeze_stages=1)` tripwire guards implemented (checking `stem`, frozen stages, active stages, `final_conv`, and `head`)
- [ ] `if __name__ == "__main__"` self-verification block tests instantiation (`pretrained=False`), 1ch & 3ch `[4, C, 256, 128]` forward passes, Stage A/B gradient boundaries, frozen BN running-stat immutability, and tripwire checks cleanly
