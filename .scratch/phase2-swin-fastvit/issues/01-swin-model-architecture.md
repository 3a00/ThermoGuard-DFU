# 01: Swin-Tiny Thermal Model Architecture

**What to build:** A standalone PyTorch model module at `src/models/swin_tiny.py` wrapping `timm`'s `swin_tiny_patch4_window7_224.ms_in1k` for 3-class plantar thermogram Severity Grade classification (`Healthy`, `Low_Severity`, `High_Severity`). The module docstring must include full architectural background (hierarchical shifted-window self-attention, patch/window geometry, why symmetric `(56, 56)` padding aligns to `patch=4` and `7×7` windows), the complete two-stage transfer learning plan, and the non-negotiable training loop mode contract.

**Blocked by:** None (can start immediately)

**Type:** task

**Status:** ready-for-agent

**Design contract:**
- Constructor reads all architecture/input parameters explicitly (no hidden hardcoded defaults overriding caller config): `model_name`, `num_classes`, `pretrained`, `dropout`, `pad_width=(pad_left, pad_right)`, `pad_height=(pad_top, pad_bottom)`.
- `forward()` defensively accepts `[B, 1, H, W]` (broadcasts 1→3 channels) or `[B, 3, H, W]` (raises `ValueError` otherwise), applies zero-padding (`mode='constant', value=0.0`) from config (`(56, 56, 0, 0)` yielding `[B, 3, 224, 224]`), runs `self.backbone` (`num_classes=0` → 768-dim pooled embedding), and outputs `[B, num_classes]` logits via `Dropout(dropout) -> Linear(embed_dim, num_classes)`.
- Stage A helper `freeze_backbone(model)`: freezes all `model.backbone` params (`requires_grad=False`) in `.eval()` mode; sets `model.head` trainable in `.train()` mode.
- Stage B helper `unfreeze_stage_b(model, unfreeze_stages=1)`: freezes full backbone in `.eval()`, then unfreezes the top `unfreeze_stages` stages of `model.backbone.layers` (default `1` → `layers[3]`: `PatchMerging` + 2 W-MSA/SW-MSA blocks, 15.37M params), `model.backbone.norm`, and `model.head`, placing only those active modules in `.train()` mode.
- Tripwire helpers `assert_stage_a_modes(model)` and `assert_stage_b_modes(model, unfreeze_stages=1)` raise `RuntimeError` if any frozen module is in `.train()` mode (e.g. from an accidental `model.train()` call) or any active module is in `.eval()` mode.

- [ ] Module created at `src/models/swin_tiny.py` with comprehensive module docstring (architectural background, padding math, 2-stage training plan, mode contract) and `logging` output (no `print()`, no emojis)
- [ ] Class `SwinTinyThermal` and factory `build_swin_tiny(...)` implemented using `timm` backbone (`num_classes=0`) and `Dropout -> Linear(embed_dim, num_classes)` head
- [ ] Config-driven zero-padding (`pad_left`, `pad_right`, `pad_top`, `pad_bottom`) and defensive 1→3 channel expansion implemented in `forward()`
- [ ] `freeze_backbone(model)` and `unfreeze_stage_b(model, unfreeze_stages=1)` implemented with strict gradient + `.eval()`/`.train()` separation
- [ ] `assert_stage_a_modes(model)` and `assert_stage_b_modes(model, unfreeze_stages=1)` tripwire guards implemented
- [ ] `if __name__ == "__main__"` self-verification block tests instantiation (`pretrained=False`), 1ch & 3ch `[4, C, 224, 112]` forward passes, Stage A/B gradient boundaries, and tripwire checks cleanly
