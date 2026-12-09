# 09: Swin 2.1 Model Optimization — Foreground-Masked ConcatPool, Bottleneck Head & Top-Block Unfreeze

**What to build:** Extend `src/models/swin_tiny.py` (`SwinTinyThermal`, `build_swin_tiny`, `unfreeze_stage_b`, and `assert_stage_b_modes`) with config-driven Swin `2.1` architectural upgrades while preserving 100% backwards compatibility with Run 0 (`phase2_swin` checkpoints and unit tests). Specifically:
1. **Foreground-Masked `ConcatPool` (`pool_type='masked_concat'`):** Eliminates zero-padding / background feature dilution across Swin's `7×7` Stage 3 feature grid (`[B, 7, 7, 768]`) and adds peak hotspot max-pooling (`GAP + GMP → 1536`-dim) to address Run 0's `13/24` `High_Severity → Low_Severity` under-estimation errors.
2. **2-Layer `LayerNorm` Bottleneck Head (`head_type='bottleneck'`):** Replaces the single linear layer (`768 → 3`) with `Dropout(0.4) -> Linear(1536, 256) -> LayerNorm(256) -> GELU -> Dropout(0.3) -> Linear(256, 3)` (`~394K` params, batch-size agnostic).
3. **Config-Driven Stochastic Depth (`drop_path_rate`):** Forwards `drop_path_rate` (`0.2` in Swin `2.1`, default `0.1` for Run 0) to `timm.create_model(...)`.
4. **Block-Level Stage B Unfreezing (`unfreeze_top_blocks=1`):** Halves Stage B trainable backbone parameters (`15.37M → 7.09M`) by unfreezing only the final global `7×7` self-attention block (`layers[3].blocks[1]`, `shift_size=(0, 0)`) + `backbone.norm` + `head`, keeping `patch_embed`, `layers[0..2]`, `layers[3].downsample` (`PatchMerging`), and `layers[3].blocks[0]` strictly frozen in `.eval()` mode.

**Blocked by:** 08: Training Execution, Test Evaluation & Cross-Architecture Benchmark

**Type:** task

**Status:** done

**Design contract:**
- **Backwards compatibility (NON-NEGOTIABLE):** Default constructor/factory parameters (`pool_type='gap'`, `head_type='linear'`, `drop_path_rate=None` or `0.1`, `unfreeze_top_blocks=None`) must behave identically to Run 0 (`phase2_swin`) so existing `outputs/phase2_swin/checkpoints/*.pth` load without state-dict mismatches and all existing `tests/test_swin_tiny.py` & `tests/test_phase2_swin.py` tests continue passing unchanged.
- **Foreground-masked `ConcatPool` (`pool_type='masked_concat'`):**
  - After channel validation and `(56, 56, 0, 0)` zero-padding to `[B, 3, 224, 224]`, derive the binary foreground mask `fg_mask = (padded.abs().amax(dim=1, keepdim=True) > 0.0).float()` (`[B, 1, 224, 224]`).
  - Run `feat = self.backbone.forward_features(padded)` (`[B, H_f, W_f, C]`, i.e., `[B, 7, 7, 768]` in `timm` NHWC layout; note `backbone.forward_features` already applies `backbone.norm`).
  - Downsample `fg_mask` to `(H_f, W_f)` via `F.adaptive_max_pool2d(fg_mask, (H_f, W_f))` so any Stage 3 token overlapping at least one foreground foot pixel receives `mask = 1.0` and pure padding/background tokens receive `mask = 0.0`.
  - Compute masked `GAP` over foreground tokens (`(feat * mask_nhwc).sum(dim=(1, 2)) / mask_nhwc.sum(dim=(1, 2)).clamp(min=1.0)`) and masked `GMP` over foreground tokens (`feat.masked_fill(~mask_bool, -inf).amax(dim=(1, 2))`). If a sample has zero foreground pixels (e.g., synthetic all-zero unit-test tensor), safely fall back to unmasked `GAP` / `GMP` over all `H_f × W_f` tokens so outputs are always finite (never `-inf` or `NaN`).
  - Concatenate `[masked_gap, masked_gmp]` along `dim=1` → `[B, 2 * embed_dim]` (`[B, 1536]`).
  - When `pool_type='gap'`, retain `features = self.backbone(padded)` (`[B, 768]`) so Run 0 execution path and state-dict keys remain untouched.
- **Classification head (`head_type='linear' | 'bottleneck'`):**
  - `'linear'`: `nn.Sequential(nn.Dropout(p=dropout), nn.Linear(pool_dim, num_classes))` (matches Run 0).
  - `'bottleneck'`: `nn.Sequential(nn.Dropout(p=head_dropout_1), nn.Linear(pool_dim, head_bottleneck_dim), nn.LayerNorm(head_bottleneck_dim), nn.GELU(), nn.Dropout(p=head_dropout_2), nn.Linear(head_bottleneck_dim, num_classes))`. All dimensions/dropouts passed explicitly from caller config (no hidden hardcoded overrides).
- **Block-level Stage B unfreeze & tripwire (`unfreeze_top_blocks`):**
  - Extend `unfreeze_stage_b(model, unfreeze_stages=1, unfreeze_top_blocks=None)` and `assert_stage_b_modes(model, unfreeze_stages=1, unfreeze_top_blocks=None)`.
  - When `unfreeze_top_blocks is not None` (validated `1 <= unfreeze_top_blocks <= len(model.backbone.layers[-1].blocks)`):
    - Freeze entire `model.backbone` (`requires_grad=False`, `.eval()`).
    - Unfreeze only the last `unfreeze_top_blocks` block(s) of `model.backbone.layers[-1].blocks` (`requires_grad=True`, `.train()`), keeping `model.backbone.layers[-1].downsample` (`PatchMerging`) and earlier blocks in `layers[-1].blocks` strictly frozen (`requires_grad=False`, `.eval()`).
    - Unfreeze `model.backbone.norm` and `model.head` (`requires_grad=True`, `.train()`).
  - `assert_stage_b_modes` must verify every frozen subtree (`patch_embed`, `layers[0..2]`, `layers[3].downsample`, `layers[3].blocks[0]`) is strictly in `.eval()` mode and every active subtree (`layers[3].blocks[1]`, `backbone.norm`, `model.head`) is strictly in `.train()` mode, raising `RuntimeError` on any violation (including after an accidental `model.train()`).

- [x] `SwinTinyThermal` and `build_swin_tiny` updated in `src/models/swin_tiny.py` with config-driven `pool_type` (`'gap' | 'masked_concat'`), `head_type` (`'linear' | 'bottleneck'`), `head_bottleneck_dim`, `head_dropout_1`, `head_dropout_2`, and `drop_path_rate`
- [x] Foreground-masked `ConcatPool` (`GAP + GMP → 1536`) implemented with finite fallback on all-zero synthetic inputs and verified immune to `(56, 56)` zero-padding dilution
- [x] `unfreeze_stage_b` and `assert_stage_b_modes` extended with `unfreeze_top_blocks` support (`unfreeze_top_blocks=1` unfreezes only `layers[3].blocks[1]` + `norm` + `head`, keeping `layers[3].downsample` and `layers[3].blocks[0]` frozen in `.eval()`)
- [x] Existing Run 0 (`pool_type='gap'`, `head_type='linear'`, `unfreeze_stages=1`) behavior and state-dict keys preserved identically
- [x] Unit tests in `tests/test_swin_tiny.py` extended to cover `masked_concat` pooling (including zero-pad invariance and all-zero tensor safety), `bottleneck` head shapes, `drop_path_rate=0.2`, `unfreeze_top_blocks=1` gradient/mode boundaries, and tripwire `RuntimeError` checks
