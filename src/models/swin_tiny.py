"""Swin-Tiny model architecture and transfer learning helpers for Phase 2.

Implements SwinTinyThermal, wrapping timm's swin_tiny_patch4_window7_224.ms_in1k
for 3-class plantar thermogram Severity Grade classification (Healthy,
Low_Severity, High_Severity).

Architectural background:
  - Hierarchical shifted-window self-attention: unlike isotropic ViT-Tiny
    (constant 14x14 tokens across all 12 layers), Swin-Tiny builds multi-scale
    feature maps via PatchMerging (2x spatial downsampling, 2x channel doubling)
    across 4 stages (layers[0..3]):
      * patch_embed: 4x4 Conv2d stride 4 -> 56x56 tokens (C=96)
      * Stage 0 (layers[0]): 2 blocks (W-MSA + SW-MSA, 7x7 window), 56x56x96
      * Stage 1 (layers[1]): PatchMerging + 2 blocks (W-MSA + SW-MSA), 28x28x192
      * Stage 2 (layers[2]): PatchMerging + 6 blocks (3x W-MSA/SW-MSA), 14x14x384
      * Stage 3 (layers[3]): PatchMerging + 2 blocks (7x7 single window), 7x7x768
      * norm + global pool: LayerNorm(768) -> pooled 768-dim embedding
    This local-to-global hierarchy captures fine angiosome temperature gradients
    in early stages and cross-angiosome asymmetry in deep stages.
  - Patch and window geometry (symmetric padding rationale):
    Plantar thermogram tensors arrive at [B, C, 224, 112] (canonical 2:1 sole
    aspect ratio with background pinned to 0.0). Because swin_tiny_patch4_window7_224
    strictly requires 224x224 inputs (patch_size=4, window_size=7), symmetric
    horizontal zero-padding (pad_left=56, pad_right=56, pad_top=0, pad_bottom=0)
    expands width 112 -> 224 without distorting anatomical geometry or nonzero
    temperatures. Since 56 = 14 * 4 and 112 = 28 * 4, patch columns align cleanly
    with zero mixed-boundary patches (14 zero columns, 28 plantar columns, 14 zero
    columns). Moreover, 56 = 2 * 28 = 2 * (7 * 4), so even Stage-0 non-shifted
    7x7 windows partition cleanly (2 pad windows | 4 plantar windows | 2 pad windows).
  - Channel broadcast, pooling, and classification head:
    Defensively expands [B, 1, H, W] inputs to 3 channels (matching pretrained
    patch projection weights) alongside native [B, 3, H, W] inputs. Supports
    Run 0 pooling ('gap' -> 768-dim) + linear head (Dropout -> Linear(768, C))
    as well as Swin 2.1 foreground-masked ConcatPool ('masked_concat': masked
    GAP + masked GMP over foreground Stage 3 tokens -> 1536-dim, with safe
    unmasked fallback for all-zero inputs) and a 2-layer LayerNorm bottleneck
    head ('bottleneck': Dropout -> Linear -> LayerNorm -> GELU -> Dropout ->
    Linear).

Two-stage transfer learning plan:
  - Stage A (8 epochs, AdamW lr=1e-3, weight_decay=1e-4, CosineAnnealingLR):
    freeze_backbone(model) freezes all backbone parameters in .eval() mode and
    trains only model.head in .train() mode.
  - Stage B (45 epochs, CosineAnnealingLR, max_grad_norm=1.0):
    * Run 0 (unfreeze_stages=1, unfreeze_top_blocks=None): keeps patch_embed
      and layers[0..2] frozen in .eval() mode while unfreezing layers[3]
      (~15.37M params: PatchMerging + 2 attention blocks), backbone.norm, and
      model.head in .train() mode.
    * Swin 2.1 (unfreeze_stages=1, unfreeze_top_blocks=1): unfreezes only the
      final global 7x7 block layers[3].blocks[-1] (~7.09M backbone params),
      backbone.norm, and model.head in .train() mode while keeping patch_embed,
      layers[0..2], layers[3].downsample, and layers[3].blocks[0] frozen in
      .eval() mode. Keeping frozen modules in .eval() is critical because
      timm's Swin-Tiny enables DropPath stochastic depth (up to 0.1 or 0.2).

CRITICAL TRAINING LOOP MODE CONTRACT (NON-NEGOTIABLE):
  Do NOT call model.train() anywhere in the training loop. PyTorch's model.train()
  recursively sets training=True on all submodules, silently overriding the
  selective .eval() freeze on early stages/blocks and reactivating stochastic
  depth on frozen weights with no error or warning.

  Required epoch pattern (if validation sets model.eval(), re-apply the stage
  helper — e.g. via a training-script restore_stage_modes() wrapper — at the
  top of every epoch rather than calling model.train()):

      # Stage A:
      for epoch in range(stage_a_epochs):
          freeze_backbone(model)
          assert_stage_a_modes(model)
          ...

      # Stage B:
      for epoch in range(stage_b_epochs):
          unfreeze_stage_b(model, unfreeze_stages=unfreeze_stages,
                           unfreeze_top_blocks=unfreeze_top_blocks)
          assert_stage_b_modes(model, unfreeze_stages=unfreeze_stages,
                               unfreeze_top_blocks=unfreeze_top_blocks)
          ...
"""

import logging
from typing import Any, Tuple, cast

import timm
from timm.models.swin_transformer import SwinTransformer
import torch
import torch.nn as nn
import torch.nn.functional as F

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    datefmt='%H:%M:%S',
)

VALID_POOL_TYPES = ('gap', 'masked_concat')
VALID_HEAD_TYPES = ('linear', 'bottleneck')


def _validate_padding_pair(pad_pair: Tuple[int, int], axis_name: str) -> Tuple[int, int]:
    """Validate and unpack a 2-tuple of non-negative padding values."""
    if len(pad_pair) != 2:
        raise ValueError(f'{axis_name} must be a 2-tuple of ints, got {pad_pair!r}')
    first_pad, second_pad = int(pad_pair[0]), int(pad_pair[1])
    if first_pad < 0 or second_pad < 0:
        raise ValueError(f'{axis_name} values must be >= 0, got {pad_pair!r}')
    return first_pad, second_pad


def _validate_probability(value: float, name: str) -> float:
    """Validate a probability value in the half-open interval [0.0, 1.0)."""
    if not 0.0 <= value < 1.0:
        raise ValueError(f'{name} must be in [0.0, 1.0), got {value}')
    return float(value)


def _build_classification_head(
    pool_dim: int,
    num_classes: int,
    head_type: str,
    dropout: float,
    head_bottleneck_dim: int | None,
    head_dropout_1: float | None,
    head_dropout_2: float | None,
) -> nn.Sequential:
    """Construct either the Run 0 linear head or the 2-layer LayerNorm bottleneck head."""
    if head_type == 'linear':
        return nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(pool_dim, num_classes),
        )
    if head_type == 'bottleneck':
        if head_bottleneck_dim is None or head_dropout_1 is None or head_dropout_2 is None:
            raise ValueError(
                "head_type='bottleneck' requires explicit head_bottleneck_dim, "
                'head_dropout_1, and head_dropout_2.'
            )
        if head_bottleneck_dim < 1:
            raise ValueError(f'head_bottleneck_dim must be >= 1, got {head_bottleneck_dim}')
        drop1 = _validate_probability(head_dropout_1, 'head_dropout_1')
        drop2 = _validate_probability(head_dropout_2, 'head_dropout_2')
        return nn.Sequential(
            nn.Dropout(p=drop1),
            nn.Linear(pool_dim, head_bottleneck_dim),
            nn.LayerNorm(head_bottleneck_dim),
            nn.GELU(),
            nn.Dropout(p=drop2),
            nn.Linear(head_bottleneck_dim, num_classes),
        )
    raise ValueError(f'Unsupported head_type {head_type!r}. Expected one of {VALID_HEAD_TYPES}.')


class SwinTinyThermal(nn.Module):
    """Swin-Tiny hierarchical vision transformer adapted for plantar thermograms."""

    def __init__(
        self,
        model_name: str = 'swin_tiny_patch4_window7_224.ms_in1k',
        num_classes: int = 3,
        pretrained: bool = True,
        dropout: float = 0.3,
        pad_width: Tuple[int, int] = (56, 56),
        pad_height: Tuple[int, int] = (0, 0),
        pool_type: str = 'gap',
        head_type: str = 'linear',
        head_bottleneck_dim: int | None = None,
        head_dropout_1: float | None = None,
        head_dropout_2: float | None = None,
        drop_path_rate: float | None = None,
    ) -> None:
        """Initialize SwinTinyThermal with explicit config-driven parameters.

        Args:
            model_name: timm model identifier for the Swin backbone.
            num_classes: Number of Severity Grade classes.
            pretrained: Whether to load pretrained ImageNet weights.
            dropout: Dropout probability before the linear classifier.
            pad_width: (pad_left, pad_right) horizontal zero-padding in pixels.
            pad_height: (pad_top, pad_bottom) vertical zero-padding in pixels.
            pool_type: Feature pooling mode ('gap' or 'masked_concat').
            head_type: Classifier head architecture ('linear' or 'bottleneck').
            head_bottleneck_dim: Hidden width for bottleneck head (required when head_type='bottleneck').
            head_dropout_1: First dropout rate for bottleneck head (required when head_type='bottleneck').
            head_dropout_2: Second dropout rate for bottleneck head (required when head_type='bottleneck').
            drop_path_rate: Optional stochastic depth rate forwarded to timm.create_model.
        """
        super().__init__()
        if num_classes < 1:
            raise ValueError(f'num_classes must be >= 1, got {num_classes}')
        _validate_probability(dropout, 'dropout')
        if pool_type not in VALID_POOL_TYPES:
            raise ValueError(f'Unsupported pool_type {pool_type!r}. Expected one of {VALID_POOL_TYPES}.')
        if head_type not in VALID_HEAD_TYPES:
            raise ValueError(f'Unsupported head_type {head_type!r}. Expected one of {VALID_HEAD_TYPES}.')
        if drop_path_rate is not None:
            _validate_probability(drop_path_rate, 'drop_path_rate')

        self.model_name = model_name
        self.num_classes = num_classes
        self.pad_left, self.pad_right = _validate_padding_pair(pad_width, 'pad_width')
        self.pad_top, self.pad_bottom = _validate_padding_pair(pad_height, 'pad_height')
        self.pool_type = pool_type
        self.head_type = head_type
        self.drop_path_rate = drop_path_rate

        create_kwargs: dict[str, Any] = {
            'pretrained': pretrained,
            'num_classes': 0,
        }
        if drop_path_rate is not None:
            create_kwargs['drop_path_rate'] = drop_path_rate

        self.backbone: SwinTransformer = cast(
            SwinTransformer,
            timm.create_model(model_name, **create_kwargs),
        )
        embed_dim = self.backbone.num_features
        pool_dim = 2 * embed_dim if pool_type == 'masked_concat' else embed_dim

        self.head = _build_classification_head(
            pool_dim=pool_dim,
            num_classes=num_classes,
            head_type=head_type,
            dropout=dropout,
            head_bottleneck_dim=head_bottleneck_dim,
            head_dropout_1=head_dropout_1,
            head_dropout_2=head_dropout_2,
        )

        total_params = sum(param.numel() for param in self.parameters())
        trainable_params = sum(param.numel() for param in self.parameters() if param.requires_grad)
        logging.info(
            'SwinTinyThermal initialized (model=%s, pretrained=%s, num_classes=%d, '
            'pool_type=%s, head_type=%s, drop_path_rate=%s, pad_width=%s, pad_height=%s). '
            'Total params: %d, Trainable: %d',
            model_name,
            pretrained,
            num_classes,
            pool_type,
            head_type,
            drop_path_rate,
            (self.pad_left, self.pad_right),
            (self.pad_top, self.pad_bottom),
            total_params,
            trainable_params,
        )

    def _forward_masked_concat(self, padded: torch.Tensor) -> torch.Tensor:
        """Pool Stage 3 NHWC features via foreground-masked GAP and GMP concatenation."""
        fg_mask = (padded.abs().amax(dim=1, keepdim=True) > 0.0).float()
        feat = self.backbone.forward_features(padded)
        if feat.ndim != 4 or feat.shape[-1] != self.backbone.num_features:
            raise RuntimeError(
                'Expected NHWC Stage 3 features [B, H_f, W_f, '
                f'{self.backbone.num_features}], got {tuple(feat.shape)}.'
            )

        _, height_f, width_f, _ = feat.shape
        mask_grid = F.adaptive_max_pool2d(fg_mask, (height_f, width_f))
        mask_bool = mask_grid.permute(0, 2, 3, 1) > 0.0
        has_foreground = mask_bool.any(dim=(1, 2), keepdim=True)
        effective_mask = torch.where(has_foreground, mask_bool, torch.ones_like(mask_bool))
        effective_float = effective_mask.to(dtype=feat.dtype)

        token_counts = effective_float.sum(dim=(1, 2)).clamp(min=1.0)
        masked_gap = (feat * effective_float).sum(dim=(1, 2)) / token_counts
        masked_gmp = feat.masked_fill(~effective_mask, float('-inf')).amax(dim=(1, 2))
        return torch.cat([masked_gap, masked_gmp], dim=1)

    def forward(self, thermogram: torch.Tensor) -> torch.Tensor:
        """Run forward pass on [B, 1, H, W] or [B, 3, H, W] plantar thermograms."""
        if thermogram.ndim != 4:
            raise ValueError(f'Expected 4D tensor [B, C, H, W], got {thermogram.ndim}D')

        channels = thermogram.shape[1]
        if channels == 1:
            thermogram = thermogram.repeat(1, 3, 1, 1)
        elif channels != 3:
            raise ValueError(f'Expected input with 1 or 3 channels, got {channels}')

        if self.pad_left > 0 or self.pad_right > 0 or self.pad_top > 0 or self.pad_bottom > 0:
            thermogram = F.pad(
                thermogram,
                (self.pad_left, self.pad_right, self.pad_top, self.pad_bottom),
                mode='constant',
                value=0.0,
            )

        if self.pool_type == 'masked_concat':
            features = self._forward_masked_concat(thermogram)
        else:
            features = self.backbone(thermogram)
        logits = self.head(features)
        return logits


def _partition_stage_b_modules(
    model: SwinTinyThermal,
    unfreeze_stages: int,
    unfreeze_top_blocks: int | None,
) -> tuple[list[tuple[str, nn.Module]], list[tuple[str, nn.Module]], str]:
    """Validate Stage B unfreeze arguments and return (frozen, active, log_summary)."""
    total_stages = len(model.backbone.layers)
    if not 1 <= unfreeze_stages <= total_stages:
        raise ValueError(
            f'unfreeze_stages must be between 1 and {total_stages}, got {unfreeze_stages}'
        )

    frozen: list[tuple[str, nn.Module]] = [
        ('model.backbone.patch_embed', model.backbone.patch_embed),
    ]
    active: list[tuple[str, nn.Module]] = []

    if unfreeze_top_blocks is not None:
        if unfreeze_stages != 1:
            raise ValueError(
                f'unfreeze_top_blocks is only supported when unfreeze_stages=1, got {unfreeze_stages}'
            )
        last_idx = total_stages - 1
        last_stage = model.backbone.layers[last_idx]
        total_blocks = len(last_stage.blocks)
        if not 1 <= unfreeze_top_blocks <= total_blocks:
            raise ValueError(
                f'unfreeze_top_blocks must be between 1 and {total_blocks}, got {unfreeze_top_blocks}'
            )
        for stage_idx in range(last_idx):
            frozen.append((f'model.backbone.layers[{stage_idx}]', model.backbone.layers[stage_idx]))
        if hasattr(last_stage, 'downsample') and isinstance(last_stage.downsample, nn.Module):
            frozen.append((f'model.backbone.layers[{last_idx}].downsample', last_stage.downsample))
        start_block = total_blocks - unfreeze_top_blocks
        for block_idx in range(start_block):
            frozen.append(
                (f'model.backbone.layers[{last_idx}].blocks[{block_idx}]', last_stage.blocks[block_idx])
            )
        for block_idx in range(start_block, total_blocks):
            active.append(
                (f'model.backbone.layers[{last_idx}].blocks[{block_idx}]', last_stage.blocks[block_idx])
            )
        summary = f'layers[{last_idx}].blocks[{start_block}..{total_blocks - 1}]'
    else:
        start_stage = total_stages - unfreeze_stages
        for stage_idx in range(start_stage):
            frozen.append((f'model.backbone.layers[{stage_idx}]', model.backbone.layers[stage_idx]))
        for stage_idx in range(start_stage, total_stages):
            active.append((f'model.backbone.layers[{stage_idx}]', model.backbone.layers[stage_idx]))
        summary = f'top {unfreeze_stages} stage(s) (layers[{start_stage}..{total_stages - 1}])'

    if hasattr(model.backbone, 'norm') and isinstance(model.backbone.norm, nn.Module):
        active.append(('model.backbone.norm', model.backbone.norm))
    active.append(('model.head', model.head))
    return frozen, active, summary


def _set_module_state(module: nn.Module, trainable: bool) -> None:
    """Set parameter gradients and train/eval mode uniformly on a module subtree."""
    for param in module.parameters():
        param.requires_grad = trainable
    module.train(trainable)


def _assert_subtree_mode(
    root_module: nn.Module,
    root_label: str,
    expected_training: bool,
    stage_label: str,
) -> None:
    """Raise RuntimeError if root_module or any submodule violates expected_training."""
    expected_name = 'train()' if expected_training else 'eval()'
    actual_name = 'eval()' if expected_training else 'train()'
    for module_name, module in root_module.named_modules():
        if module.training != expected_training:
            target_label = f'{root_label}.{module_name}' if module_name else root_label
            raise RuntimeError(
                f'{stage_label} mode violation: {target_label} is in {actual_name} mode '
                f'(expected {expected_name}). Do not call model.train() directly in the '
                'training loop — use freeze_backbone() / unfreeze_stage_b() exclusively.'
            )


def freeze_backbone(model: SwinTinyThermal) -> None:
    """Stage A: freeze all backbone weights in eval() mode and train head only."""
    _set_module_state(model.backbone, trainable=False)
    _set_module_state(model.head, trainable=True)

    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    logging.info('Stage A: Backbone frozen in eval() mode. Trainable parameters: %d', trainable)


def unfreeze_stage_b(
    model: SwinTinyThermal,
    unfreeze_stages: int = 1,
    unfreeze_top_blocks: int | None = None,
) -> None:
    """Stage B: keep early modules frozen in eval(); unfreeze top stages/blocks, norm, and head."""
    _, active_subtrees, summary = _partition_stage_b_modules(
        model, unfreeze_stages, unfreeze_top_blocks
    )
    _set_module_state(model.backbone, trainable=False)
    for _, module in active_subtrees:
        _set_module_state(module, trainable=True)

    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    logging.info('Stage B: Unfroze %s, norm, and head. Trainable parameters: %d', summary, trainable)


def assert_stage_a_modes(model: SwinTinyThermal) -> None:
    """Tripwire: raise RuntimeError if Stage A eval/train mode invariants are violated."""
    _assert_subtree_mode(model.backbone, 'model.backbone', False, 'Stage A')
    _assert_subtree_mode(model.head, 'model.head', True, 'Stage A')


def assert_stage_b_modes(
    model: SwinTinyThermal,
    unfreeze_stages: int = 1,
    unfreeze_top_blocks: int | None = None,
) -> None:
    """Tripwire: raise RuntimeError if Stage B eval/train mode invariants are violated."""
    frozen_subtrees, active_subtrees, _ = _partition_stage_b_modules(
        model, unfreeze_stages, unfreeze_top_blocks
    )
    for label, module in frozen_subtrees:
        _assert_subtree_mode(module, label, False, 'Stage B')
    for label, module in active_subtrees:
        _assert_subtree_mode(module, label, True, 'Stage B')


def build_swin_tiny(
    model_name: str = 'swin_tiny_patch4_window7_224.ms_in1k',
    num_classes: int = 3,
    pretrained: bool = True,
    dropout: float = 0.3,
    pad_width: Tuple[int, int] = (56, 56),
    pad_height: Tuple[int, int] = (0, 0),
    pool_type: str = 'gap',
    head_type: str = 'linear',
    head_bottleneck_dim: int | None = None,
    head_dropout_1: float | None = None,
    head_dropout_2: float | None = None,
    drop_path_rate: float | None = None,
) -> SwinTinyThermal:
    """Factory helper to build a configured SwinTinyThermal instance."""
    return SwinTinyThermal(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=dropout,
        pad_width=pad_width,
        pad_height=pad_height,
        pool_type=pool_type,
        head_type=head_type,
        head_bottleneck_dim=head_bottleneck_dim,
        head_dropout_1=head_dropout_1,
        head_dropout_2=head_dropout_2,
        drop_path_rate=drop_path_rate,
    )


def _run_self_verification() -> None:
    """Execute standalone instantiation, forward, gradient, and tripwire verification."""
    logging.info('--- Running SwinTinyThermal Self-Verification ---')

    model = build_swin_tiny(
        model_name='swin_tiny_patch4_window7_224.ms_in1k',
        num_classes=3,
        pretrained=False,
        dropout=0.3,
        pad_width=(56, 56),
        pad_height=(0, 0),
    )
    assert isinstance(model, SwinTinyThermal)

    thermogram_1ch = torch.randn(4, 1, 224, 112)
    out_1ch = model(thermogram_1ch)
    assert out_1ch.shape == (4, 3), f'Expected shape (4, 3), got {out_1ch.shape}'
    assert torch.isfinite(out_1ch).all(), '1-channel output contains NaN or Inf'

    thermogram_3ch = torch.randn(4, 3, 224, 112)
    out_3ch = model(thermogram_3ch)
    assert out_3ch.shape == (4, 3), f'Expected shape (4, 3), got {out_3ch.shape}'
    assert torch.isfinite(out_3ch).all(), '3-channel output contains NaN or Inf'

    # Stage A boundary and tripwire check
    freeze_backbone(model)
    assert_stage_a_modes(model)
    model.zero_grad()
    model(thermogram_1ch).sum().backward()
    for param_name, param in model.backbone.named_parameters():
        assert param.grad is None, f'Stage A leaked gradient to backbone.{param_name}'
    for param_name, param in model.head.named_parameters():
        assert param.grad is not None, f'Stage A missing gradient on head.{param_name}'

    model.train()
    try:
        assert_stage_a_modes(model)
        raise AssertionError('Expected RuntimeError for Stage A model.train() tripwire')
    except RuntimeError:
        pass

    # Stage B boundary and tripwire check
    model.zero_grad()
    unfreeze_stage_b(model, unfreeze_stages=1)
    assert_stage_b_modes(model, unfreeze_stages=1)
    model(thermogram_3ch).sum().backward()
    for param_name, param in model.backbone.patch_embed.named_parameters():
        assert param.grad is None, f'Stage B leaked gradient to patch_embed.{param_name}'
    for i in range(3):
        for param_name, param in model.backbone.layers[i].named_parameters():
            assert param.grad is None, f'Stage B leaked gradient to layers[{i}].{param_name}'
    for param_name, param in model.backbone.layers[3].named_parameters():
        assert param.grad is not None, f'Stage B missing gradient on layers[3].{param_name}'
    for param_name, param in model.backbone.norm.named_parameters():
        assert param.grad is not None, f'Stage B missing gradient on norm.{param_name}'
    for param_name, param in model.head.named_parameters():
        assert param.grad is not None, f'Stage B missing gradient on head.{param_name}'

    model.train()
    try:
        assert_stage_b_modes(model, unfreeze_stages=1)
        raise AssertionError('Expected RuntimeError for Stage B model.train() tripwire')
    except RuntimeError:
        pass

    logging.info('All SwinTinyThermal self-verification checks passed!')


if __name__ == '__main__':
    _run_self_verification()
