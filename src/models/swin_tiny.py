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
  - Channel broadcast and classification head:
    Defensively expands [B, 1, H, W] inputs to 3 channels (matching pretrained
    patch projection weights) alongside native [B, 3, H, W] inputs, then maps
    the 768-dim backbone representation through Dropout(dropout) -> Linear(768, C).

Two-stage transfer learning plan:
  - Stage A (8 epochs, AdamW lr=1e-3, weight_decay=1e-4, CosineAnnealingLR):
    freeze_backbone(model) freezes all backbone parameters in .eval() mode and
    trains only model.head in .train() mode.
  - Stage B (45 epochs, AdamW lr=1e-4, weight_decay=1e-2, max_grad_norm=1.0,
    CosineAnnealingLR): unfreeze_stage_b(model, unfreeze_stages=1) keeps
    patch_embed and layers[0..2] frozen in .eval() mode while unfreezing
    layers[3] (~15.37M params: PatchMerging + 2 attention blocks), backbone.norm,
    and model.head in .train() mode. Keeping frozen early stages in .eval() is
    functionally critical because timm's Swin-Tiny enables DropPath stochastic
    depth (ramping up to drop_prob=0.100) by default.

CRITICAL TRAINING LOOP MODE CONTRACT (NON-NEGOTIABLE):
  Do NOT call model.train() anywhere in the training loop. PyTorch's model.train()
  recursively sets training=True on all submodules, silently overriding the
  selective .eval() freeze on patch_embed and layers[0..2] and reactivating
  stochastic depth on frozen weights with no error or warning.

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
          unfreeze_stage_b(model, unfreeze_stages=unfreeze_stages)
          assert_stage_b_modes(model, unfreeze_stages=unfreeze_stages)
          ...
"""

import logging
from typing import Tuple, cast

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


def _validate_padding_pair(pad_pair: Tuple[int, int], axis_name: str) -> Tuple[int, int]:
    """Validate and unpack a 2-tuple of non-negative padding values."""
    if len(pad_pair) != 2:
        raise ValueError(f'{axis_name} must be a 2-tuple of ints, got {pad_pair!r}')
    first_pad, second_pad = int(pad_pair[0]), int(pad_pair[1])
    if first_pad < 0 or second_pad < 0:
        raise ValueError(f'{axis_name} values must be >= 0, got {pad_pair!r}')
    return first_pad, second_pad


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
    ) -> None:
        """Initialize SwinTinyThermal with explicit config-driven parameters.

        Args:
            model_name: timm model identifier for the Swin backbone.
            num_classes: Number of Severity Grade classes.
            pretrained: Whether to load pretrained ImageNet weights.
            dropout: Dropout probability before the linear classifier.
            pad_width: (pad_left, pad_right) horizontal zero-padding in pixels.
            pad_height: (pad_top, pad_bottom) vertical zero-padding in pixels.
        """
        super().__init__()
        if num_classes < 1:
            raise ValueError(f'num_classes must be >= 1, got {num_classes}')
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f'dropout must be in [0.0, 1.0), got {dropout}')

        self.model_name = model_name
        self.num_classes = num_classes
        self.pad_left, self.pad_right = _validate_padding_pair(pad_width, 'pad_width')
        self.pad_top, self.pad_bottom = _validate_padding_pair(pad_height, 'pad_height')

        self.backbone: SwinTransformer = cast(
            SwinTransformer,
            timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=0,
            ),
        )
        embed_dim = self.backbone.num_features

        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(embed_dim, num_classes),
        )

        total_params = sum(param.numel() for param in self.parameters())
        trainable_params = sum(param.numel() for param in self.parameters() if param.requires_grad)
        logging.info(
            'SwinTinyThermal initialized (model=%s, pretrained=%s, num_classes=%d, '
            'pad_width=%s, pad_height=%s). Total params: %d, Trainable: %d',
            model_name,
            pretrained,
            num_classes,
            (self.pad_left, self.pad_right),
            (self.pad_top, self.pad_bottom),
            total_params,
            trainable_params,
        )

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

        features = self.backbone(thermogram)
        logits = self.head(features)
        return logits


def _validate_unfreeze_stages(model: SwinTinyThermal, unfreeze_stages: int) -> int:
    """Validate unfreeze_stages against backbone stage count and return total stages."""
    total_stages = len(model.backbone.layers)
    if not 1 <= unfreeze_stages <= total_stages:
        raise ValueError(
            f'unfreeze_stages must be between 1 and {total_stages}, got {unfreeze_stages}'
        )
    return total_stages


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
    for param in model.backbone.parameters():
        param.requires_grad = False
    model.backbone.eval()

    for param in model.head.parameters():
        param.requires_grad = True
    model.head.train()

    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    logging.info('Stage A: Backbone frozen in eval() mode. Trainable parameters: %d', trainable)


def unfreeze_stage_b(model: SwinTinyThermal, unfreeze_stages: int = 1) -> None:
    """Stage B: keep early stages frozen in eval(); unfreeze top stages, norm, and head."""
    total_stages = _validate_unfreeze_stages(model, unfreeze_stages)
    start_stage = total_stages - unfreeze_stages

    for param in model.backbone.parameters():
        param.requires_grad = False
    model.backbone.eval()

    for i in range(start_stage, total_stages):
        stage = model.backbone.layers[i]
        for param in stage.parameters():
            param.requires_grad = True
        stage.train()

    if hasattr(model.backbone, 'norm') and isinstance(model.backbone.norm, nn.Module):
        for param in model.backbone.norm.parameters():
            param.requires_grad = True
        model.backbone.norm.train()

    for param in model.head.parameters():
        param.requires_grad = True
    model.head.train()

    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    logging.info(
        'Stage B: Unfroze top %d stage(s) (layers[%d..%d]), norm, and head. '
        'Trainable parameters: %d',
        unfreeze_stages,
        start_stage,
        total_stages - 1,
        trainable,
    )


def assert_stage_a_modes(model: SwinTinyThermal) -> None:
    """Tripwire: raise RuntimeError if Stage A eval/train mode invariants are violated."""
    _assert_subtree_mode(model.backbone, 'model.backbone', False, 'Stage A')
    _assert_subtree_mode(model.head, 'model.head', True, 'Stage A')


def assert_stage_b_modes(model: SwinTinyThermal, unfreeze_stages: int = 1) -> None:
    """Tripwire: raise RuntimeError if Stage B eval/train mode invariants are violated."""
    total_stages = _validate_unfreeze_stages(model, unfreeze_stages)
    start_stage = total_stages - unfreeze_stages

    _assert_subtree_mode(
        model.backbone.patch_embed,
        'model.backbone.patch_embed',
        False,
        'Stage B',
    )
    for i in range(start_stage):
        _assert_subtree_mode(
            model.backbone.layers[i],
            f'model.backbone.layers[{i}]',
            False,
            'Stage B',
        )

    for i in range(start_stage, total_stages):
        _assert_subtree_mode(
            model.backbone.layers[i],
            f'model.backbone.layers[{i}]',
            True,
            'Stage B',
        )

    if hasattr(model.backbone, 'norm') and isinstance(model.backbone.norm, nn.Module):
        _assert_subtree_mode(model.backbone.norm, 'model.backbone.norm', True, 'Stage B')

    _assert_subtree_mode(model.head, 'model.head', True, 'Stage B')


def build_swin_tiny(
    model_name: str = 'swin_tiny_patch4_window7_224.ms_in1k',
    num_classes: int = 3,
    pretrained: bool = True,
    dropout: float = 0.3,
    pad_width: Tuple[int, int] = (56, 56),
    pad_height: Tuple[int, int] = (0, 0),
) -> SwinTinyThermal:
    """Factory helper to build a configured SwinTinyThermal instance."""
    return SwinTinyThermal(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=dropout,
        pad_width=pad_width,
        pad_height=pad_height,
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
