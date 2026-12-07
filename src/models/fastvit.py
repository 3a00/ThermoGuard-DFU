"""FastViT-SA12 model architecture and transfer learning helpers for Phase 2.

Implements FastViTThermal, wrapping timm's fastvit_sa12.apple_in1k for 3-class
plantar thermogram Severity Grade classification (Healthy, Low_Severity,
High_Severity).

Architectural background:
  - Hybrid RepMixer + Self-Attention (why sa12 over t8/t12/s12):
    Smaller FastViT variants (fastvit_t8, fastvit_t12, fastvit_s12) are pure
    convolutional networks built solely from RepMixerBlock token mixers across
    all 4 stages with zero attention blocks. fastvit_sa12.apple_in1k (10.56M
    backbone parameters, 1024-dim pooled output) pairs efficient convolutional
    RepMixerBlock stages early with multi-head self-attention at the deepest
    stage, combining local angiosome texture extraction with global
    cross-angiosome temperature comparison:
      * stem: 3 MobileOneBlock layers (strides 2, 2, 1; total stride 4) -> 64x32x64
      * Stage 0 (stages[0]): 2 RepMixerBlock layers -> 64x32x64 (75,264 params)
      * Stage 1 (stages[1]): PatchEmbed (stride 2) + 2 RepMixerBlock -> 32x16x128 (306,432 params)
      * Stage 2 (stages[2]): PatchEmbed (stride 2) + 6 RepMixerBlock -> 16x8x256 (3,344,896 params)
      * Stage 3 (stages[3]): PatchEmbed (stride 2) + RepConditionalPosEnc (7x7 DWConv)
        + 2 AttentionBlock layers -> 8x4x512 (6,675,456 params; ~6.68M)
      * final_conv: MobileOneBlock + SEModule (512 -> 1024) -> 8x4x1024 (146,496 params; ~0.15M)
      * backbone.head: SelectAdaptivePool2d (GAP) -> 1024-dim embedding
  - Convolutional CPE and native 256x128 input rationale:
    Unlike ViT-Tiny (fixed 14x14 position embedding table) or Swin-Tiny (fixed
    224x224 shifted-window geometry), FastViT-SA12 uses convolutional
    RepConditionalPosEnc (7x7 depthwise convolution) inside Stage 3. As a
    result, it accepts native unpadded [B, C, 256, 128] plantar thermograms
    directly, preserving the canonical 2:1 foot sole aspect ratio and producing
    an exact stride-32 8x4 (32-token) Stage 3 attention grid with zero wasted
    padding tokens. Optional config-driven zero-padding (pad_width, pad_height,
    defaulting to (0, 0)) remains supported in forward() when non-zero.
  - Channel broadcast and classification head:
    Defensively accepts [B, 1, H, W] (broadcasting 1 -> 3 channels to match
    pretrained stem convolutions) or [B, 3, H, W], then maps the 1024-dim
    backbone embedding through Dropout(dropout) -> Linear(1024, num_classes).
  - BatchNorm2d freeze discipline (CRITICAL):
    FastViT contains 74 nn.BatchNorm2d / BatchNormAct2d submodules across stem
    (6), stages[0..2] (58), stages[3] (8), and final_conv (2). Setting
    param.requires_grad = False alone does NOT freeze BatchNorm2d running_mean
    and running_var: if a frozen stage remains in .train() mode, forward
    passes still overwrite pretrained ImageNet running statistics with small
    thermal-batch statistics. Frozen modules must stay strictly in .eval() mode,
    and Stage B training DataLoaders must set drop_last=True to prevent
    batch-size-1 BatchNorm2d crashes on active stages[3] and final_conv.

Two-stage transfer learning plan:
  - Stage A (8 epochs, AdamW lr=1e-3, weight_decay=1e-4, CosineAnnealingLR):
    freeze_backbone(model) freezes all model.backbone parameters in .eval() mode
    (preserving all 74 BatchNorm2d running stats) and trains only model.head in
    .train() mode.
  - Stage B (45 epochs, AdamW lr=1e-4, weight_decay=1e-2, max_grad_norm=1.0,
    CosineAnnealingLR): unfreeze_stage_b(model, unfreeze_stages=1) keeps stem
    and stages[0..2] frozen in .eval() mode (true BatchNorm2d freeze on all
    64 early BN layers) while unfreezing stages[3] (6.68M params), final_conv
    (0.15M params), and model.head in .train() mode.

CRITICAL TRAINING LOOP MODE CONTRACT (NON-NEGOTIABLE):
  Do NOT call model.train() anywhere in the training loop. PyTorch's
  model.train() recursively sets training=True on every submodule, silently
  defeating the selective .eval() freeze on stem and stages[0..2] and
  corrupting frozen BatchNorm2d running statistics without error or warning.

  Required epoch pattern (if validation sets model.eval(), re-apply the stage
  helper -- e.g. via a training-script restore_stage_modes() wrapper -- at the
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
from typing import cast

import timm
from timm.models.fastvit import FastVit
import torch
import torch.nn as nn
import torch.nn.functional as F

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    datefmt='%H:%M:%S',
)


def _validate_padding_pair(pad_pair: tuple[int, int], axis_name: str) -> tuple[int, int]:
    """Validate and unpack a 2-tuple of non-negative padding values."""
    if len(pad_pair) != 2:
        raise ValueError(f'{axis_name} must be a 2-tuple of ints, got {pad_pair!r}')
    first_pad, second_pad = int(pad_pair[0]), int(pad_pair[1])
    if first_pad < 0 or second_pad < 0:
        raise ValueError(f'{axis_name} values must be >= 0, got {pad_pair!r}')
    return first_pad, second_pad


class FastViTThermal(nn.Module):
    """FastViT-SA12 hybrid CNN-attention model adapted for plantar thermograms."""

    def __init__(
        self,
        model_name: str = 'fastvit_sa12.apple_in1k',
        num_classes: int = 3,
        pretrained: bool = True,
        dropout: float = 0.3,
        pad_width: tuple[int, int] = (0, 0),
        pad_height: tuple[int, int] = (0, 0),
    ) -> None:
        """Initialize FastViTThermal with explicit config-driven parameters.

        Args:
            model_name: timm model identifier for the FastViT backbone.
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

        self.backbone: FastVit = cast(
            FastVit,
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
            'FastViTThermal initialized (model=%s, pretrained=%s, num_classes=%d, '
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


def _validate_unfreeze_stages(model: FastViTThermal, unfreeze_stages: int) -> int:
    """Validate unfreeze_stages against backbone stage count and return total stages."""
    total_stages = len(model.backbone.stages)
    if not 1 <= unfreeze_stages <= total_stages:
        raise ValueError(
            f'unfreeze_stages must be between 1 and {total_stages}, got {unfreeze_stages}'
        )
    return total_stages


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
            bn_note = ' (BatchNorm2d running stats risk corruption)' if isinstance(module, nn.BatchNorm2d) else ''
            raise RuntimeError(
                f'{stage_label} mode violation: {target_label}{bn_note} is in {actual_name} '
                f'mode (expected {expected_name}). Do not call model.train() directly in the '
                'training loop -- use freeze_backbone() / unfreeze_stage_b() exclusively.'
            )


def freeze_backbone(model: FastViTThermal) -> None:
    """Stage A: freeze all backbone weights and BatchNorm2d stats in eval(); train head only."""
    _set_module_state(model.backbone, trainable=False)
    _set_module_state(model.head, trainable=True)

    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    logging.info('Stage A: Backbone frozen in eval() mode. Trainable parameters: %d', trainable)


def unfreeze_stage_b(model: FastViTThermal, unfreeze_stages: int = 1) -> None:
    """Stage B: keep stem and early stages frozen in eval(); unfreeze top stages, final_conv, and head."""
    total_stages = _validate_unfreeze_stages(model, unfreeze_stages)
    start_stage = total_stages - unfreeze_stages

    _set_module_state(model.backbone, trainable=False)

    for i in range(start_stage, total_stages):
        _set_module_state(model.backbone.stages[i], trainable=True)

    if hasattr(model.backbone, 'final_conv') and isinstance(model.backbone.final_conv, nn.Module):
        _set_module_state(model.backbone.final_conv, trainable=True)

    _set_module_state(model.head, trainable=True)

    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    logging.info(
        'Stage B: Unfroze top %d stage(s) (stages[%d..%d]), final_conv, and head. '
        'Trainable parameters: %d',
        unfreeze_stages,
        start_stage,
        total_stages - 1,
        trainable,
    )


def assert_stage_a_modes(model: FastViTThermal) -> None:
    """Tripwire: raise RuntimeError if Stage A eval/train mode invariants are violated."""
    _assert_subtree_mode(model.backbone, 'model.backbone', False, 'Stage A')
    _assert_subtree_mode(model.head, 'model.head', True, 'Stage A')


def assert_stage_b_modes(model: FastViTThermal, unfreeze_stages: int = 1) -> None:
    """Tripwire: raise RuntimeError if Stage B eval/train mode invariants are violated."""
    total_stages = _validate_unfreeze_stages(model, unfreeze_stages)
    start_stage = total_stages - unfreeze_stages

    _assert_subtree_mode(model.backbone.stem, 'model.backbone.stem', False, 'Stage B')

    for i in range(start_stage):
        _assert_subtree_mode(
            model.backbone.stages[i],
            f'model.backbone.stages[{i}]',
            False,
            'Stage B',
        )

    for i in range(start_stage, total_stages):
        _assert_subtree_mode(
            model.backbone.stages[i],
            f'model.backbone.stages[{i}]',
            True,
            'Stage B',
        )

    if hasattr(model.backbone, 'final_conv') and isinstance(model.backbone.final_conv, nn.Module):
        _assert_subtree_mode(
            model.backbone.final_conv,
            'model.backbone.final_conv',
            True,
            'Stage B',
        )

    _assert_subtree_mode(model.head, 'model.head', True, 'Stage B')


def build_fastvit(
    model_name: str = 'fastvit_sa12.apple_in1k',
    num_classes: int = 3,
    pretrained: bool = True,
    dropout: float = 0.3,
    pad_width: tuple[int, int] = (0, 0),
    pad_height: tuple[int, int] = (0, 0),
) -> FastViTThermal:
    """Factory helper to build a configured FastViTThermal instance."""
    return FastViTThermal(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=dropout,
        pad_width=pad_width,
        pad_height=pad_height,
    )


def _snapshot_bn_stats(
    modules: tuple[tuple[str, nn.Module], ...],
) -> list[tuple[str, nn.BatchNorm2d, torch.Tensor | None, torch.Tensor | None]]:
    """Capture running_mean and running_var copies for all BatchNorm2d submodules."""
    snapshots: list[tuple[str, nn.BatchNorm2d, torch.Tensor | None, torch.Tensor | None]] = []
    for prefix, root_module in modules:
        for mod_name, module in root_module.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                mean_copy = module.running_mean.clone() if module.running_mean is not None else None
                var_copy = module.running_var.clone() if module.running_var is not None else None
                snapshots.append((f'{prefix}.{mod_name}', module, mean_copy, var_copy))
    return snapshots


def _assert_bn_stats_unchanged(
    snapshots: list[tuple[str, nn.BatchNorm2d, torch.Tensor | None, torch.Tensor | None]],
    stage_label: str,
) -> None:
    """Assert BatchNorm2d running statistics remained bit-exact across a forward pass."""
    for full_name, module, mean_before, var_before in snapshots:
        if mean_before is not None and module.running_mean is not None:
            assert torch.equal(module.running_mean, mean_before), (
                f'{stage_label} mutated frozen running_mean on {full_name}'
            )
        if var_before is not None and module.running_var is not None:
            assert torch.equal(module.running_var, var_before), (
                f'{stage_label} mutated frozen running_var on {full_name}'
            )


def _verify_forward_shapes(model: FastViTThermal) -> None:
    """Verify 1-channel and 3-channel [4, C, 256, 128] forward passes."""
    for channels in (1, 3):
        thermogram = torch.randn(4, channels, 256, 128) * 5.0 + 2.0
        logits = model(thermogram)
        assert logits.shape == (4, 3), f'Expected shape (4, 3), got {logits.shape}'
        assert torch.isfinite(logits).all(), f'{channels}-channel output contains NaN or Inf'


def _verify_stage_a_contract(model: FastViTThermal, thermogram: torch.Tensor) -> None:
    """Verify Stage A freeze, frozen BN immutability, gradients, and tripwire."""
    freeze_backbone(model)
    assert_stage_a_modes(model)
    bn_snapshots = _snapshot_bn_stats((('backbone', model.backbone),))
    assert len(bn_snapshots) > 0, 'Expected BatchNorm2d layers in FastViT backbone'

    model.zero_grad()
    model(thermogram).sum().backward()
    _assert_bn_stats_unchanged(bn_snapshots, 'Stage A')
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


def _verify_stage_b_contract(model: FastViTThermal, thermogram: torch.Tensor) -> None:
    """Verify Stage B selective unfreeze, frozen BN immutability, gradients, and tripwire."""
    model.zero_grad()
    unfreeze_stage_b(model, unfreeze_stages=1)
    assert_stage_b_modes(model, unfreeze_stages=1)
    frozen_modules: tuple[tuple[str, nn.Module], ...] = (
        ('stem', model.backbone.stem),
        ('stages[0]', model.backbone.stages[0]),
        ('stages[1]', model.backbone.stages[1]),
        ('stages[2]', model.backbone.stages[2]),
    )
    bn_snapshots = _snapshot_bn_stats(frozen_modules)
    assert len(bn_snapshots) > 0, 'Expected BatchNorm2d layers in frozen Stage B modules'

    model(thermogram).sum().backward()
    _assert_bn_stats_unchanged(bn_snapshots, 'Stage B')
    for mod_label, frozen_mod in frozen_modules:
        for param_name, param in frozen_mod.named_parameters():
            assert param.grad is None, f'Stage B leaked gradient to {mod_label}.{param_name}'
    for param_name, param in model.backbone.stages[3].named_parameters():
        assert param.grad is not None, f'Stage B missing gradient on stages[3].{param_name}'
    for param_name, param in model.backbone.final_conv.named_parameters():
        assert param.grad is not None, f'Stage B missing gradient on final_conv.{param_name}'
    for param_name, param in model.head.named_parameters():
        assert param.grad is not None, f'Stage B missing gradient on head.{param_name}'

    model.train()
    try:
        assert_stage_b_modes(model, unfreeze_stages=1)
        raise AssertionError('Expected RuntimeError for Stage B model.train() tripwire')
    except RuntimeError:
        pass


def _run_self_verification() -> None:
    """Execute standalone instantiation, forward, BN, gradient, and tripwire verification."""
    logging.info('--- Running FastViTThermal Self-Verification ---')
    model = build_fastvit(
        model_name='fastvit_sa12.apple_in1k',
        num_classes=3,
        pretrained=False,
        dropout=0.3,
        pad_width=(0, 0),
        pad_height=(0, 0),
    )
    assert isinstance(model, FastViTThermal)

    _verify_forward_shapes(model)
    _verify_stage_a_contract(model, torch.randn(4, 1, 256, 128) * 5.0 + 2.0)
    _verify_stage_b_contract(model, torch.randn(4, 3, 256, 128) * 5.0 + 2.0)
    logging.info('All FastViTThermal self-verification checks passed!')


if __name__ == '__main__':
    _run_self_verification()
