"""
Unified weight initialization: merge SD 1.5 pretrained weights with AeroGen model.

Usage:
    # DIOR-R (rotated bbox)
    python src/train/prepare_weight_r.py

    # VisDrone (uav)
    python src/train/prepare_weight.py \
        --config configs/stable-diffusion/dual/v1-finetune-VisDrone.yaml \
        --output ckpt/sd15_ini_visdrone.ckpt

    # VisDrone + prototype
    python src/train/prepare_weight.py \
        --config configs/stable-diffusion/dual/v1-finetune-VisDrone-prototype.yaml \
        --output ckpt/sd15_ini_visdrone_proto.ckpt

    # Custom
    python src/train/prepare_weight.py \
        --sd_weights ckpt/v1-5-pruned-emaonly.ckpt \
        --config configs/stable-diffusion/dual/v1-finetune-VisDrone.yaml \
        --output ckpt/sd15_ini_custom.ckpt
"""

import sys
import os
import argparse

if './' not in sys.path:
    sys.path.append('./')

import torch
from omegaconf import OmegaConf
from ldm.util import instantiate_from_config


def create_model(config_path):
    config = OmegaConf.load(config_path)
    model = instantiate_from_config(config.model).cpu()
    print(f'Loaded model config from [{config_path}]')
    return model


def load_pretrained(checkpoint_path):
    """Load pretrained weights, handling different checkpoint formats."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # Handle standard PyTorch Lightning checkpoint (has 'state_dict' key)
    if 'state_dict' in ckpt:
        return ckpt['state_dict']

    # Handle raw state_dict (e.g., original SD ckpt saved without wrapper)
    # Keys should look like 'model.diffusion_model.input_blocks.0.0.weight'
    if any(k.startswith('model.') or k.startswith('first_stage_model.')
           for k in list(ckpt.keys())[:5]):
        return ckpt

    # Unknown format — try using as-is
    return ckpt


def init_model(sd_weights_path, config_path, output_path, strict=True):
    """Create model from config, merge with pretrained SD weights."""
    model = create_model(config_path=config_path)
    scratch_dict = model.state_dict()
    target_dict = {}
    pretrained_weights = load_pretrained(sd_weights_path)

    matched = 0
    missing = 0

    for sk in scratch_dict.keys():
        if sk in pretrained_weights:
            target_dict[sk] = pretrained_weights[sk].clone()
            matched += 1
        else:
            target_dict[sk] = scratch_dict[sk].clone()
            missing += 1

    print(f'Keys: {matched} matched from pretrained, {missing} scratch-initialized')

    model.load_state_dict(target_dict, strict=strict)
    torch.save(model.state_dict(), output_path)
    print(f'Saved initialized weights to [{output_path}]')


def main():
    parser = argparse.ArgumentParser(
        description='Initialize AeroGen weights from SD 1.5 pretrained')
    parser.add_argument(
        '--sd_weights', type=str,
        default='ckpt/v1-5-pruned-emaonly.ckpt',
        help='Path to SD 1.5 pretrained checkpoint')
    parser.add_argument(
        '--config', type=str,
        default='configs/stable-diffusion/dual/v1-finetune-DIOR-R.yaml',
        help='Path to model config YAML')
    parser.add_argument(
        '--output', type=str,
        default='ckpt/sd15_ini_r.ckpt',
        help='Output path for initialized weights')
    parser.add_argument(
        '--no-strict', action='store_true',
        help='Allow non-strict weight loading')
    args = parser.parse_args()

    init_model(
        sd_weights_path=args.sd_weights,
        config_path=args.config,
        output_path=args.output,
        strict=not args.no_strict,
    )


if __name__ == '__main__':
    main()
