"""Weight init for DIOR (HBB) config. Uses unified prepare_weight_r logic."""

import sys
import os

if './' not in sys.path:
    sys.path.append('./')

from src.train.prepare_weight_r import init_model

sd_weights_path = './ckpt/v1-5-pruned-emaonly.ckpt'
config_path = './configs/stable-diffusion/dual/v1-finetune-DIOR.yaml'
output_path = './ckpt/sd15_ini_i.ckpt'

init_model(sd_weights_path, config_path, output_path)
