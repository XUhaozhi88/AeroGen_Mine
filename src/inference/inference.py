"""Inference script for AeroGen, supporting both full-image and focal-region modes."""

import sys
if './' not in sys.path:
    sys.path.append('./')
import os
import argparse
import json
import cv2
import torch
import numpy as np
from PIL import Image
import einops
from tqdm import tqdm
from omegaconf import OmegaConf
from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler
from torch.utils.data import DataLoader


def get_state_dict(d):
    return d.get('state_dict', d)


def load_state_dict(ckpt_path, location='cpu'):
    _, extension = os.path.splitext(ckpt_path)
    if extension.lower() == ".safetensors":
        import safetensors.torch
        state_dict = safetensors.torch.load_file(ckpt_path, device=location)
    else:
        state_dict = get_state_dict(torch.load(
            ckpt_path, map_location=torch.device(location), weights_only=False))
    state_dict = get_state_dict(state_dict)
    print(f'Loaded state_dict from [{ckpt_path}]')
    return state_dict


def create_model(config_path):
    config = OmegaConf.load(config_path)
    model = instantiate_from_config(config.model).cpu()
    print(f'Loaded model config from [{config_path}]')
    return model


def sample_batch(model, sampler, batch, num_samples, batch_size,
                 ddim_steps, H, W, guidance_scale, eta):
    filenames = batch['filename']
    prompts = batch['txt']

    with torch.no_grad():
        mask_controls = batch['mask_conditions'].float().to(model.device)
        category_controls = batch['category_conditions'].float().to(model.device)
        bbox_controls = batch['bboxes'].float().to(model.device)
        mask_vectors = batch['mask_vector'].float().to(model.device)

        cond = {
            "c_crossattn": [model.get_learned_conditioning(prompts * num_samples)],
            "bbox_control": [torch.cat([bbox_controls for _ in range(num_samples)], dim=0)],
            "category_control": [torch.cat([category_controls for _ in range(num_samples)], dim=0)],
            "mask_control": [torch.cat([mask_controls for _ in range(num_samples)], dim=0)],
            "mask_vector": [torch.cat([mask_vectors for _ in range(num_samples)], dim=0)],
        }
        un_cond = {
            "c_crossattn": [model.get_learned_conditioning([""] * num_samples * batch_size)],
            "bbox_control": [torch.cat([bbox_controls for _ in range(num_samples)], dim=0)],
            "category_control": [torch.cat([category_controls for _ in range(num_samples)], dim=0)],
            "mask_control": [torch.cat([mask_controls for _ in range(num_samples)], dim=0)],
            "mask_vector": [torch.cat([mask_vectors for _ in range(num_samples)], dim=0)],
        }

        shape = (4, H // 8, W // 8)
        samples, _ = sampler.sample(
            ddim_steps, num_samples * batch_size, shape, cond,
            verbose=False, eta=eta,
            unconditional_guidance_scale=guidance_scale,
            unconditional_conditioning=un_cond,
        )

    x_samples = model.decode_first_stage(samples)
    x_samples = (einops.rearrange(x_samples, 'b c h w -> b h w c') *
                 127.5 + 127.5).cpu().numpy().clip(0, 255).astype(np.uint8)

    results = {}
    for i, filename in enumerate(filenames):
        results[filename] = [x_samples[i * num_samples + j] for j in range(num_samples)]
    return results


def generate_full_images(dataset, model, sampler, output_dir,
                         num_samples, batch_size, ddim_steps, H, W,
                         guidance_scale, eta):
    """Standard full-image generation mode. ``dataset`` is a pre-constructed Dataset."""
    dataloader = DataLoader(dataset, batch_size=batch_size,
                            shuffle=False, num_workers=4)

    for batch in tqdm(dataloader, desc='Generating full images'):
        results = sample_batch(model, sampler, batch, num_samples,
                               batch_size, ddim_steps, H, W,
                               guidance_scale, eta)

        for filename, image_list in results.items():
            for idx, image_data in enumerate(image_list):
                out_dir = os.path.join(output_dir, str(idx))
                os.makedirs(out_dir, exist_ok=True)
                img = Image.fromarray(image_data)
                out_path = os.path.join(out_dir, filename.replace('txt', 'jpg'))
                img.save(out_path)
                print(f'Saved {out_path}')


def generate_focal_regions(model, sampler, input_dir, output_dir,
                           meta_path, originals_dir,
                           num_samples, batch_size, ddim_steps, H, W,
                           guidance_scale, eta, resolution, mask_size):
    """Focal region generation mode."""
    from src.datasets.dataset_uav import UAVDataset

    dataset = UAVDataset(
        image_dir=None,
        annotation_dir=input_dir,
        resolution=resolution,
        mask_size=mask_size,
        mode='inference',
    )
    dataloader = DataLoader(dataset, batch_size=batch_size,
                            shuffle=False, num_workers=4)

    patches_dir = os.path.join(output_dir, 'patches')
    merged_dir = os.path.join(output_dir, 'merged')
    os.makedirs(patches_dir, exist_ok=True)
    os.makedirs(merged_dir, exist_ok=True)

    # One subdirectory per sample for easy refinement matching
    sample_dirs = [os.path.join(patches_dir, str(i)) for i in range(num_samples)]
    for sd in sample_dirs:
        os.makedirs(sd, exist_ok=True)

    for batch in tqdm(dataloader, desc='Generating focal patches'):
        results = sample_batch(model, sampler, batch, num_samples,
                               batch_size, ddim_steps, H, W,
                               guidance_scale, eta)

        for filename, image_list in results.items():
            for idx, image_data in enumerate(image_list):
                img = Image.fromarray(image_data)
                out_path = os.path.join(
                    sample_dirs[idx], f"{filename}.jpg")
                img.save(out_path)

    # Merge patches back into full images (use first sample by default)
    from tools.merge_focal_regions import merge_focal_to_full
    merge_focal_to_full(
        patches_dir=sample_dirs[0],
        meta_path=meta_path,
        originals_dir=originals_dir,
        output_dir=merged_dir,
    )
    print(f'\nMerged images saved to {merged_dir}')


def main():
    parser = argparse.ArgumentParser(description='AeroGen Inference')
    parser.add_argument('--config', type=str,
                        default='configs/stable-diffusion/dual/v1-finetune-DIOR-R.yaml')
    parser.add_argument('--ckpt', type=str,
                        default='./ckpt/aerogen_diorr_last.ckpt')
    parser.add_argument('--input_dir', type=str, default='demo/txt')
    parser.add_argument('--output_dir', type=str, default='./demo/img')
    parser.add_argument('--resolution', type=int, default=512)
    parser.add_argument('--mask_size', type=int, default=64)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_samples', type=int, default=2)
    parser.add_argument('--ddim_steps', type=int, default=50)
    parser.add_argument('--guidance_scale', type=float, default=7.5)
    parser.add_argument('--eta', type=float, default=0.2)
    parser.add_argument('--dataset_type', type=str, default='display',
                        choices=['display', 'uav'],
                        help='Dataset type: display (DIOR txt) or uav (VisDrone)')
    parser.add_argument('--focal_mode', action='store_true',
                        help='Use focal region generation')
    parser.add_argument('--meta_file', type=str, default=None,
                        help='Path to meta.json for focal region merge')
    parser.add_argument('--originals_dir', type=str, default=None,
                        help='Original full-size images for focal merge')
    parser.add_argument('--refine', action='store_true',
                        help='Run label refinement after generation')
    parser.add_argument('--detector_ckpt', type=str, default=None,
                        help='Detector checkpoint for label refinement')
    parser.add_argument('--detector_type', type=str, default='torchvision',
                        choices=['torchvision', 'yolo', 'mmdet'])
    parser.add_argument('--detector_config', type=str, default=None)
    parser.add_argument('--thresholds_file', type=str, default=None,
                        help='JSON file with class thresholds')
    parser.add_argument('--tau_match', type=float, default=0.5)
    parser.add_argument('--alpha', type=float, default=0.3)
    parser.add_argument('--beta', type=float, default=0.7)
    parser.add_argument('--gamma', type=float, default=0.5)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    H = W = args.resolution

    model = create_model(args.config)
    model.load_state_dict(load_state_dict(args.ckpt, location='cpu'))
    model = model.to(args.device)
    sampler = DDIMSampler(model)

    if args.focal_mode:
        if not args.meta_file or not args.originals_dir:
            raise ValueError(
                "--meta_file and --originals_dir required for focal_mode")
        generate_focal_regions(
            model=model, sampler=sampler,
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            meta_path=args.meta_file,
            originals_dir=args.originals_dir,
            num_samples=args.num_samples,
            batch_size=args.batch_size,
            ddim_steps=args.ddim_steps,
            H=H, W=W,
            guidance_scale=args.guidance_scale,
            eta=args.eta,
            resolution=args.resolution,
            mask_size=args.mask_size,
        )
        generated_images_dir = os.path.join(args.output_dir, 'patches')
        generated_annots_dir = args.input_dir
    elif args.dataset_type == 'uav':
        from src.datasets.dataset_uav import UAVDataset
        uav_dataset = UAVDataset(
            image_dir=None,
            annotation_dir=args.input_dir,
            resolution=args.resolution,
            mask_size=args.mask_size,
            mode='inference',
        )
        generate_full_images(
            dataset=uav_dataset,
            model=model, sampler=sampler,
            output_dir=args.output_dir,
            num_samples=args.num_samples,
            batch_size=args.batch_size,
            ddim_steps=args.ddim_steps,
            H=H, W=W,
            guidance_scale=args.guidance_scale,
            eta=args.eta,
        )
        generated_images_dir = args.output_dir
        generated_annots_dir = args.input_dir
    else:
        from src.datasets.dataset_display import MyDataset
        display_dataset = MyDataset(
            args.input_dir, args.resolution, args.mask_size)
        generate_full_images(
            dataset=display_dataset,
            model=model, sampler=sampler,
            output_dir=args.output_dir,
            num_samples=args.num_samples,
            batch_size=args.batch_size,
            ddim_steps=args.ddim_steps,
            H=H, W=W,
            guidance_scale=args.guidance_scale,
            eta=args.eta,
        )
        generated_images_dir = args.output_dir
        generated_annots_dir = args.input_dir

    # ── Post-generation: label refinement ──
    if args.refine:
        if not args.detector_ckpt:
            raise ValueError("--detector_ckpt required for --refine")
        print("\n--- Running label refinement ---")

        from tools.refine_synthetic_labels import (
            create_detector, refine_dataset)

        detector = create_detector(
            detector_type=args.detector_type,
            ckpt_path=args.detector_ckpt,
            config_path=args.detector_config,
            num_classes=10,
            device=args.device,
        )

        if args.thresholds_file and os.path.exists(args.thresholds_file):
            with open(args.thresholds_file, 'r') as f:
                class_thresholds = {int(k): v for k, v in json.load(f).items()}
            print(f"Loaded thresholds from {args.thresholds_file}")
        else:
            valid_ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
            class_thresholds = {
                cid: {'alpha': args.alpha, 'beta': args.beta,
                      'gamma': args.gamma}
                for cid in valid_ids
            }

        # Determine images and annotations directories for refinement
        if args.focal_mode:
            # Focal mode: patches are in patches/<idx>/ with annotations in input_dir
            patches_root = os.path.join(args.output_dir, 'patches')
            for sub in sorted(os.listdir(patches_root)):
                sub_path = os.path.join(patches_root, sub)
                if os.path.isdir(sub_path):
                    refine_output = os.path.join(
                        args.output_dir, f'refined_{sub}')
                    print(f"\nRefining sample {sub} ...")
                    refine_dataset(
                        images_dir=sub_path,
                        annotations_dir=generated_annots_dir,
                        output_dir=refine_output,
                        detector=detector,
                        class_thresholds=class_thresholds,
                        tau_match=args.tau_match,
                    )
        else:
            # Full-image mode: find generated images in output subdirs
            for sub in sorted(os.listdir(args.output_dir)):
                sub_path = os.path.join(args.output_dir, sub)
                if os.path.isdir(sub_path) and any(
                        f.endswith(('.jpg', '.png')) for f in os.listdir(sub_path)):
                    refine_output = os.path.join(
                        args.output_dir, f'refined_{sub}')
                    print(f"\nRefining sample {sub} ...")
                    refine_dataset(
                        images_dir=sub_path,
                        annotations_dir=generated_annots_dir,
                        output_dir=refine_output,
                        detector=detector,
                        class_thresholds=class_thresholds,
                        tau_match=args.tau_match,
                    )

        print("\nRefinement complete.")


if __name__ == '__main__':
    main()
