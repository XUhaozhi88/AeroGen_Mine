"""
Merge generated focal region patches back into original full-size images.
"""

import os
import json
import argparse
import numpy as np
import cv2
from tqdm import tqdm


def merge_focal_to_full(patches_dir, meta_path, originals_dir, output_dir,
                        blend_width=16):
    """
    Paste generated focal patches back into their original full-size images.

    Args:
        patches_dir: directory containing generated patch images
        meta_path: path to meta.json from build_focal_regions
        originals_dir: directory containing original full-size images
        output_dir: where to save merged full-size images
        blend_width: feathering width for edge blending (px)
    """
    os.makedirs(output_dir, exist_ok=True)

    with open(meta_path, 'r') as f:
        meta_list = json.load(f)

    # Group by source image
    from collections import defaultdict
    src_groups = defaultdict(list)
    for m in meta_list:
        src_groups[m['src_image']].append(m)

    for src_path, regions in tqdm(src_groups.items(),
                                   desc='Merging focal regions'):
        src_name = os.path.splitext(os.path.basename(src_path))[0]

        # Load original image
        orig = cv2.imread(src_path)
        if orig is None:
            alt_path = os.path.join(originals_dir, f"{src_name}.jpg")
            if os.path.exists(alt_path):
                orig = cv2.imread(alt_path)
            else:
                alt_path = os.path.join(originals_dir, f"{src_name}.png")
                if os.path.exists(alt_path):
                    orig = cv2.imread(alt_path)
        if orig is None:
            print(f"  [SKIP] Cannot read original: {src_path}")
            continue

        result = orig.copy()
        result_weights = np.zeros(orig.shape[:2], dtype=np.float32)

        for region in regions:
            x1, y1, x2, y2 = region['crop_xyxy']
            region_name = region['crop_name']

            patch_path = os.path.join(patches_dir, f"{region_name}.jpg")
            if not os.path.exists(patch_path):
                patch_path = os.path.join(patches_dir, f"{region_name}.png")
            if not os.path.exists(patch_path):
                print(f"  [SKIP] Patch not found: {patch_path}")
                continue

            patch = cv2.imread(patch_path)
            if patch is None:
                continue

            # Resize patch back to original region size
            crop_w = x2 - x1
            crop_h = y2 - y1
            patch_resized = cv2.resize(patch, (crop_w, crop_h))

            # Create weight mask with feathering
            weight = np.ones((crop_h, crop_w), dtype=np.float32)

            if blend_width > 0:
                bw = min(blend_width, crop_w // 4, crop_h // 4)
                if bw > 0:
                    # Horizontal gradient
                    for x in range(bw):
                        alpha = x / bw
                        weight[:, x] *= alpha
                        weight[:, crop_w - 1 - x] *= alpha
                    # Vertical gradient
                    for y in range(bw):
                        alpha = y / bw
                        weight[y, :] *= alpha
                        weight[crop_h - 1 - y, :] *= alpha

            weight_3ch = np.stack([weight] * 3, axis=-1)

            # Blend into result
            patch_f = patch_resized.astype(np.float32)
            result_f = result[y1:y2, x1:x2].astype(np.float32)

            # Alpha blending: new = (w_p * patch + w_e * existing) / (w_p + w_e)
            existing_weight = result_weights[y1:y2, x1:x2]
            total_weight = weight + existing_weight
            total_weight_safe = np.where(total_weight > 0, total_weight, 1.0)
            weight_safe = np.dstack([total_weight_safe] * 3)

            blended = (patch_f * weight_3ch + result_f *
                       np.stack([existing_weight] * 3, axis=-1)) / weight_safe
            result[y1:y2, x1:x2] = blended.astype(np.uint8)
            result_weights[y1:y2, x1:x2] = total_weight

        out_path = os.path.join(output_dir, f"{src_name}_merged.jpg")
        cv2.imwrite(out_path, result)

    print(f"\nDone. Merged images saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='Merge focal region patches back into full images')
    parser.add_argument('--patches_dir', type=str, required=True,
                        help='Directory of generated patch images')
    parser.add_argument('--meta_file', type=str, required=True,
                        help='Path to meta.json from build_focal_regions')
    parser.add_argument('--originals_dir', type=str, required=True,
                        help='Directory of original full-size images')
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--blend_width', type=int, default=16)
    args = parser.parse_args()

    merge_focal_to_full(
        patches_dir=args.patches_dir,
        meta_path=args.meta_file,
        originals_dir=args.originals_dir,
        output_dir=args.output_dir,
        blend_width=args.blend_width,
    )


if __name__ == '__main__':
    main()
