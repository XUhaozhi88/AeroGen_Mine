"""
Build visual prototype library from training data.

For each category (VisDrone 10 classes), extract high-quality object patches
using a pretrained detector + IoU matching with ground truth.
The top-K patches per class serve as visual prototypes for conditioning.

Usage:
    python tools/build_visual_prototypes.py \
        --images_dir datasets/VisDrone2019/images/train \
        --annotations_dir datasets/VisDrone2019/annotations \
        --detector_ckpt ckpt/detector.pth \
        --detector_type torchvision \
        --output_dir datasets/VisDrone2019/prototypes \
        --prototype_size 128 \
        --max_per_class 10
"""

import os
import sys
import argparse
import json
import random
from collections import defaultdict

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

VISDRONE_VALID_IDS = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
VISDRONE_ID2NAME = {
    1: "pedestrian", 2: "people", 3: "bicycle", 4: "car",
    5: "van", 6: "truck", 7: "tricycle", 8: "awning-tricycle",
    9: "bus", 10: "motor",
}


def box_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def parse_visdrone_annot(annot_path):
    objects = []
    if not os.path.exists(annot_path):
        return objects
    with open(annot_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 8:
                continue
            x = float(parts[0])
            y = float(parts[1])
            w = float(parts[2])
            h = float(parts[3])
            cls = int(float(parts[5]))
            trunc = int(float(parts[6]))
            occl = int(float(parts[7]))
            if cls not in VISDRONE_VALID_IDS:
                continue
            if trunc > 2 and occl > 1:
                continue
            objects.append({
                'x1': x, 'y1': y, 'x2': x + w, 'y2': y + h,
                'class_id': cls, 'w': w, 'h': h,
            })
    return objects


def extract_prototypes(images_dir, annotations_dir, detector,
                       output_dir, prototype_size=128,
                       max_per_class=10, iou_threshold=0.7):
    """
    Extract high-quality prototype patches per category.

    Strategy:
    1. For each image, run detector and match dets with GT via IoU.
    2. For matched detections with high IoU, crop the GT bbox region
       and record as a candidate prototype.
    3. Per class, rank candidates by (det_score + iou) and select top-K.
    """
    annot_files = sorted([
        f for f in os.listdir(annotations_dir) if f.endswith('.txt')
    ])

    # Collect candidate prototypes per class
    candidates = defaultdict(list)

    for annot_file in tqdm(annot_files, desc='Scanning images'):
        base_name = os.path.splitext(annot_file)[0]
        annot_path = os.path.join(annotations_dir, annot_file)

        image_path = os.path.join(images_dir, f"{base_name}.jpg")
        if not os.path.exists(image_path):
            image_path = os.path.join(images_dir, f"{base_name}.png")
        if not os.path.exists(image_path):
            continue

        image = cv2.imread(image_path)
        if image is None:
            continue
        img_h, img_w = image.shape[:2]

        gt_objects = parse_visdrone_annot(annot_path)
        if not gt_objects:
            continue

        det_boxes, det_scores, det_classes = detector.detect(image)
        if len(det_boxes) == 0:
            continue

        # Match each GT box to the best detection
        for gt in gt_objects:
            gt_box = [gt['x1'], gt['y1'], gt['x2'], gt['y2']]
            best_iou = 0
            best_score = 0
            best_cls = -1

            for j in range(len(det_boxes)):
                det_box = det_boxes[j]
                det_cls = int(det_classes[j])
                iou = box_iou(gt_box, det_box)
                if iou > best_iou:
                    best_iou = iou
                    best_score = float(det_scores[j])
                    best_cls = det_cls

            if best_iou >= iou_threshold and best_cls == gt['class_id']:
                # Crop patch
                x1 = max(0, int(gt['x1']))
                y1 = max(0, int(gt['y1']))
                x2 = min(img_w, int(gt['x2']))
                y2 = min(img_h, int(gt['y2']))

                if x2 <= x1 or y2 <= y1:
                    continue

                patch = image[y1:y2, x1:x2]
                if patch.size == 0:
                    continue

                candidates[gt['class_id']].append({
                    'patch': patch,
                    'score': best_score + best_iou,  # composite quality score
                    'det_score': best_score,
                    'iou': best_iou,
                    'src_image': image_path,
                    'gt_box': gt_box,
                })

    # Select top-K per class
    prototypes = {}
    for cls_id in sorted(candidates.keys()):
        cands = candidates[cls_id]
        cands.sort(key=lambda c: c['score'], reverse=True)
        selected = cands[:max_per_class]
        prototypes[cls_id] = selected
        print(f"  Class {cls_id} ({VISDRONE_ID2NAME.get(cls_id, '?')}): "
              f"{len(cands)} candidates → {len(selected)} selected")

    # Save
    os.makedirs(output_dir, exist_ok=True)
    meta = {}

    for cls_id, selected in prototypes.items():
        cls_name = VISDRONE_ID2NAME.get(cls_id, f"class_{cls_id}")
        cls_dir = os.path.join(output_dir, cls_name)
        os.makedirs(cls_dir, exist_ok=True)

        cls_meta = []
        for i, proto in enumerate(selected):
            patch = cv2.resize(proto['patch'], (prototype_size, prototype_size))
            out_path = os.path.join(cls_dir, f"prototype_{i}.jpg")
            cv2.imwrite(out_path, patch)
            cls_meta.append({
                'file': f"{cls_name}/prototype_{i}.jpg",
                'score': proto['score'],
                'det_score': proto['det_score'],
                'iou': proto['iou'],
                'src_image': proto['src_image'],
                'gt_box': proto['gt_box'],
            })
        meta[cls_name] = cls_meta

    meta_path = os.path.join(output_dir, 'meta.json')
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"\nPrototypes saved to {output_dir}")
    print(f"  Total patches: {sum(len(v) for v in prototypes.values())}")
    return prototypes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--images_dir', type=str, required=True)
    parser.add_argument('--annotations_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--detector_type', type=str, default='torchvision',
                        choices=['torchvision', 'yolo', 'mmdet'])
    parser.add_argument('--detector_ckpt', type=str, required=True)
    parser.add_argument('--detector_config', type=str, default=None)
    parser.add_argument('--num_classes', type=int, default=10)
    parser.add_argument('--prototype_size', type=int, default=128)
    parser.add_argument('--max_per_class', type=int, default=10)
    parser.add_argument('--iou_threshold', type=float, default=0.7)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    from tools.refine_synthetic_labels import create_detector

    detector = create_detector(
        detector_type=args.detector_type,
        ckpt_path=args.detector_ckpt,
        config_path=args.detector_config,
        num_classes=args.num_classes,
        device=args.device,
    )

    extract_prototypes(
        images_dir=args.images_dir,
        annotations_dir=args.annotations_dir,
        detector=detector,
        output_dir=args.output_dir,
        prototype_size=args.prototype_size,
        max_per_class=args.max_per_class,
        iou_threshold=args.iou_threshold,
    )


if __name__ == '__main__':
    main()
