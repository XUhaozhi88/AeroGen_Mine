"""
Label Refinement for synthetic images.

Three corrections applied to synthetic image labels:
  1. Missed generation:  layout has object, detector doesn't find it → remove
  2. False generation:   detector finds object, layout doesn't have it → add
  3. Misaligned:         matched but position differs → replace with detection

Usage:
  python tools/refine_synthetic_labels.py \
      --images_dir results/generated \
      --annotations_dir datasets/VisDrone2019/focal_regions/train/annotations \
      --output_dir results/refined \
      --detector_ckpt ckpt/detector.pth \
      --detector_type torchvision \
      --tau_match 0.5
"""

import os
import sys
import json
import argparse
from collections import defaultdict

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ── IoU utilities ──────────────────────────────────────────────────────

def box_iou(box1, box2):
    """Compute IoU between two boxes in xyxy format."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def compute_iou_matrix(layout_boxes, det_boxes):
    """Compute N×M IoU matrix. Both are xyxy format."""
    n, m = len(layout_boxes), len(det_boxes)
    ious = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            ious[i, j] = box_iou(layout_boxes[i], det_boxes[j])
    return ious


def greedy_match(ious, threshold):
    """Greedy bipartite matching. Returns list of (layout_idx, det_idx)."""
    n, m = ious.shape
    matched_pairs = []
    used_det = set()
    # Sort all pairs by IoU descending
    pairs = [(i, j, ious[i, j]) for i in range(n) for j in range(m)]
    pairs.sort(key=lambda x: x[2], reverse=True)
    for i, j, iou_val in pairs:
        if iou_val < threshold:
            break
        if j in used_det:
            continue
        matched_pairs.append((i, j))
        used_det.add(j)
    return matched_pairs


# ── Annotation parsing ─────────────────────────────────────────────────

def parse_visdrone_annot(annot_path):
    """Parse VisDrone txt annotation, return list of {x1,y1,x2,y2,class_id}."""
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
            objects.append({
                'x1': x, 'y1': y,
                'x2': x + w, 'y2': y + h,
                'class_id': cls,
            })
    return objects


def write_visdrone_annot(objects, out_path):
    """Write refined objects to VisDrone txt format."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        for obj in objects:
            w = obj['x2'] - obj['x1']
            h = obj['y2'] - obj['y1']
            line = (f"{int(obj['x1'])},{int(obj['y1'])},{int(w)},{int(h)},"
                    f"1,{obj['class_id']},0,0\n")
            f.write(line)


# ── Detector wrappers ──────────────────────────────────────────────────

class BaseDetector:
    """Abstract detector interface."""

    def detect(self, image_bgr):
        """
        Args:
            image_bgr: np.ndarray [H, W, 3] BGR

        Returns:
            det_boxes: np.ndarray [N, 4] in xyxy
            det_scores: np.ndarray [N]
            det_classes: np.ndarray [N] int
        """
        raise NotImplementedError

    @property
    def num_classes(self):
        raise NotImplementedError


class TorchvisionDetector(BaseDetector):
    """Wrapper for torchvision detection models (Faster R-CNN, etc.)."""

    def __init__(self, model, device='cuda', class_offset=0):
        import torch
        self.model = model.to(device).eval()
        self.device = device
        self.class_offset = class_offset
        self._num_classes = 91  # COCO default, override after loading

    @staticmethod
    def from_checkpoint(ckpt_path, num_classes, device='cuda'):
        import torch
        from torchvision.models.detection import fasterrcnn_resnet50_fpn

        model = fasterrcnn_resnet50_fpn(
            num_classes=num_classes + 1,  # +1 for background
            pretrained=False,
        )
        state_dict = torch.load(ckpt_path, map_location=device, weights_only=False)
        if 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        if 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']
        model.load_state_dict(state_dict, strict=False)
        return TorchvisionDetector(model, device=device)

    def detect(self, image_bgr):
        import torch
        import torchvision.transforms as T

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        img_tensor = T.ToTensor()(image_rgb).to(self.device)

        with torch.no_grad():
            preds = self.model([img_tensor])[0]

        boxes = preds['boxes'].cpu().numpy()
        scores = preds['scores'].cpu().numpy()
        labels = preds['labels'].cpu().numpy() - self.class_offset

        return boxes, scores, labels

    @property
    def num_classes(self):
        return self._num_classes


class YOLODetector(BaseDetector):
    """Wrapper for Ultralytics YOLO models."""

    def __init__(self, model_path, device='cuda', imgsz=640):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.imgsz = imgsz
        self.device = device

    def detect(self, image_bgr, conf_thres=0.01):
        results = self.model(image_bgr, imgsz=self.imgsz,
                             conf=conf_thres, verbose=False,
                             device=self.device)[0]
        if results.boxes is None or len(results.boxes) == 0:
            return (np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int))

        boxes = results.boxes.xyxy.cpu().numpy()
        scores = results.boxes.conf.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy().astype(int)
        return boxes, scores, classes

    @property
    def num_classes(self):
        if hasattr(self.model.model, 'nc'):
            return self.model.model.nc
        return 80


class MMDETDetector(BaseDetector):
    """Wrapper for MMDetection models."""

    def __init__(self, config_path, ckpt_path, device='cuda'):
        from mmdet.apis import init_detector
        self.model = init_detector(config_path, ckpt_path, device=device)

    def detect(self, image_bgr, score_thr=0.01):
        from mmdet.apis import inference_detector
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = inference_detector(self.model, image_rgb)

        if isinstance(result, tuple):
            result = result[0]

        boxes_all = []
        scores_all = []
        classes_all = []

        for cls_id, det in enumerate(result):
            if det.size == 0:
                continue
            # det is [N, 5] in xyxy format with score as last column
            for row in det:
                boxes_all.append(row[:4])
                scores_all.append(row[4])
                classes_all.append(cls_id)

        if not boxes_all:
            return (np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int))

        return (np.array(boxes_all), np.array(scores_all),
                np.array(classes_all, dtype=int))

    @property
    def num_classes(self):
        return len(self.model.CLASSES) if hasattr(self.model, 'CLASSES') else 80


def create_detector(detector_type, ckpt_path, config_path=None,
                    num_classes=10, device='cuda'):
    """Factory for creating detector instances."""
    if detector_type == 'torchvision':
        return TorchvisionDetector.from_checkpoint(ckpt_path, num_classes, device)
    elif detector_type == 'yolo':
        return YOLODetector(ckpt_path, device=device)
    elif detector_type == 'mmdet':
        if config_path is None:
            raise ValueError("config_path required for mmdet")
        return MMDETDetector(config_path, ckpt_path, device=device)
    else:
        raise ValueError(f"Unknown detector_type: {detector_type}")


# ── Threshold estimation from validation set ───────────────────────────

def estimate_class_thresholds(detector, images_dir, annotations_dir,
                              valid_ids=None, quantile_alpha=0.3,
                              quantile_beta=0.7, quantile_gamma=0.5):
    """
    Run detector on validation data, collect per-class score distributions,
    compute class-specific thresholds.

    Returns dict: {class_id: {'alpha': score, 'beta': score, 'gamma': score}}
    """
    if valid_ids is None:
        valid_ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}

    annot_files = sorted([f for f in os.listdir(annotations_dir)
                          if f.endswith('.txt')])

    class_scores = defaultdict(list)
    all_det_scores = defaultdict(list)

    for annot_file in tqdm(annot_files, desc='Estimating thresholds'):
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

        gt_objects = parse_visdrone_annot(annot_path)
        det_boxes, det_scores, det_classes = detector.detect(image)

        if len(det_boxes) == 0:
            continue

        gt_boxes = [[o['x1'], o['y1'], o['x2'], o['y2']] for o in gt_objects]
        gt_clses = [o['class_id'] for o in gt_objects]

        ious = compute_iou_matrix(gt_boxes, det_boxes)
        matched = greedy_match(ious, threshold=0.5)

        matched_det_ids = set(j for _, j in matched)
        matched_gt_ids = set(i for i, _ in matched)

        # Matched detections: collect scores
        for _, det_idx in matched:
            cls = int(det_classes[det_idx])
            score = float(det_scores[det_idx])
            if cls in valid_ids:
                class_scores[cls].append(score)

        # Unmatched detections (false positives): collect scores
        for j in range(len(det_boxes)):
            if j not in matched_det_ids:
                cls = int(det_classes[j])
                score = float(det_scores[j])
                if cls in valid_ids:
                    all_det_scores[cls].append(score)

        # Also collect all detection scores for overall distribution
        for j in range(len(det_boxes)):
            cls = int(det_classes[j])
            all_det_scores[cls].append(float(det_scores[j]))

    thresholds = {}
    for cls in valid_ids:
        scores = np.array(all_det_scores.get(cls, [0.5]))
        if len(scores) < 2:
            scores = np.array([0.5])
        thresholds[cls] = {
            'alpha': float(np.quantile(scores, quantile_alpha)),
            'beta': float(np.quantile(scores, quantile_beta)),
            'gamma': float(np.quantile(scores, quantile_gamma)),
        }

    print("Class thresholds computed:")
    for cls, thr in sorted(thresholds.items()):
        print(f"  class {cls}: alpha={thr['alpha']:.3f}, "
              f"beta={thr['beta']:.3f}, gamma={thr['gamma']:.3f}")
    return thresholds


# ── Core refinement logic ──────────────────────────────────────────────

def refine_single(image_bgr, layout_objects, detector, class_thresholds,
                  tau_match=0.5):
    """
    Refine labels for a single synthetic image.

    Args:
        image_bgr: np.ndarray [H, W, 3] BGR
        layout_objects: list of {x1,y1,x2,y2,class_id}
        detector: BaseDetector instance
        class_thresholds: dict {class_id: {'alpha':s, 'beta':s, 'gamma':s}}
        tau_match: IoU threshold for matching

    Returns:
        refined_objects: list of {x1,y1,x2,y2,class_id}
        report: dict with counts
    """
    det_boxes, det_scores, det_classes = detector.detect(image_bgr)

    if len(layout_objects) == 0:
        report = {'missed': 0, 'added': 0, 'replaced': 0, 'kept': 0}
        return [], report

    if len(det_boxes) == 0:
        report = {'missed': len(layout_objects), 'added': 0,
                  'replaced': 0, 'kept': 0}
        return [], report

    # Build boxes
    layout_boxes = [[o['x1'], o['y1'], o['x2'], o['y2']] for o in layout_objects]
    layout_clses = [o['class_id'] for o in layout_objects]

    # Match
    ious = compute_iou_matrix(layout_boxes, det_boxes)
    matched = greedy_match(ious, tau_match)
    matched_layout = set(i for i, _ in matched)
    matched_det = set(j for _, j in matched)

    refined = []
    stats = {'missed': 0, 'added': 0, 'replaced': 0, 'kept': 0}

    # Process matched pairs
    for layout_idx, det_idx in matched:
        layout_cls = layout_clses[layout_idx]
        det_cls = int(det_classes[det_idx])
        det_score = float(det_scores[det_idx])

        thr = class_thresholds.get(det_cls,
                                    {'alpha': 0.3, 'beta': 0.7, 'gamma': 0.5})

        if det_score >= thr['gamma']:
            # Replace with detection box (correct position/class shift)
            refined.append({
                'x1': float(det_boxes[det_idx][0]),
                'y1': float(det_boxes[det_idx][1]),
                'x2': float(det_boxes[det_idx][2]),
                'y2': float(det_boxes[det_idx][3]),
                'class_id': det_cls,
            })
            stats['replaced'] += 1
        elif det_score >= thr['alpha']:
            # Keep original layout (detector unsure)
            refined.append({
                'x1': layout_boxes[layout_idx][0],
                'y1': layout_boxes[layout_idx][1],
                'x2': layout_boxes[layout_idx][2],
                'y2': layout_boxes[layout_idx][3],
                'class_id': layout_cls,
            })
            stats['kept'] += 1
        else:
            # Missed generation
            stats['missed'] += 1

    # Unmatched layout objects: missed
    for i in range(len(layout_objects)):
        if i not in matched_layout:
            stats['missed'] += 1

    # Unmatched detections: false positives, add if confident
    for j in range(len(det_boxes)):
        if j in matched_det:
            continue
        det_cls = int(det_classes[j])
        det_score = float(det_scores[j])
        thr = class_thresholds.get(det_cls,
                                    {'alpha': 0.3, 'beta': 0.7, 'gamma': 0.5})
        if det_score >= thr['beta']:
            refined.append({
                'x1': float(det_boxes[j][0]),
                'y1': float(det_boxes[j][1]),
                'x2': float(det_boxes[j][2]),
                'y2': float(det_boxes[j][3]),
                'class_id': det_cls,
            })
            stats['added'] += 1

    return refined, stats


def refine_dataset(images_dir, annotations_dir, output_dir, detector,
                   class_thresholds, tau_match=0.5, suffix=''):
    """
    Refine all synthetic images in a directory.

    Args:
        images_dir: directory of generated images
        annotations_dir: directory of layout annotation txt files
        output_dir: where to save refined images and annotations
        detector: BaseDetector
        class_thresholds: per-class thresholds dict
        tau_match: IoU matching threshold
        suffix: suffix for output filenames
    """
    images_out = os.path.join(output_dir, 'images')
    annots_out = os.path.join(output_dir, 'annotations')
    os.makedirs(images_out, exist_ok=True)
    os.makedirs(annots_out, exist_ok=True)

    img_files = sorted([f for f in os.listdir(images_dir)
                        if f.endswith(('.jpg', '.png'))])

    total_stats = {'missed': 0, 'added': 0, 'replaced': 0, 'kept': 0}
    total_processed = 0

    for img_file in tqdm(img_files, desc='Refining labels'):
        base_name = os.path.splitext(img_file)[0]
        img_path = os.path.join(images_dir, img_file)

        annot_name = f"{base_name}.txt"
        annot_path = os.path.join(annotations_dir, annot_name)

        image = cv2.imread(img_path)
        if image is None:
            print(f"  [SKIP] Cannot read {img_path}")
            continue

        layout_objects = parse_visdrone_annot(annot_path)

        refined, stats = refine_single(
            image, layout_objects, detector, class_thresholds, tau_match)

        out_name = base_name if not suffix else f"{base_name}_{suffix}"

        cv2.imwrite(os.path.join(images_out, f"{out_name}.jpg"), image)
        write_visdrone_annot(refined, os.path.join(annots_out, f"{out_name}.txt"))

        for k in total_stats:
            total_stats[k] += stats[k]
        total_processed += 1

    total = sum(total_stats.values()) or 1
    print(f"\nRefinement complete ({total_processed} images):")
    for k, v in sorted(total_stats.items()):
        print(f"  {k}: {v} ({v / total * 100:.1f}%)")

    return total_stats


# ── CLI ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Refine synthetic image labels')
    parser.add_argument('--images_dir', type=str, required=True)
    parser.add_argument('--annotations_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--detector_type', type=str, default='torchvision',
                        choices=['torchvision', 'yolo', 'mmdet'])
    parser.add_argument('--detector_ckpt', type=str, required=True)
    parser.add_argument('--detector_config', type=str, default=None,
                        help='Config for mmdet')
    parser.add_argument('--num_classes', type=int, default=10)
    parser.add_argument('--tau_match', type=float, default=0.5)
    parser.add_argument('--device', type=str, default='cuda')

    # Threshold estimation
    parser.add_argument('--estimate_thresholds', action='store_true',
                        help='Estimate class thresholds from val data')
    parser.add_argument('--val_images_dir', type=str, default=None)
    parser.add_argument('--val_annotations_dir', type=str, default=None)
    parser.add_argument('--thresholds_file', type=str, default=None,
                        help='JSON file to save/load thresholds')

    # Manual thresholds (fallback)
    parser.add_argument('--alpha', type=float, default=0.3)
    parser.add_argument('--beta', type=float, default=0.7)
    parser.add_argument('--gamma', type=float, default=0.5)

    parser.add_argument('--suffix', type=str, default='',
                        help='Suffix for output filenames')
    args = parser.parse_args()

    detector = create_detector(
        detector_type=args.detector_type,
        ckpt_path=args.detector_ckpt,
        config_path=args.detector_config,
        num_classes=args.num_classes,
        device=args.device,
    )

    if args.estimate_thresholds:
        if not args.val_images_dir or not args.val_annotations_dir:
            raise ValueError("--val_images_dir and --val_annotations_dir "
                             "required for threshold estimation")
        class_thresholds = estimate_class_thresholds(
            detector, args.val_images_dir, args.val_annotations_dir)
        if args.thresholds_file:
            os.makedirs(os.path.dirname(args.thresholds_file), exist_ok=True)
            with open(args.thresholds_file, 'w') as f:
                json.dump(class_thresholds, f, indent=2)
            print(f"Thresholds saved to {args.thresholds_file}")
    elif args.thresholds_file and os.path.exists(args.thresholds_file):
        with open(args.thresholds_file, 'r') as f:
            class_thresholds = json.load(f)
            # Convert string keys back to int
            class_thresholds = {int(k): v for k, v in class_thresholds.items()}
        print(f"Thresholds loaded from {args.thresholds_file}")
    else:
        # Use flat thresholds for all classes
        valid_ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
        class_thresholds = {
            cls_id: {'alpha': args.alpha, 'beta': args.beta, 'gamma': args.gamma}
            for cls_id in valid_ids
        }
        print(f"Using flat thresholds: alpha={args.alpha}, "
              f"beta={args.beta}, gamma={args.gamma}")

    refine_dataset(
        images_dir=args.images_dir,
        annotations_dir=args.annotations_dir,
        output_dir=args.output_dir,
        detector=detector,
        class_thresholds=class_thresholds,
        tau_match=args.tau_match,
        suffix=args.suffix,
    )


if __name__ == '__main__':
    main()
