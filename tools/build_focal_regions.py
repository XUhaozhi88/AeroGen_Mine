"""
FRE-DP: Focal Region Extraction via K-means clustering.

Reads VisDrone annotations, clusters bbox centers via K-means,
and crops focal regions (target-dense areas) for efficient generation.
"""

import os
import json
import argparse
import numpy as np
import cv2
from sklearn.cluster import KMeans
from tqdm import tqdm


VISDRONE_VALID_IDS = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}


def parse_visdrone_annotation(annot_path, valid_ids=VISDRONE_VALID_IDS):
    """
    Parse a VisDrone txt annotation file.
    Returns list of (cx, cy, x1, y1, x2, y2, class_id)
    """
    objects = []
    with open(annot_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 8:
                continue
            bbox_left = float(parts[0])
            bbox_top = float(parts[1])
            bbox_width = float(parts[2])
            bbox_height = float(parts[3])
            category = int(float(parts[5]))
            truncation = int(float(parts[6]))
            occlusion = int(float(parts[7]))

            if category not in valid_ids:
                continue
            if truncation > 2 and occlusion > 1:
                continue

            x1 = bbox_left
            y1 = bbox_top
            x2 = bbox_left + bbox_width
            y2 = bbox_top + bbox_height
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            objects.append({
                'cx': cx, 'cy': cy,
                'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                'class_id': category,
                'w': bbox_width, 'h': bbox_height,
            })
    return objects


def find_focal_regions(objects, image_size, crop_size=512,
                       min_objects=1, max_clusters=None,
                       overlap_threshold=0.3):
    """
    Cluster objects by their center positions and extract focal regions.

    Args:
        objects: list of dicts with cx, cy, x1, y1, x2, y2, class_id
        image_size: (img_w, img_h)
        crop_size: size of the square crop region
        min_objects: minimum objects per region to consider
        max_clusters: maximum number of K-means clusters (auto if None)
        overlap_threshold: IoU threshold for deduplication

    Returns:
        regions: list of dicts with:
            - crop_xyxy: [x1, y1, x2, y2] in original image coordinates
            - objects: list of objects within this region (with adjusted coords)
            - num_objects: int
    """
    img_w, img_h = image_size
    n_objects = len(objects)

    if n_objects == 0:
        return []

    if n_objects <= min_objects:
        # Single region covering all objects
        all_x1 = min(o['x1'] for o in objects)
        all_y1 = min(o['y1'] for o in objects)
        all_x2 = max(o['x2'] for o in objects)
        all_y2 = max(o['y2'] for o in objects)
        region = _make_region(all_x1, all_y1, all_x2, all_y2,
                              img_w, img_h, crop_size, objects, 0)
        return [region] if region else []

    # K-means clustering on bbox centers
    centers = np.array([[o['cx'], o['cy']] for o in objects])
    if max_clusters is None:
        k = max(2, min(n_objects // 3, 8, n_objects - 1))
    else:
        k = min(max_clusters, n_objects - 1, 8)
    k = max(2, min(k, n_objects))

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(centers)

    # Build a region per cluster
    raw_regions = []
    for cluster_id in range(k):
        cluster_objs = [objects[i] for i in range(n_objects)
                        if labels[i] == cluster_id]
        if len(cluster_objs) < min_objects:
            continue

        all_x1 = min(o['x1'] for o in cluster_objs)
        all_y1 = min(o['y1'] for o in cluster_objs)
        all_x2 = max(o['x2'] for o in cluster_objs)
        all_y2 = max(o['y2'] for o in cluster_objs)

        region = _make_region(all_x1, all_y1, all_x2, all_y2,
                              img_w, img_h, crop_size, cluster_objs,
                              cluster_id)
        if region:
            raw_regions.append(region)

    # Deduplicate overlapping regions
    merged = _deduplicate_regions(raw_regions, overlap_threshold)
    return merged


def _make_region(all_x1, all_y1, all_x2, all_y2,
                 img_w, img_h, crop_size, objects, idx):
    """Create a square region centered on the object cluster."""
    # Expand to at least crop_size
    obj_w = all_x2 - all_x1
    obj_h = all_y2 - all_y1
    half = crop_size / 2

    if obj_w < crop_size or obj_h < crop_size:
        cx_c = (all_x1 + all_x2) / 2
        cy_c = (all_y1 + all_y2) / 2
        all_x1 = max(0, cx_c - half)
        all_y1 = max(0, cy_c - half)
        all_x2 = min(img_w, cx_c + half)
        all_y2 = min(img_h, cy_c + half)

    # Ensure minimum size
    if all_x2 - all_x1 < crop_size / 2 or all_y2 - all_y1 < crop_size / 2:
        return None

    # Recompute which objects fall within this region
    region_objects = []
    for o in objects:
        cx, cy = o['cx'], o['cy']
        if all_x1 <= cx <= all_x2 and all_y1 <= cy <= all_y2:
            adj = {
                'x1': o['x1'] - all_x1,
                'y1': o['y1'] - all_y1,
                'x2': o['x2'] - all_x1,
                'y2': o['y2'] - all_y1,
                'class_id': o['class_id'],
                'w': o.get('w', o['x2'] - o['x1']),
                'h': o.get('h', o['y2'] - o['y1']),
            }
            region_objects.append(adj)

    if len(region_objects) == 0:
        return None

    return {
        'crop_xyxy': [int(all_x1), int(all_y1), int(all_x2), int(all_y2)],
        'objects': region_objects,
        'num_objects': len(region_objects),
    }


def _compute_iou(region_a, region_b):
    x1_a, y1_a, x2_a, y2_a = region_a['crop_xyxy']
    x1_b, y1_b, x2_b, y2_b = region_b['crop_xyxy']

    inter_x1 = max(x1_a, x1_b)
    inter_y1 = max(y1_a, y1_b)
    inter_x2 = min(x2_a, x2_b)
    inter_y2 = min(y2_a, y2_b)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = (x2_a - x1_a) * (y2_a - y1_a)
    area_b = (x2_b - x1_b) * (y2_b - y1_b)
    union = area_a + area_b - inter_area

    return inter_area / union if union > 0 else 0


def _deduplicate_regions(regions, threshold):
    """Merge highly overlapping regions, keeping whichever has more objects."""
    if len(regions) <= 1:
        return regions

    regions = sorted(regions, key=lambda r: r['num_objects'], reverse=True)
    result = []

    for r in regions:
        merged = False
        for i, existing in enumerate(result):
            iou = _compute_iou(r, existing)
            if iou > threshold:
                if r['num_objects'] > existing['num_objects']:
                    result[i] = r
                merged = True
                break
        if not merged:
            result.append(r)

    return result


def build_focal_regions(images_dir, annotations_dir, output_dir,
                        crop_size=512, min_objects=1,
                        max_clusters=None, overlap_threshold=0.3):
    """
    Main entry: process all images, extract focal regions, save crops + meta.

    Output structure:
      output_dir/
        images/          # cropped focal images
        annotations/     # adjusted annotation txt files
        meta.json        # mapping metadata
    """
    os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'annotations'), exist_ok=True)

    annot_files = sorted([
        f for f in os.listdir(annotations_dir) if f.endswith('.txt')
    ])

    all_meta = []

    for annot_file in tqdm(annot_files, desc='Building focal regions'):
        base_name = os.path.splitext(annot_file)[0]
        annot_path = os.path.join(annotations_dir, annot_file)

        # Find image
        image_path = os.path.join(images_dir, f"{base_name}.jpg")
        if not os.path.exists(image_path):
            image_path = os.path.join(images_dir, f"{base_name}.png")
        if not os.path.exists(image_path):
            print(f"  [SKIP] Image not found for {base_name}")
            continue

        image = cv2.imread(image_path)
        if image is None:
            print(f"  [SKIP] Cannot read image: {image_path}")
            continue
        img_h, img_w = image.shape[:2]

        objects = parse_visdrone_annotation(annot_path)
        if not objects:
            print(f"  [SKIP] No valid objects in {base_name}")
            continue

        regions = find_focal_regions(
            objects, (img_w, img_h),
            crop_size=crop_size,
            min_objects=min_objects,
            max_clusters=max_clusters,
            overlap_threshold=overlap_threshold,
        )

        if not regions:
            continue

        for i, region in enumerate(regions):
            x1, y1, x2, y2 = region['crop_xyxy']

            # Crop image
            crop_img = image[y1:y2, x1:x2]
            crop_img = cv2.resize(crop_img, (crop_size, crop_size))

            # Scale objects to crop_size
            crop_w = x2 - x1
            crop_h = y2 - y1
            sx = crop_size / crop_w
            sy = crop_size / crop_h

            # Save crop image
            region_name = f"{base_name}_r{i}"
            crop_path = os.path.join(output_dir, 'images', f"{region_name}.jpg")
            cv2.imwrite(crop_path, crop_img)

            # Save adjusted annotation (VisDrone format, but adjusted)
            annot_out_path = os.path.join(
                output_dir, 'annotations', f"{region_name}.txt")
            with open(annot_out_path, 'w') as af:
                for obj in region['objects']:
                    ax1 = obj['x1'] * sx
                    ay1 = obj['y1'] * sy
                    ax2 = obj['x2'] * sx
                    ay2 = obj['y2'] * sy
                    aw = ax2 - ax1
                    ah = ay2 - ay1
                    line = (f"{int(ax1)},{int(ay1)},{int(aw)},{int(ah)},"
                            f"1,{obj['class_id']},0,0\n")
                    af.write(line)

            region_meta = {
                'src_image': image_path,
                'crop_name': region_name,
                'crop_xyxy': region['crop_xyxy'],
                'crop_size_orig': [crop_w, crop_h],
                'target_size': crop_size,
                'num_objects': region['num_objects'],
                'objects': region['objects'],
            }
            all_meta.append(region_meta)

    meta_path = os.path.join(output_dir, 'meta.json')
    with open(meta_path, 'w') as f:
        json.dump(all_meta, f, indent=2)

    print(f"\nDone. {len(all_meta)} focal regions saved to {output_dir}")
    return all_meta


def main():
    parser = argparse.ArgumentParser(description='Build focal regions from VisDrone')
    parser.add_argument('--images_dir', type=str, required=True)
    parser.add_argument('--annotations_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--crop_size', type=int, default=512)
    parser.add_argument('--min_objects', type=int, default=1)
    parser.add_argument('--max_clusters', type=int, default=None)
    parser.add_argument('--overlap_threshold', type=float, default=0.3)
    args = parser.parse_args()

    build_focal_regions(
        images_dir=args.images_dir,
        annotations_dir=args.annotations_dir,
        output_dir=args.output_dir,
        crop_size=args.crop_size,
        min_objects=args.min_objects,
        max_clusters=args.max_clusters,
        overlap_threshold=args.overlap_threshold,
    )


if __name__ == '__main__':
    main()
