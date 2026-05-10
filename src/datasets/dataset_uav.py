import os
import cv2
import random
import numpy as np
from torch.utils.data import Dataset
from PIL import Image, ImageDraw

MAX_LENGTH = 15

VISDRONE_CATEGORIES = {
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
}

VISDRONE_VALID_IDS = set(VISDRONE_CATEGORIES.keys())

VISDRONE_DESCRIPTIONS = {
    "pedestrian": "a pedestrian walking",
    "people": "a group of people",
    "bicycle": "a bicycle on the road",
    "car": "a car on the road",
    "van": "a van parked",
    "truck": "a truck driving",
    "tricycle": "a tricycle moving",
    "awning-tricycle": "an awning tricycle",
    "bus": "a bus on the street",
    "motor": "a motorcycle riding",
}

VISDRONE_ID2NAME = {k: v for k, v in VISDRONE_CATEGORIES.items()}
VISDRONE_NAME2ID = {v: k for k, v in VISDRONE_CATEGORIES.items()}


class UAVDataset(Dataset):
    def __init__(self, image_dir, annotation_dir, file_list_path=None,
                 resolution=512, mask_size=64, mode='train',
                 rotate_once=False, rotate_twice=False,
                 max_length=MAX_LENGTH,
                 category_embeddings_path='./datasets/category_embeddings_visdrone.npy',
                 prototypes_dir=None):
        self.image_dir = image_dir
        self.annotation_dir = annotation_dir
        self.resolution = (resolution, resolution)
        self.mask_size = (mask_size, mask_size)
        self.mode = mode
        self.rotate_once = rotate_once
        self.rotate_twice = rotate_twice
        self.max_length = max_length
        self.condition_dropout_prob = 0.1
        self.prototypes_dir = prototypes_dir

        if os.path.exists(category_embeddings_path):
            self.category_embeddings = np.load(category_embeddings_path)
        else:
            print(f"[WARNING] {category_embeddings_path} not found. "
                  f"Run scripts/generate_visdrone_embeddings.py first. "
                  f"Using random embeddings as fallback.")
            self.category_embeddings = np.random.randn(
                len(VISDRONE_CATEGORIES), 768).astype(np.float32)

        # Load prototype library metadata
        self.prototype_library = {}
        self.prototype_size = 128
        if prototypes_dir and os.path.isdir(prototypes_dir):
            meta_path = os.path.join(prototypes_dir, 'meta.json')
            if os.path.exists(meta_path):
                import json
                with open(meta_path, 'r') as f:
                    proto_meta = json.load(f)
                for cls_name, proto_list in proto_meta.items():
                    if cls_name not in VISDRONE_NAME2ID:
                        continue
                    cls_id = VISDRONE_NAME2ID[cls_name]
                    self.prototype_library[cls_id] = [
                        os.path.join(prototypes_dir, p['file'])
                        for p in proto_list
                    ]
                if self.prototype_library:
                    print(f"[INFO] Loaded prototypes for "
                          f"{len(self.prototype_library)} classes")

        if file_list_path and os.path.exists(file_list_path):
            with open(file_list_path, 'r') as f:
                file_ids = [line.strip() for line in f if line.strip()]
            self.annotation_files = [
                os.path.join(annotation_dir, f"{fid}.txt")
                for fid in file_ids
                if os.path.exists(os.path.join(annotation_dir, f"{fid}.txt"))
            ]
        else:
            self.annotation_files = sorted([
                os.path.join(annotation_dir, f)
                for f in os.listdir(annotation_dir)
                if f.endswith('.txt')
            ])

        if len(self.annotation_files) == 0:
            raise FileNotFoundError(
                f"No annotation .txt files found in {annotation_dir}")

    def __len__(self):
        return len(self.annotation_files)

    def __getitem__(self, idx):
        annot_path = self.annotation_files[idx]
        base_name = os.path.splitext(os.path.basename(annot_path))[0]

        objects = self._parse_visdrone_annotation(annot_path)
        class_ids = [obj['class_id'] for obj in objects]

        # Generate grouped bbox coordinates (8-coordinate polygon)
        # Convert xywh to oriented bbox corners
        bboxes_8coord = []
        for obj in objects:
            x, y, w, h = obj['x'], obj['y'], obj['w'], obj['h']
            corners = [x, y, x + w, y, x + w, y + h, x, y + h]
            bboxes_8coord.append(corners)

        prompt = self._generate_prompt(class_ids)

        # Load and process image (training mode)
        if self.mode in ('train', 'aug_data'):
            image_path = os.path.join(self.image_dir, f"{base_name}.jpg")
            if not os.path.exists(image_path):
                image_path = os.path.join(self.image_dir, f"{base_name}.png")
            image = cv2.imread(image_path)
            if image is None:
                raise FileNotFoundError(f"Cannot read image: {image_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            img_h, img_w = image.shape[:2]
            scale_x = self.resolution[1] / img_w
            scale_y = self.resolution[0] / img_h
            image = cv2.resize(image, self.resolution)
            image = (image.astype(np.float32) / 127.5) - 1.0

            # Scale bbox coordinates
            scaled_bboxes = []
            for coords in bboxes_8coord:
                scaled = [
                    coords[0] * scale_x, coords[1] * scale_y,
                    coords[2] * scale_x, coords[3] * scale_y,
                    coords[4] * scale_x, coords[5] * scale_y,
                    coords[6] * scale_x, coords[7] * scale_y,
                ]
                scaled_bboxes.append(scaled)

            bboxes_8coord = scaled_bboxes

            # Rotation augmentation
            if self.rotate_once or self.rotate_twice:
                angle = random.choice([0, 90, 180, 270])
                x_coords_list = [[b[i] for i in range(0, 8, 2)] for b in bboxes_8coord]
                y_coords_list = [[b[i + 1] for i in range(0, 8, 2)] for b in bboxes_8coord]
                bboxes_tuple = list(zip(x_coords_list, y_coords_list))

                image_r, bboxes_r = _random_rotation(image, bboxes_tuple, angle)
                if self.rotate_twice:
                    angle2 = random.uniform(-15, 15)
                    image_r, bboxes_r = _random_rotation(image_r, bboxes_r, angle2)
                    image_r = _crop_and_resize_rotated(image_r, angle2)

                # Convert back to 8-coord flat list
                bboxes_8coord = []
                for bx, by in bboxes_r:
                    flat = []
                    for xx, yy in zip(bx, by):
                        flat.extend([xx, yy])
                    bboxes_8coord.append(flat)
                image = image_r

            mask_conditions, bboxes_out, mask_vector = self._generate_mask(
                bboxes_8coord, self.resolution, self.mask_size)
            category_conditions = self._get_category_conditions(class_ids)
            prototype_images = self._load_prototypes(class_ids)

            return dict(
                jpg=image,
                filename=base_name,
                txt=prompt,
                mask_conditions=mask_conditions,
                bboxes=bboxes_out,
                category_conditions=category_conditions,
                mask_vector=mask_vector,
                prototype_images=prototype_images,
            )
        else:
            # Inference / display mode (no image)
            img_size = self.resolution
            scale_x = img_size[0] / img_size[0]
            scale_y = img_size[1] / img_size[1]
            bboxes_8coord = np.array(bboxes_8coord, dtype=np.float32)
            bboxes_8coord *= [scale_x, scale_y] * 4

            mask_conditions, bboxes_out, mask_vector = self._generate_mask(
                bboxes_8coord, img_size, self.mask_size)
            category_conditions, category_labels = self._get_category_conditions(
                class_ids, return_labels=True)

            return dict(
                filename=base_name,
                txt=prompt,
                mask_conditions=mask_conditions,
                bboxes=bboxes_out,
                category_conditions=category_conditions,
                category_labels=category_labels,
                mask_vector=mask_vector,
                prototype_images=np.zeros(
                    (self.max_length, 3, self.prototype_size,
                     self.prototype_size), dtype=np.float32),
            )

    def _parse_visdrone_annotation(self, annot_path):
        objects = []
        with open(annot_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(',')
                if len(parts) < 8:
                    continue
                bbox_left = int(float(parts[0]))
                bbox_top = int(float(parts[1]))
                bbox_width = int(float(parts[2]))
                bbox_height = int(float(parts[3]))
                score = int(float(parts[4]))
                category = int(float(parts[5]))
                truncation = int(float(parts[6]))
                occlusion = int(float(parts[7]))

                if category not in VISDRONE_VALID_IDS:
                    continue
                if truncation > 2 and occlusion > 1:
                    continue

                objects.append({
                    'x': bbox_left,
                    'y': bbox_top,
                    'w': bbox_width,
                    'h': bbox_height,
                    'score': score,
                    'class_id': category,
                    'truncation': truncation,
                    'occlusion': occlusion,
                })

        # Sort by truncation, occlusion, then limit to max_length
        objects.sort(key=lambda o: (o['truncation'], o['occlusion']))
        if len(objects) > self.max_length:
            objects = objects[:self.max_length]

        return objects

    def _generate_prompt(self, class_ids):
        if self.mode == 'train' or self.mode == 'aug_data':
            if random.random() < self.condition_dropout_prob:
                return ''

        class_names = [VISDRONE_ID2NAME[cid] for cid in class_ids]
        unique_names = list(dict.fromkeys(class_names))

        prompt = 'a drone-view image with '
        if len(unique_names) == 1:
            prompt += VISDRONE_DESCRIPTIONS[unique_names[0]]
        else:
            descs = [VISDRONE_DESCRIPTIONS[n] for n in unique_names]
            prompt += ', '.join(descs[:-1]) + ' and ' + descs[-1]
        return prompt

    def _generate_mask(self, bboxes, source_size, target_size):
        source_height, source_width = source_size
        target_height, target_width = target_size

        mask_list = []
        bbox_list = []
        mask_vector = np.zeros(self.max_length, dtype=np.float32)

        for i, bbox in enumerate(bboxes):
            if i >= self.max_length:
                break
            coords = np.array(bbox).reshape(4, 2)
            x_scaled = (coords[:, 0] * target_width / source_width).astype(int)
            y_scaled = (coords[:, 1] * target_height / source_height).astype(int)

            mask = np.zeros((target_height, target_width), dtype=np.uint8)
            pts = np.stack((x_scaled, y_scaled), axis=-1)
            cv2.fillPoly(mask, [pts], 1)
            mask_list.append(mask)
            bbox_list.append(pts.flatten())
            mask_vector[i] = 1

        while len(mask_list) < self.max_length:
            mask_list.append(np.zeros((target_height, target_width), dtype=np.uint8))
            bbox_list.append(np.zeros(8, dtype=np.float32))

        return np.stack(mask_list), np.stack(bbox_list).astype(np.float32), mask_vector

    def _get_category_conditions(self, class_ids, return_labels=False):
        category_conditions = []
        labels = []

        for cid in class_ids:
            embedding_idx = cid - 1  # class_id 1-10 -> embedding index 0-9
            embedding = self.category_embeddings[embedding_idx]
            category_conditions.append(embedding)
            labels.append(cid)

        while len(category_conditions) < self.max_length:
            category_conditions.append(np.zeros(768, dtype=np.float32))
            labels.append(-1)

        if return_labels:
            return np.stack(category_conditions), np.array(labels)
        return np.stack(category_conditions)

    def _load_prototypes(self, class_ids):
        """
        For each object, randomly select a prototype patch from its class library.
        Returns tensor of shape [max_length, 3, self.prototype_size, self.prototype_size].
        Padded slots are filled with zeros.
        """
        prototype_images = np.zeros(
            (self.max_length, 3, self.prototype_size, self.prototype_size),
            dtype=np.float32,
        )
        if not self.prototype_library:
            return prototype_images

        for i, cid in enumerate(class_ids):
            if i >= self.max_length:
                break
            if cid not in self.prototype_library:
                continue
            paths = self.prototype_library[cid]
            if not paths:
                continue
            proto_path = random.choice(paths)
            try:
                img = cv2.imread(proto_path)
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (self.prototype_size, self.prototype_size))
                img = (img.astype(np.float32) / 127.5) - 1.0
                prototype_images[i] = img.transpose(2, 0, 1)
            except Exception:
                continue

        return prototype_images


def _random_rotation(image, bboxes, degrees):
    if degrees == 0:
        return image, bboxes

    height, width = image.shape[:2]
    M = cv2.getRotationMatrix2D((width // 2, height // 2), degrees, 1.0)
    cos_angle = np.abs(M[0, 0])
    sin_angle = np.abs(M[0, 1])
    new_width = int(height * sin_angle + width * cos_angle)
    new_height = int(height * cos_angle + width * sin_angle)
    M[0, 2] += (new_width / 2) - (width / 2)
    M[1, 2] += (new_height / 2) - (height / 2)

    image_rot = cv2.warpAffine(image, M, (new_width, new_height))

    new_bboxes = []
    for bbox in bboxes:
        x_coords, y_coords = bbox
        points = np.array([[x, y] for x, y in zip(x_coords, y_coords)])
        ones = np.ones(shape=(len(points), 1))
        points_ones = np.hstack([points, ones])
        transformed = M.dot(points_ones.T).T
        new_bboxes.append((transformed[:, 0], transformed[:, 1]))

    return image_rot, new_bboxes


def _rotate_point(px, py, cx, cy, angle):
    rad = np.radians(angle)
    x_shifted = px - cx
    y_shifted = py - cy
    new_x = x_shifted * np.cos(rad) - y_shifted * np.sin(rad)
    new_y = x_shifted * np.sin(rad) + y_shifted * np.cos(rad)
    return new_x + cx, new_y + cy


def _crop_and_resize_rotated(image, angle, target_size=(512, 512)):
    height, width = image.shape[:2]
    corners = np.array([[0, 0], [0, height], [width, 0], [width, height]])
    corners_rot = np.array([
        _rotate_point(x, y, width // 2, height // 2, angle)
        for x, y in corners
    ])
    x_coords = corners_rot[:, 0]
    y_coords = corners_rot[:, 1]
    x_min, x_max = np.min(x_coords), np.max(x_coords)
    y_min, y_max = np.min(y_coords), np.max(y_coords)
    square_size = int(min(x_max - x_min, y_max - y_min))
    cx = int((x_min + x_max) // 2)
    cy = int((y_min + y_max) // 2)
    x1 = max(0, cx - square_size // 2)
    y1 = max(0, cy - square_size // 2)
    x2 = x1 + square_size
    y2 = y1 + square_size
    cropped = image[int(y1):int(y2), int(x1):int(x2)]
    if cropped.size == 0:
        return cv2.resize(image, target_size)
    return cv2.resize(cropped, target_size)


if __name__ == "__main__":
    ds = UAVDataset(
        image_dir='./datasets/VisDrone2019/images/train',
        annotation_dir='./datasets/VisDrone2019/annotations',
        mode='train',
        rotate_once=False,
    )
    print(f"Dataset size: {len(ds)}")
    for i in range(min(3, len(ds))):
        data = ds[i]
        print(f"[{i}] {data['filename']}: {data['txt'][:80]}...")
        print(f"  bboxes shape: {data['bboxes'].shape}")
        print(f"  masks shape: {data['mask_conditions'].shape}")
        print(f"  category shape: {data['category_conditions'].shape}")
        print(f"  mask_vector: {data['mask_vector']}")
