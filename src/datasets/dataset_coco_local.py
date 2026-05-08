import os
import cv2
import numpy as np
import random
import json
from torch.utils.data import Dataset

max_length = 15


class COCODatasetLocal(COCODataset):
    def __init__(
        self,
        annotation_file,
        image_root,
        resolution=512,
        mask_size=64,
        mode='train',
        rotate_once=False,
        rotate_twice=False,
        category_map=None,
        descriptions=None,
        category_embeddings_path='./datasets/category_embeddings.npy',
        local_text_prob=1.0,
    ):
        super().__init__(
            annotation_file, image_root, resolution, mask_size, mode,
            rotate_once, rotate_twice, category_map, descriptions, category_embeddings_path
        )
        self.local_text_prob = local_text_prob

    def _generate_prompt(self, class_names):
        if self.mode == 'train':
            if random.random() < self.condition_dropout_prob:
                return ''

        unique_class_names = list(set(class_names))
        prompt = 'an aerial image with '
        if len(unique_class_names) == 1:
            prompt += self.descriptions.get(unique_class_names[0], unique_class_names[0])
        else:
            prompt += ', '.join([self.descriptions.get(name, name) for name in unique_class_names[:-1]]) \
                      + ' and ' + self.descriptions.get(unique_class_names[-1], unique_class_names[-1])
        return prompt

    def _generate_local_texts(self, class_names, bboxes, image_size):
        local_texts = []
        width, height = image_size

        for class_name, bbox in zip(class_names, bboxes):
            if len(bbox[0]) >= 4:
                x_coords = [max(0, min(width-1, x)) for x in bbox[0]]
                y_coords = [max(0, min(height-1, y)) for y in bbox[1]]
                
                x_center = np.mean(x_coords)
                y_center = np.mean(y_coords)
                x_center_pct = x_center / width
                y_center_pct = y_center / height

                desc = self.descriptions.get(class_name, class_name)
                
                text_templates = [
                    f"a {desc}",
                    f"a {desc} at position ({x_center_pct:.2f}, {y_center_pct:.2f})",
                    f"{desc} in the image",
                    desc,
                ]
                selected_text = random.choice(text_templates)
                local_texts.append(selected_text)
            else:
                local_texts.append(self.descriptions.get(class_name, class_name))

        return local_texts

    def _generate_global_text(self, class_names):
        if self.mode == 'train' and random.random() < self.condition_dropout_prob:
            return ''

        unique_class_names = list(set(class_names))
        prompt = 'an aerial image with '
        if len(unique_class_names) == 1:
            prompt += self.descriptions.get(unique_class_names[0], unique_class_names[0])
        else:
            prompt += ', '.join([self.descriptions.get(name, name) for name in unique_class_names[:-1]]) \
                      + ' and ' + self.descriptions.get(unique_class_names[-1], unique_class_names[-1])
        return prompt

    def __getitem__(self, idx):
        image_id = self.valid_image_ids[idx]
        image_info = self.images[image_id]
        filename = image_info['file_name']

        image_path = os.path.join(self.image_root, filename)
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, self.resolution)
        original_h, original_w = image.shape[:2]

        annotations = self.image_annotations.get(image_id, [])
        bboxes, class_names = self._parse_annotations(annotations, original_w, original_h)

        global_text = self._generate_global_text(class_names)
        
        if random.random() < self.local_text_prob:
            local_texts = self._generate_local_texts(class_names, bboxes, (original_w, original_h))
        else:
            local_texts = [''] * len(class_names)

        prompt = global_text

        image_resized, bboxes_resized = self._resize_image_and_bboxes(
            image, bboxes, target_size=(512, 512)
        )

        if self.rotate_once or self.rotate_twice:
            angle = random.choice([0, 90, 180, 270])
            rot_image, rot_bboxes = self._random_rotation(image_resized, bboxes_resized, angle)
            if self.rotate_twice:
                angle = random.uniform(-15, 15)
                rot_image, rot_bboxes = self._random_rotation(rot_image, rot_bboxes, angle)
        else:
            rot_image, rot_bboxes = image_resized, bboxes_resized

        if self.rotate_twice:
            height, width = rot_image.shape[:2]
            corners = np.array([[0, 0], [0, height], [width, 0], [width, height]])
            corners_rotated = np.array([
                self._rotate_point(x, y, width // 2, height // 2, angle)
                for x, y in corners
            ])
            rot_image = self._crop_and_resize(rot_image, corners_rotated, target_size=(512, 512))

        mask_conditions, rot_bboxes, mask_vector = self._generate_mask(
            rot_bboxes, self.resolution, self.mask_size
        )
        category_conditions = self._get_category_conditions(class_names)

        return dict(
            jpg=rot_image,
            filename=filename,
            txt=prompt,
            txt_local=local_texts,
            mask_conditions=mask_conditions,
            bboxes=rot_bboxes,
            category_conditions=category_conditions,
            mask_vector=mask_vector
        )


class COCODataset(Cataset):
    def __init__(
        self,
        annotation_file,
        image_root,
        resolution=512,
        mask_size=64,
        mode='train',
        rotate_once=False,
        rotate_twice=False,
        category_map=None,
        descriptions=None,
        category_embeddings_path='./datasets/category_embeddings.npy'
    ):
        self.annotation_file = annotation_file
        self.image_root = image_root
        self.resolution = (resolution, resolution)
        self.mask_size = (mask_size, mask_size)
        self.rotate_once = rotate_once
        self.rotate_twice = rotate_twice
        self.mode = mode
        self.condition_dropout_prob = 0.1

        if category_map is None:
            self.category = {
                "airplane": 0, "airport": 1, "baseballfield": 2, "basketballcourt": 3, "bridge": 4,
                "chimney": 5, "dam": 6, "Expressway-Service-area": 7, "Expressway-toll-station": 8,
                "golffield": 9, "groundtrackfield": 10, "harbor": 11, "overpass": 12, "ship": 13,
                "stadium": 14, "storagetank": 15, "tenniscourt": 16, "trainstation": 17, "vehicle": 18,
                "windmill": 19
            }
        else:
            self.category = category_map

        if descriptions is None:
            self.descriptions = {
                "airplane": "airplane parked on the ground",
                "airport": "busy airport",
                "baseballfield": "green baseball field",
                "basketballcourt": "outdoor basketball court",
                "bridge": "long bridge",
                "chimney": "tall chimney",
                "dam": "large dam",
                "Expressway-Service-area": "crowded expressway service area",
                "Expressway-toll-station": "busy expressway toll station",
                "golffield": "well-maintained golf field",
                "groundtrackfield": "athletic ground track field",
                "harbor": "bustling harbor",
                "overpass": "elevated overpass",
                "ship": "ship on the water",
                "stadium": "large stadium",
                "storagetank": "industrial storage tank",
                "tenniscourt": "clay tennis court",
                "trainstation": "crowded train station",
                "vehicle": "vehicle on the road",
                "windmill": "rotating windmill"
            }
        else:
            self.descriptions = descriptions

        self.category_embeddings = np.load(category_embeddings_path)

        self._load_coco_annotations()

    def _load_coco_annotations(self):
        with open(self.annotation_file, 'r') as f:
            self.coco_data = json.load(f)

        self.images = {img['id']: img for img in self.coco_data['images']}
        self.categories = {cat['id']: cat for cat in self.coco_data['categories']}
        self.cat_id_to_name = {cat['id']: cat['name'] for cat in self.coco_data['categories']}

        self.image_annotations = {}
        for ann in self.coco_data['annotations']:
            img_id = ann['image_id']
            if img_id not in self.image_annotations:
                self.image_annotations[img_id] = []
            self.image_annotations[img_id].append(ann)

        self.valid_image_ids = list(self.images.keys())

    def __len__(self):
        return len(self.valid_image_ids)

    def __getitem__(self, idx):
        image_id = self.valid_image_ids[idx]
        image_info = self.images[image_id]
        filename = image_info['file_name']

        image_path = os.path.join(self.image_root, filename)
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, self.resolution)
        original_h, original_w = image.shape[:2]

        annotations = self.image_annotations.get(image_id, [])
        bboxes, class_names = self._parse_annotations(annotations, original_w, original_h)

        prompt = self._generate_prompt(class_names)

        image_resized, bboxes_resized = self._resize_image_and_bboxes(
            image, bboxes, target_size=(512, 512)
        )

        if self.rotate_once or self.rotate_twice:
            angle = random.choice([0, 90, 180, 270])
            rot_image, rot_bboxes = self._random_rotation(image_resized, bboxes_resized, angle)
            if self.rotate_twice:
                angle = random.uniform(-15, 15)
                rot_image, rot_bboxes = self._random_rotation(rot_image, rot_bboxes, angle)
        else:
            rot_image, rot_bboxes = image_resized, bboxes_resized

        if self.rotate_twice:
            height, width = rot_image.shape[:2]
            corners = np.array([[0, 0], [0, height], [width, 0], [width, height]])
            corners_rotated = np.array([
                self._rotate_point(x, y, width // 2, height // 2, angle)
                for x, y in corners
            ])
            rot_image = self._crop_and_resize(rot_image, corners_rotated, target_size=(512, 512))

        mask_conditions, rot_bboxes, mask_vector = self._generate_mask(
            rot_bboxes, self.resolution, self.mask_size
        )
        category_conditions = self._get_category_conditions(class_names)

        return dict(
            jpg=rot_image,
            filename=filename,
            txt=prompt,
            mask_conditions=mask_conditions,
            bboxes=rot_bboxes,
            category_conditions=category_conditions,
            mask_vector=mask_vector
        )

    def _parse_annotations(self, annotations, original_w, original_h):
        bboxes = []
        class_names = []

        for ann in annotations:
            cat_id = ann['category_id']
            class_name = self.cat_id_to_name.get(cat_id, None)
            if class_name is None:
                continue
            class_names.append(class_name)

            if 'segmentation' in ann and ann['segmentation']:
                segmentation = ann['segmentation'][0]
                if len(segmentation) >= 8:
                    x_coords = segmentation[0::2]
                    y_coords = segmentation[1::2]
                    bboxes.append((x_coords, y_coords))
            elif 'bbox' in ann:
                x, y, w, h = ann['bbox']
                x_coords = [x, x + w, x + w, x]
                y_coords = [y, y, y + h, y + h]
                bboxes.append((x_coords, y_coords))
            elif 'rotated_bbox' in ann:
                rotated_bbox = ann['rotated_bbox']
                cx, cy, w, h, angle = rotated_bbox
                angle_rad = np.radians(angle)
                cos_a = np.cos(angle_rad)
                sin_a = np.sin(angle_rad)
                dx = np.array([-w/2, w/2, w/2, -w/2])
                dy = np.array([-h/2, -h/2, h/2, h/2])
                x_coords = cx + dx * cos_a - dy * sin_a
                y_coords = cy + dx * sin_a + dy * cos_a
                bboxes.append((x_coords, y_coords))

        return bboxes, class_names

    def _resize_image_and_bboxes(self, image, bboxes, target_size=(512, 512)):
        original_size = (image.shape[1], image.shape[0])
        image_resized = cv2.resize(image, target_size)

        scale_x = target_size[1] / original_size[0]
        scale_y = target_size[0] / original_size[1]

        resized_bboxes = []
        for bbox in bboxes:
            x_coords = np.array(bbox[0]) * scale_x
            y_coords = np.array(bbox[1]) * scale_y
            resized_bboxes.append((x_coords, y_coords))

        return image_resized, resized_bboxes

    def _random_rotation(self, image, bboxes, degrees):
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
            points = np.array([[x, y] for x, y in zip(bbox[0], bbox[1])])
            ones = np.ones(shape=(len(points), 1))
            points_ones = np.hstack([points, ones])
            transformed_points = M.dot(points_ones.T).T
            new_x_coords = transformed_points[:, 0]
            new_y_coords = transformed_points[:, 1]
            new_bboxes.append((new_x_coords, new_y_coords))

        return image_rot, new_bboxes

    def _rotate_point(self, px, py, cx, cy, angle):
        rad = np.radians(angle)
        x_shifted = px - cx
        y_shifted = py - cy
        new_x = x_shifted * np.cos(rad) - y_shifted * np.sin(rad)
        new_y = x_shifted * np.sin(rad) + y_shifted * np.cos(rad)
        return new_x + cx, new_y + cy

    def _calculate_max_square(self, corners):
        x_coords = corners[:, 0]
        y_coords = corners[:, 1]
        x_min, x_max = np.min(x_coords), np.max(x_coords)
        y_min, y_max = np.min(y_coords), np.max(y_coords)
        square_size = int(min(x_max - x_min, y_max - y_min))
        square_center_x = int((x_min + x_max) // 2)
        square_center_y = int((y_min + y_max) // 2)
        x_min_square = max(0, square_center_x - square_size // 2)
        y_min_square = max(0, square_center_y - square_size // 2)
        x_max_square = x_min_square + square_size
        y_max_square = y_min_square + square_size
        return x_min_square, y_min_square, x_max_square, y_max_square

    def _crop_and_resize(self, image, corners, target_size=(512, 512)):
        x_min_square, y_min_square, x_max_square, y_max_square = self._calculate_max_square(corners)
        image_cropped = image[int(y_min_square):int(y_max_square), int(x_min_square):int(x_max_square)]

        if image_cropped.size == 0:
            raise ValueError("Cropped image is empty. Check the bounding box coordinates.")

        image_resized = cv2.resize(image_cropped, target_size)
        return image_resized

    def _generate_mask(self, bboxes, source_size, target_size):
        source_height, source_width = (512, 512)
        target_height, target_width = target_size

        mask_list = []
        bbox_list = []
        mask_vector = np.zeros(max_length, dtype=np.float32)

        for i, bbox in enumerate(bboxes):
            if i >= max_length:
                break
            x_coords, y_coords = bbox
            x_coords_scaled = (np.array(x_coords) * target_width / source_width).astype(int)
            y_coords_scaled = (np.array(y_coords) * target_height / source_height).astype(int)

            mask = np.zeros((target_height, target_width), dtype=np.uint8)
            cv2.fillPoly(mask, [np.stack((x_coords_scaled, y_coords_scaled), axis=-1)], 1)
            mask_list.append(mask)
            bbox_list.append(np.stack((x_coords_scaled, y_coords_scaled), axis=-1).flatten())
            mask_vector[i] = 1

        while len(mask_list) < max_length:
            mask_list.append(np.zeros((target_height, target_width), dtype=np.uint8))
            bbox_list.append(np.zeros(8, dtype=int))

        return np.stack(mask_list), np.stack(bbox_list), mask_vector

    def _get_category_conditions(self, class_names):
        category_conditions = []
        for class_name in class_names:
            category_index = self.category.get(class_name, 0)
            category_embedding = self.category_embeddings[category_index]
            category_conditions.append(category_embedding)

        if len(category_conditions) > max_length:
            category_conditions = category_conditions[:max_length]

        while len(category_conditions) < max_length:
            category_conditions.append(np.zeros(768))

        return np.stack(category_conditions)

    def _generate_prompt(self, class_names):
        if self.mode == 'train':
            if random.random() < self.condition_dropout_prob:
                return ''

        unique_class_names = list(set(class_names))
        prompt = 'an aerial image with '
        if len(unique_class_names) == 1:
            prompt += self.descriptions.get(unique_class_names[0], unique_class_names[0])
        else:
            prompt += ', '.join([self.descriptions.get(name, name) for name in unique_class_names[:-1]]) \
                      + ' and ' + self.descriptions.get(unique_class_names[-1], unique_class_names[-1])
        return prompt


if __name__ == "__main__":
    annotation_file = './datasets/annotations/instances_train.json'
    image_root = './datasets/images/train'
    resolution = 512
    mask_size = 64

    dataset = COCODatasetLocal(
        annotation_file,
        image_root,
        resolution,
        mask_size,
        mode='train'
    )

    for idx in range(len(dataset)):
        data = dataset[idx]
        print(data['filename'], data['txt'])
        print('Local texts:', data['txt_local'])