# AeroGen → UAVGen 适配指南

基于 AeroGen (CVPR 2025) 代码，实现 UAVGen 的三阶段改造：**焦点区域生成 (FRE-DP)** → **标签精修 (Label Refinement)** → **视觉原型条件 (VPC-DM)**。

---

## 环境安装

### 1. 创建 conda 环境

```bash
conda create -n aerogen python=3.12
conda activate aerogen
```

### 2. 安装 PyTorch（CUDA 12.8）

```bash
pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

### 3. 安装其他依赖

```bash
pip install -r requirements.txt
pip install scikit-learn ultralytics lightning-utilities  # 阶段一、二额外依赖 + Lightning 工具
```

### 4. 下载预训练模型

**原始 SD 1.5 权重**（从 [Hugging Face](https://huggingface.co/runwayml/stable-diffusion-v1-5) 下载）：

```bash
# 放入 ./ckpt/ 目录
wget https://huggingface.co/runwayml/stable-diffusion-v1-5/resolve/main/v1-5-pruned-emaonly.ckpt \
    -O ckpt/v1-5-pruned-emaonly.ckpt
```

**AeroGen 训练好的模型**（可选，从 [Hugging Face](https://huggingface.co/Sonetto702/AeroGen) 下载用于快速推理）：

```
ckpt/
├── v1-5-pruned-emaonly.ckpt      # 原始 SD 1.5 权重（必要）
├── aerogen_diorr_last.ckpt       # AeroGen 训练好的模型（可选）
└── clip/
    └── clip-vit-large-patch14/   # CLIP 模型 (HuggingFace 格式)
```

> 注意：对于无人机图像，直接使用原始 SD 1.5 权重 (`v1-5-pruned-emaonly.ckpt`) 而非遥感微调权重，因为 UAV 场景与遥感卫星图像有显著差异。

---

## 数据集准备

### VisDrone 数据集

下载 [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset)，按如下结构放置：

```
datasets/VisDrone2019/
├── images/
│   ├── train/          # 训练集图像 (.jpg)
│   └── val/            # 验证集图像 (.jpg)
├── annotations/        # 标注文件 (.txt)
│   ├── train/          # 格式: bbox_left,bbox_top,bbox_width,bbox_height,score,category,truncation,occlusion
│   └── val/
```

---

## 阶段一：FRE-DP（焦点区域生成管线）

> 不改扩散模型，通过 K-means 裁剪目标密集区域，让生成聚焦于小目标。

### 步骤 1.1：生成 VisDrone 类别 CLIP 嵌入

```bash
python scripts/generate_visdrone_embeddings.py \
    --output ./datasets/category_embeddings_visdrone.npy
```

输出：`datasets/category_embeddings_visdrone.npy` (10×768)

### 步骤 1.2：构建焦点区域（Focal Regions）

```bash
python tools/build_focal_regions.py \
    --images_dir datasets/VisDrone2019/images/train \
    --annotations_dir datasets/VisDrone2019/annotations \
    --output_dir datasets/VisDrone2019/focal_regions/train \
    --crop_size 512 \
    --min_objects 1
```

输出结构：

```
datasets/VisDrone2019/focal_regions/train/
├── images/          # 裁剪后的焦点区域图像
├── annotations/     # 调整后的标注文件
└── meta.json        # 剪切映射信息（用于回拼）
```

### 步骤 1.3：初始化权重并训练

```bash
# 初始化权重（将 SD 1.5 权重合并到 VisDrone 模型结构中）
python src/train/prepare_weight_r.py \
    --sd_weights ckpt/v1-5-pruned-emaonly.ckpt \
    --config configs/stable-diffusion/dual/v1-finetune-VisDrone.yaml \
    --output ckpt/sd15_ini_visdrone.ckpt

# 训练
python main.py \
    --base configs/stable-diffusion/dual/v1-finetune-VisDrone.yaml \
    -t \
    --pw ./ckpt/sd15_ini_visdrone.ckpt
```

### 步骤 1.4：推理（Focal 模式）

```bash
python src/inference/inference.py \
    --config configs/stable-diffusion/dual/v1-finetune-VisDrone.yaml \
    --ckpt ckpt/aerogen_visdrone_last.ckpt \
    --dataset_type uav \
    --focal_mode \
    --input_dir datasets/VisDrone2019/focal_regions/train/annotations \
    --meta_file datasets/VisDrone2019/focal_regions/train/meta.json \
    --originals_dir datasets/VisDrone2019/images/train \
    --output_dir results/focal_generated \
    --num_samples 2 \
    --guidance_scale 7.5
```

输出结构：

```
results/focal_generated/
├── patches/         # 生成的焦点 patch
│   ├── 0/           # 第 0 个样本
│   └── 1/           # 第 1 个样本
└── merged/          # 拼回整图的结果
```

### 阶段一新增文件

| 文件 | 说明 |
|------|------|
| `src/datasets/dataset_uav.py` | VisDrone 数据集适配器 |
| `tools/build_focal_regions.py` | K-means 聚类 + 裁剪 |
| `tools/merge_focal_regions.py` | Patch 回拼（带边缘羽化） |
| `configs/stable-diffusion/dual/v1-finetune-VisDrone.yaml` | VisDrone 训练配置 |
| `scripts/generate_visdrone_embeddings.py` | CLIP 类别嵌入生成 |

---

## 阶段二：Label Refinement（标签精修）

> 用预训练检测器修正生成图像的标注，替代简单的图像过滤。

### 前置条件：训练检测器

用 VisDrone 真实数据训练一个目标检测器（Faster R-CNN / YOLO 均可），保存权重。

### 步骤 2.1：估计类阈值（推荐）

在验证集上运行检测器，计算每类置信度分位数：

```bash
python tools/refine_synthetic_labels.py \
    --images_dir datasets/VisDrone2019/images/val \
    --annotations_dir datasets/VisDrone2019/annotations \
    --output_dir temp \
    --detector_ckpt ckpt/detector_visdrone.pth \
    --detector_type torchvision \
    --num_classes 10 \
    --estimate_thresholds \
    --val_images_dir datasets/VisDrone2019/images/val \
    --val_annotations_dir datasets/VisDrone2019/annotations \
    --thresholds_file results/thresholds.json
```

### 步骤 2.2：精修生成图像标签

```bash
python tools/refine_synthetic_labels.py \
    --images_dir results/focal_generated/patches/0 \
    --annotations_dir datasets/VisDrone2019/focal_regions/train/annotations \
    --output_dir results/refined \
    --detector_ckpt ckpt/detector_visdrone.pth \
    --detector_type torchvision \
    --num_classes 10 \
    --thresholds_file results/thresholds.json
```

### 步骤 2.3：集成到推理流程（一步完成）

```bash
python src/inference/inference.py \
    --config configs/stable-diffusion/dual/v1-finetune-VisDrone.yaml \
    --ckpt ckpt/aerogen_visdrone_last.ckpt \
    --dataset_type uav \
    --focal_mode \
    --input_dir datasets/VisDrone2019/focal_regions/train/annotations \
    --meta_file datasets/VisDrone2019/focal_regions/train/meta.json \
    --originals_dir datasets/VisDrone2019/images/train \
    --output_dir results/focal_generated \
    --refine \
    --detector_ckpt ckpt/detector_visdrone.pth \
    --thresholds_file results/thresholds.json
```

### Refinement 修正逻辑

| 修正类型 | 条件 | 操作 |
|----------|------|------|
| Missed | layout 有目标但无检测匹配 | 删除该标签 |
| False | 检测器发现但无 layout 匹配 + 置信度 ≥ β | 新增标签 |
| Misaligned | 有匹配但位置/类别偏差 + 置信度 ≥ γ | 用检测框替换 |

### 阶段二新增文件

| 文件 | 说明 |
|------|------|
| `tools/refine_synthetic_labels.py` | 标签精修核心（支持 torchvision/yolo/mmdet 后端） |

### 阶段一、二修改文件

| 文件 | 说明 |
|------|------|
| `src/inference/inference.py` | 增加 `--focal_mode`、`--refine`、`--dataset_type uav` 参数 |

---

## 阶段三：Visual Prototype Condition（视觉原型条件）

> 将高质量目标外观原型注入扩散模型，增强小目标生成的清晰度和一致性。

### 步骤 3.1：提取 Visual Prototypes

用检测器从训练集中提取每类的高质量目标 patch：

```bash
python tools/build_visual_prototypes.py \
    --images_dir datasets/VisDrone2019/images/train \
    --annotations_dir datasets/VisDrone2019/annotations \
    --detector_ckpt ckpt/detector_visdrone.pth \
    --detector_type torchvision \
    --num_classes 10 \
    --output_dir datasets/VisDrone2019/prototypes \
    --prototype_size 128 \
    --max_per_class 10 \
    --iou_threshold 0.7
```

输出结构：

```
datasets/VisDrone2019/prototypes/
├── pedestrian/
│   ├── prototype_0.jpg
│   ├── prototype_1.jpg
│   └── ...
├── car/
│   └── ...
├── ...
└── meta.json
```

### 步骤 3.2：初始化权重并训练

```bash
# 初始化权重
python src/train/prepare_weight_r.py \
    --sd_weights ckpt/v1-5-pruned-emaonly.ckpt \
    --config configs/stable-diffusion/dual/v1-finetune-VisDrone-prototype.yaml \
    --output ckpt/sd15_ini_visdrone_proto.ckpt

# 训练（含 Prototype 条件）
python main.py \
    --base configs/stable-diffusion/dual/v1-finetune-VisDrone-prototype.yaml \
    -t \
    --pw ./ckpt/sd15_ini_visdrone_proto.ckpt
```

### 步骤 3.3：推理

```bash
python src/inference/inference.py \
    --config configs/stable-diffusion/dual/v1-finetune-VisDrone-prototype.yaml \
    --ckpt ckpt/aerogen_visdrone_proto_last.ckpt \
    --dataset_type uav \
    --input_dir datasets/VisDrone2019/focal_regions/train/annotations \
    --output_dir results/prototype_generated
```

### 架构变更说明

原 RBoxEncoder 条件：
```
[CLIP text (768)] + [Fourier bbox (128)] → MLP → 768
```

新增 RBoxEncoderWithPrototype 条件：
```
[CLIP text (768)] + [Fourier bbox (128)] + [Prototype embedding (768)] → MLP → 768
```

Prototype 编码器：轻量 CNN（4层 stride-2 卷积 + GlobalAvgPool + Linear → 768维）

### 阶段三新增文件

| 文件 | 说明 |
|------|------|
| `tools/build_visual_prototypes.py` | 提取高质量 prototype patch |
| `bldm/prototype_encoder.py` | PrototypeImageEncoder (CNN→768) + PrototypeLayoutEncoder |
| `configs/stable-diffusion/dual/v1-finetune-VisDrone-prototype.yaml` | 含 prototype 的训练配置 |

### 阶段三修改文件

| 文件 | 说明 |
|------|------|
| `bldm/condition_encoder.py` | 新增 `RBoxEncoderWithPrototype`；原有类增加兼容参数 |
| `bldm/bldm_dual.py` | `get_input` 提取 prototype；`apply_model` 编码并注入；`configure_optimizers` 包含 prototype_encoder |
| `src/datasets/dataset_uav.py` | 新增 `prototypes_dir` 参数和 `_load_prototypes()` 方法 |

---

## 快速验证

```bash
# 验证安装
python src/inference/inference.py

# 验证 VisDrone 数据集加载
python -c "from src.datasets.dataset_uav import UAVDataset; \
    ds = UAVDataset('./datasets/VisDrone2019/images/train', './datasets/VisDrone2019/annotations', mode='train'); \
    print(f'Dataset: {len(ds)} samples'); print(ds[0].keys())"
```

---

## 完整数据流

```
VisDrone 数据 → UAVDataset → {jpg, bboxes, masks, category_embeddings, prototype_images}
    │
    ├── 阶段一: FRE-DP
    │   build_focal_regions → 裁剪密集区域 → 训练/生成 focal patches → merge_focal_regions → 整图
    │
    ├── 阶段二: Label Refinement
    │   生成图 + layout → 检测器推理 → IoU 匹配 → 修正标签 → refined annotations
    │
    └── 阶段三: VPC-DM
        build_visual_prototypes → prototype 库 → PrototypeImageEncoder → 嵌入注入 RBoxEncoder → 扩散模型
```

---

## 配置对照

| 配置 | 条件编码器 | Prototype | 数据集 | 说明 |
|------|-----------|-----------|--------|------|
| `v1-finetune-DIOR-R.yaml` | RBoxEncoder | 无 | DIOR-R | 原始 AeroGen |
| `v1-finetune-VisDrone.yaml` | RBoxEncoder | 无 | VisDrone | 阶段一 |
| `v1-finetune-VisDrone-prototype.yaml` | RBoxEncoderWithPrototype | 有 | VisDrone | 阶段三 |

## 文件清单

| 类型 | 文件数 | 列表 |
|------|--------|------|
| 新增 | 9 | `dataset_uav.py`, `build_focal_regions.py`, `merge_focal_regions.py`, `refine_synthetic_labels.py`, `build_visual_prototypes.py`, `prototype_encoder.py`, `generate_visdrone_embeddings.py`, `v1-finetune-VisDrone.yaml`, `v1-finetune-VisDrone-prototype.yaml` |
| 修改 | 4 | `inference.py`, `condition_encoder.py`, `bldm_dual.py`, `dataset_uav.py` |
