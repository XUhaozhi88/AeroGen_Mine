# AeroGen 安装指南

## 环境配置

### Pip 环境

```bash
# 创建虚拟环境 (推荐 Python 3.10+)
conda create -n aerogen python=3.10
conda activate aerogen

# 安装 PyTorch (根据你的 CUDA 版本选择)
pip install torch>=2.4.0 torchvision>=0.19.0

# 安装其他依赖
pip install -r requirements.txt
```

## 下载预训练模型

从 Hugging Face 下载预训练模型：
https://huggingface.co/Sonetto702/AeroGen

将下载的模型文件放入 `./ckpt/` 目录。

## 验证安装

运行推理测试：

```bash
python src/inference/inference.py
```

## 训练数据准备

参考 `./datasets/README.md` 准备 DIOR-R 数据集。

## 训练模型

```bash
python src/train/prepare_weight_r.py
bash configs/stable-diffusion/dual/train_r.sh
```