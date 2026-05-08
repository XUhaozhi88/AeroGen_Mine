# AeroGen 环境安装指南

## 环境要求

- Python 3.12
- CUDA 12.4
- PyTorch 2.5.1

## 安装步骤

### 1. 创建 conda 环境

```bash
conda create -n aerogen python=3.12
conda activate aerogen
```

### 2. 安装 PyTorch（CUDA 12.4）

```bash
pip install torch==2.5.1+cu124 torchvision==0.20.1+cu124 --index-url https://download.pytorch.org/whl/cu124
```

### 3. 安装其他依赖

```bash
pip install -r requirements.txt
```

### 4. 下载预训练模型

从 [Hugging Face](https://huggingface.co/Sonetto702/AeroGen) 下载预训练权重，放入 `./ckpt/` 目录。

## 验证安装

```bash
# 快速生成测试
python src/inference/inference.py
```

生成结果保存在 `./demo/img/` 目录。
