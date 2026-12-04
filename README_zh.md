# BrainLEAP

## Brain Atlases Are Spatial Tokenizers for fMRI Foundation Models

[![GitHub Repository](https://img.shields.io/badge/GitHub-Repository-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/OneMore1/BrainLEAP) [![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-Models-007ACC?style=flat-square&logo=huggingface&logoColor=FFD21E)](https://huggingface.co/OneMore1/BrainLEAP)

脑图谱决定如何将体素信号聚合为区域时间序列。BrainLEAP将这一定义也作为模型输入：每个区域信号与其空间支持编码配对，通过同一记录的多atlas观测学习共享表示。

![BrainLEAP概览：atlas观测、空间支持编码与共享模型](assets/overview.png)

[英文首页](README.md) | [模型结构](docs/model.md) | [数据格式](docs/data.md) | [RBF编码](docs/geometry.md) | [预训练](docs/training.md) | [下游预测](docs/downstream.md)

## 快速开始

下载或克隆本仓库后，创建独立Python环境，安装与你的硬件匹配的PyTorch和torchvision，然后运行：

```bash
cd BrainLEAP
python -m pip install -e ".[dev]"
python quickstart/quickstart_smoke.py --work-dir outputs/quickstart --device cpu
```

示例使用合成数据和小模型，依次完成空间支持编码、短预训练、特征提取、回归/分类读出以及跨atlas推理。主实验模型的结构配置为`configs/brainleap.yaml`：12层、12头、768维，RBF支持编码为128维，包含4个register tokens。

模型权重和配套 RBF/PCA 变换：[Hugging Face](https://huggingface.co/OneMore1/BrainLEAP/tree/8e95123cc153329ff7fc79e2e73799653071e1fa)。

## 数据与空间支持

输入为区域时间序列、对应的空间支持编码和CSV清单。信号与编码必须具有一致的ROI标签顺序，同一窗口的不同atlas观测使用同一个`record_id`，参与者不能跨训练、验证和测试划分。

```bash
brainleap-geometry encode --atlas data/atlas_a.nii.gz --transform checkpoints/rbf_transform.npz --out data/atlas_a_ge.npz
```

RBF编码由atlas掩膜计算，不使用fMRI信号。主模型使用256个共享anchors和6/12/24-mm带宽，再进行标准化和128维PCA投影。应用已有模型时使用其对应的固定变换；新atlas不重新拟合anchors、标准化参数或PCA。

## 预训练

```bash
torchrun --standalone --nproc_per_node=4 -m brainleap.training --config configs/pretrain.yaml --manifest data/main_pretrain.csv --output outputs/pretrain --device cuda
```

主模型训练数据共 47,943 个训练窗口。每个 ROI 的完整窗口先按时间缩放到 [-1, 1]，再裁剪和增强，最后对每个视图做 z-score。训练 160 轮，使用末轮权重。学习率计划见[预训练说明](docs/training.md)，权重和配套 RBF 变换的获取方式见[模型文件说明](docs/paper_reproduction.md)。

## 下游预测

```bash
brainleap-extract --config configs/brainleap.yaml --manifest data/downstream.csv --checkpoint checkpoints/brainleap.pth --output outputs/features --device cuda
brainleap-probe --features outputs/features --atlas atlas_a --task regression --label-col age --output outputs/age
```

特征标准化器和线性读出只在训练集拟合，验证集选正则参数，测试集报告结果。CLS特征每个窗口为768维；`--representation roi`可导出逐ROI的时间池化特征。

这些命令演示冻结读出和跨图谱迁移。复现论文中的具体基准结果时，请使用该任务规定的队列、划分、正则参数网格和评分指标。

每个 ROI 独立沿时间轴做 z-score：预训练时对增强后的每个视图做一次，冻结提取时对每个输入窗口做一次。提取时不做随机增强。

跨atlas推理保持编码器、源atlas的标准化器和读出不变：

```bash
brainleap-predict --features outputs/target_features --readout outputs/age/readout.npz --label-col age --output outputs/transfer --split test
```

## 仓库范围与测试

本仓库维护 RBF 空间支持构建、主模型预训练/加载、特征提取和读出。运行 CPU 测试使用 `python -m pytest -q`。
