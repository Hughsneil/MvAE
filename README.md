# MvAE
1. Introduction
Multi-view Autoencoder of gene local network Energy for scRNA-seq data augmentation
we introduce a novel data augmentation framework—Multi-view Autoencoder of gene local network Energy (MvAE). This method integrates two complementary sources of information: raw gene expression profiles and gene “activity levels” derived from a local network energy model. By jointly learning from these two views, the model generates higher-quality representations that more faithfully reflect the true biological state of each cell.


<img width="3107" height="2152" alt="未命名绘图 drawio" src="https://github.com/user-attachments/assets/d0c4c456-3ee7-40ec-aa61-30aec0669472" />
2. Installation

2.1 Dependencies
2.1 系统与依赖
系统：Windows 10+/Linux/Ubuntu 18.04+
Python 版本：3.7-3.9
核心依赖：
bash
运行
# 创建环境并安装依赖
conda create -n mvae_env python=3.8
conda activate mvae_env
# 安装PyTorch（根据GPU选择CUDA版本，无GPU则用CPU版）
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
# 安装其他依赖
pip install numpy pandas scikit-learn matplotlib pillow
三、项目文件说明（对应仓库结构）
plaintext
MvAE/
├── __init__.py           # 包初始化文件（标识为Python模块）
├── data.py               # 数据预处理+加载逻辑（含原始数据读取、模态对齐、Dataset封装）
├── losses.py             # 模型损失函数定义（含VAE的重建损失、KL散度损失、多模态损失）
├── models.py             # 模型核心代码（包含：多模态编码器、解码器、潜空间融合、MvAE整体类）
├── train.py              # 训练逻辑（含训练循环、参数优化、权重保存）
├── utils.py              # 工具函数（日志记录、结果可视化、指标计算）
├── main.py               # 项目主入口（一键启动“数据加载→模型初始化→训练→推理”流程）
├── ablation_experiment.py # 消融实验脚本（测试不同模块/参数的效果）
└── README.md             # 仓库说明文档
四、快速上手
4.1 数据准备
数据格式要求：
需准备至少 2 种模态数据（如 “文本文件 + 图像文件夹”），按样本 ID对齐（如文本文件中sample_id=001对应图像文件001.jpg）。
配置数据路径：
打开data.py，修改 “数据读取路径” 参数：
python
运行
# data.py 中修改
RAW_TEXT_PATH = "./your_raw_data/text.csv"  # 替换为你的文本数据路径
RAW_IMAGE_PATH = "./your_raw_data/images/"  # 替换为你的图像数据路径
PROCESSED_DATA_SAVE_PATH = "./processed_data.pkl"  # 预处理后数据保存路径
4.2 模型训练
通过main.py一键启动训练（也可单独运行train.py）：
（可选）修改训练参数：
打开main.py，调整核心参数：
python
运行
# main.py 中修改
BATCH_SIZE = 32          # 批次大小（GPU显存不足则改16）
LEARNING_RATE = 1e-3     # 学习率
NUM_EPOCHS = 100         # 训练轮数
LATENT_DIM = 128         # 共享潜空间维度
MODAL_TYPES = ["text", "image"]  # 启用的模态
SAVE_WEIGHT_PATH = "./mvae_best.pth"  # 训练权重保存路径
启动训练：
bash
运行
python main.py
训练过程中，日志（损失值、模态重建效果）会通过utils.py的可视化函数输出到控制台，权重会自动保存到SAVE_WEIGHT_PATH。



