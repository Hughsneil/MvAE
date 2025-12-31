"""
MvAE: 基于多视图自动编码器（MvAE）的单细胞数据分析工具包
核心功能：多视图数据预处理、注意力机制自编码器、模型训练与评估
"""

# 暴露核心模块的关键接口（简化外部导入）
from .utils import set_seed
from .data import load_and_preprocess_multi_view, load_and_preprocess_single_view
from .models import ImprovedMultiViewAutoencoder, SingleViewAutoencoder, FeatureLevelAttention
from .losses import multi_view_loss, single_view_loss
from .train import train_model_self_attention, train_single_view_model

# 定义包版本
__version__ = "0.1.0"
# 定义作者
__author__ = "threewater-dot"