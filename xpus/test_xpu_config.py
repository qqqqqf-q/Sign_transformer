import torch
import os

# 简化的XPU测试配置
def get_xpu_device():
    """获取XPU设备"""
    if torch.xpu.is_available():
        device = torch.device("xpu")
        print(f"检测到Intel XPU设备: {torch.xpu.get_device_name(0)}")
        props = torch.xpu.get_device_properties(0)
        print(f"XPU显存: {props.total_memory / 1024**3:.1f} GB")
        return device
    else:
        print("未检测到XPU设备，使用CPU")
        return torch.device("cpu")

# 测试配置
BATCH_SIZES = [16, 32]  # 测试的批次大小
NUM_WARMUP = 5         # 预热迭代次数
NUM_TEST = 20          # 测试迭代次数
IMG_SIZE = 224         # 图像尺寸

# ViT配置 (轻量版本适合测试)
VIT_CONFIG = {
    'img_size': 224,
    'patch_size': 16,
    'embed_dim': 384,      # 减小embedding维度
    'num_heads': 6,        # 减少attention头
    'num_layers': 6,       # 减少transformer层数
    'num_classes': 1000,
    'dropout': 0.1
}