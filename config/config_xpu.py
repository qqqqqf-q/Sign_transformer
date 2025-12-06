import torch
import os
from utils.logger import get_config_logger

logger = get_config_logger()

# 全局单例控制 - 确保整个程序运行期间只打印一次
class _ConfigPrintControl:
    _instance = None
    printed = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

_print_control = _ConfigPrintControl()

# 设备配置 - Intel Arc XPU
if torch.xpu.is_available():
    DEVICE = torch.device("xpu")
    # Arc显卡特定优化设置
    DEVICE_NAME = torch.xpu.get_device_name(0)
    XPU_MEMORY = torch.xpu.get_device_properties(0).total_memory / 1024**3
else:
    DEVICE = torch.device("cpu")
    DEVICE_NAME = "CPU (XPU不可用)"
    XPU_MEMORY = 0

# 模型架构参数 - Arc A750优化
D_MODEL = 128
N_HEAD = 4
NUM_ENCODER_LAYERS = 3
DIM_FEEDFORWARD = 384
DROPOUT = 0.5
NUM_CLASSES = 3

CNN_OUT_CHANNELS = 64

# 数据配置 - Arc A750优化
SEQUENCE_LENGTH = 80
# Arc显卡批次大小优化 - 降低批次大小避免内存问题
BATCH_SIZE = 64 if XPU_MEMORY >= 8.0 else 32
NUM_WORKERS = 0  # 减少内存使用
VALIDATION_SPLIT = 0.2

SEQUENCE_STRIDE = 20
PREDICTION_HORIZON = 8
LABEL_SMOOTHING = 0.1

DATA_DOWNLOAD_DIR = "sign_transformer/binance_data"
SYMBOLS = ["BNBUSDT", 'BTCUSDT', "XRPUSDT", "ETHUSDT"]
KLINE_INTERVAL = "1h"
START_DATE = "2023-01-01"
END_DATE = "2024-12-31"
PROFIT_THRESHOLD = 0.01
LOSS_THRESHOLD = 0.01

MAX_THREADS = 8  # Arc显卡优化的线程数
MIN_BATCH_SIZE = 1000
SEQUENCE_CREATION_THREADS = MAX_THREADS
CHUNK_SIZE = 10000
USE_MEMORY_MAPPING = True

# 训练参数 - Arc优化
LEARNING_RATE = 1e-4
EPOCHS = 70
WEIGHT_DECAY = 1e-5

MAX_LR_MULTIPLIER = 10
PCT_START = 0.3
DIV_FACTOR = 25.0
FINAL_DIV_FACTOR = 1e4
ANNEAL_STRATEGY = 'cos'

# 混合精度训练 - Arc A系列特殊配置
USE_AMP = True
AMP_OPT_LEVEL = "O1"
# Arc A系列显卡不建议使用GradScaler
USE_GRAD_SCALER = False

# 早停和监控
EARLY_STOPPING_PATIENCE = 15
EARLY_STOPPING_MIN_DELTA = 0.001
OVERFITTING_WINDOW = 8

# 文件路径配置
TRAINING_CSV_PATH = "sign_transformer/training_data_v3.csv"
MODEL_SAVE_PATH = "sign_transformer/transformer_model_v3.pth"
SCALER_PATH = "sign_transformer/data_scaler_v3.pkl"

MODEL_BACKUP_DIR = "sign_transformer/model_backups"
MAX_BACKUP_COUNT = 10

# XPU特定优化
PIN_MEMORY = True
NON_BLOCKING = True
PERSISTENT_WORKERS = True

# Arc显卡内存管理
EMPTY_CACHE_FREQUENCY = 10
MAX_MEMORY_FRACTION = 0.85  # Arc显卡更保守的内存使用

# 性能监控
LOG_INTERVAL = 100
SAVE_CHECKPOINT_INTERVAL = 10
PROFILE_TRAINING = False

# 数据增强
USE_DATA_AUGMENTATION = False
NOISE_FACTOR = 0.01
DROPOUT_AUGMENTATION = 0.05

# 高级优化
GRADIENT_CLIP_VAL = 1.0
ACCUMULATE_GRAD_BATCHES = 1

USE_LR_FINDER = False
LR_FINDER_START_LR = 1e-7
LR_FINDER_END_LR = 1e-1

# XPU特定设置
XPU_OPTIMIZATION = True
USE_CHANNELS_LAST = False  # Arc显卡可能不完全支持

def print_config_info():
    """打印XPU配置信息"""
    global _print_control
    if not _print_control.printed:
        if torch.xpu.is_available():
            logger.info(f"检测到Intel Arc XPU设备: {DEVICE_NAME}")
            logger.info(f"XPU显存: {XPU_MEMORY:.1f} GB")
            logger.info("Intel Arc GPU加速已启用")
            logger.info("注意: Arc A系列显卡已禁用GradScaler以获得最佳性能")
            
            logger.info("提醒: 请确保已启用Resizable BAR以获得最佳Arc GPU性能")
            
            if XPU_MEMORY >= 8.0:
                logger.info("XPU显存充足，使用较大批次大小")
            else:
                logger.info("XPU显存适中，使用优化的批次大小")
        else:
            logger.warning("未检测到Intel Arc XPU设备")
            logger.warning("请检查Intel GPU驱动和PyTorch XPU支持安装")
            logger.info("安装命令: pip3 install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/xpu")

        logger.info("Intel Arc XPU配置文件已加载")
        logger.info(f"目标设备: {DEVICE}")
        logger.info(f"混合精度训练: {'启用' if USE_AMP else '禁用'}")
        logger.info(f"GradScaler: {'禁用 (Arc A系列优化)' if not USE_GRAD_SCALER else '启用'}")
        logger.info(f"批次大小: {BATCH_SIZE}")
        logger.info(f"最大训练轮数: {EPOCHS}")
        _print_control.printed = True

def get_xpu_info():
    """获取XPU设备详细信息"""
    if torch.xpu.is_available():
        device_count = torch.xpu.device_count()
        logger.info(f"可用XPU设备数: {device_count}")
        
        for i in range(device_count):
            props = torch.xpu.get_device_properties(i)
            logger.info(f"XPU {i}: {props.name}")
            logger.info(f"  总显存: {props.total_memory / 1024**3:.1f} GB")
            logger.info(f"  最大工作组大小: {props.max_work_group_size}")
        
        return True
    return False