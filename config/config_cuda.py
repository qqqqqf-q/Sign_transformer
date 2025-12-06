import torch
import os
from utils.logger import get_config_logger

logger = get_config_logger()

_config_info_printed = False

# 设备配置
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    DEVICE_NAME = torch.cuda.get_device_name(0)
    GPU_MEMORY = torch.cuda.get_device_properties(0).total_memory / 1024**3
else:
    DEVICE = torch.device("cpu")
    DEVICE_NAME = "CPU"
    GPU_MEMORY = 0

# 模型架构参数
D_MODEL = 128
N_HEAD = 4
NUM_ENCODER_LAYERS = 3
DIM_FEEDFORWARD = 384
DROPOUT = 0.5
NUM_CLASSES = 3

CNN_OUT_CHANNELS = 64

# 数据配置
SEQUENCE_LENGTH = 80
BATCH_SIZE = 512
NUM_WORKERS = 4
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

MAX_THREADS = 12
MIN_BATCH_SIZE = 1000
SEQUENCE_CREATION_THREADS = MAX_THREADS
CHUNK_SIZE = 10000
USE_MEMORY_MAPPING = True

# 训练参数
LEARNING_RATE = 1e-4
EPOCHS = 70
WEIGHT_DECAY = 1e-5

MAX_LR_MULTIPLIER = 10
PCT_START = 0.3
DIV_FACTOR = 25.0
FINAL_DIV_FACTOR = 1e4
ANNEAL_STRATEGY = 'cos'

# 混合精度训练
USE_AMP = True
AMP_OPT_LEVEL = "O1"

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

# CUDA特定优化
PIN_MEMORY = True
NON_BLOCKING = True
PERSISTENT_WORKERS = True

EMPTY_CACHE_FREQUENCY = 10
MAX_MEMORY_FRACTION = 0.9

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

def print_config_info():
    """打印CUDA配置信息"""
    global _config_info_printed
    if not _config_info_printed:
        if torch.cuda.is_available():
            logger.info(f"检测到CUDA设备: {DEVICE_NAME}")
            logger.info(f"GPU显存: {GPU_MEMORY:.1f} GB")
            if GPU_MEMORY >= 8.0:
                logger.info("显存充足，推荐使用CUDA高性能配置")
        else:
            logger.warning("未检测到CUDA设备，使用CPU训练")

        logger.info("CUDA配置文件已加载")
        logger.info(f"目标设备: {DEVICE}")
        logger.info(f"混合精度训练: {'启用' if USE_AMP else '禁用'}")
        logger.info(f"批次大小: {BATCH_SIZE}")
        logger.info(f"最大训练轮数: {EPOCHS}")
        logger.info("已加载CUDA优化配置")
        _config_info_printed = True