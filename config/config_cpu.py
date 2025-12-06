import torch
import os
from utils.logger import get_config_logger

logger = get_config_logger()

# 设备配置
DEVICE = torch.device("cpu")
logger.info("使用CPU训练模式")

torch.set_num_threads(os.cpu_count())
logger.info(f"CPU线程数: {torch.get_num_threads()}")

# 模型架构参数
D_MODEL = 128
N_HEAD = 4
NUM_ENCODER_LAYERS = 4
DIM_FEEDFORWARD = 512
DROPOUT = 0.1
NUM_CLASSES = 3

CNN_OUT_CHANNELS = 64

# 数据配置
SEQUENCE_LENGTH = 60
BATCH_SIZE = 32
NUM_WORKERS = 2
VALIDATION_SPLIT = 0.2

SEQUENCE_STRIDE = 15
PREDICTION_HORIZON = 8
LABEL_SMOOTHING = 0.1

# 训练参数
LEARNING_RATE = 5e-4
EPOCHS = 100
WEIGHT_DECAY = 1e-5

MAX_LR_MULTIPLIER = 5
PCT_START = 0.3
DIV_FACTOR = 10.0
FINAL_DIV_FACTOR = 1e3
ANNEAL_STRATEGY = 'cos'

# 混合精度训练
USE_AMP = False
AMP_OPT_LEVEL = None

# 早停和监控
EARLY_STOPPING_PATIENCE = 10
EARLY_STOPPING_MIN_DELTA = 0.001
OVERFITTING_WINDOW = 5

# 文件路径配置
TRAINING_CSV_PATH = "sign_transformer/training_data_v3.csv"
MODEL_SAVE_PATH = "sign_transformer/transformer_model_v3.pth"
SCALER_PATH = "sign_transformer/data_scaler_v3.pkl"

MODEL_BACKUP_DIR = "sign_transformer/model_backups"
MAX_BACKUP_COUNT = 3

# CPU特定优化
PIN_MEMORY = False
NON_BLOCKING = False
PERSISTENT_WORKERS = False

EMPTY_CACHE_FREQUENCY = 20
MAX_MEMORY_FRACTION = 0.8

# 性能监控
LOG_INTERVAL = 50
SAVE_CHECKPOINT_INTERVAL = 5
PROFILE_TRAINING = False

# 数据增强
USE_DATA_AUGMENTATION = False
NOISE_FACTOR = 0.01
DROPOUT_AUGMENTATION = 0.05

# 优化配置
GRADIENT_CLIP_VAL = 0.5
ACCUMULATE_GRAD_BATCHES = 2

USE_LR_FINDER = False
LR_FINDER_START_LR = 1e-6
LR_FINDER_END_LR = 1e-2

logger.info("CPU配置文件已加载")
logger.info(f"目标设备: {DEVICE}")
logger.info(f"混合精度训练: {'启用' if USE_AMP else '禁用'}")
logger.info(f"批次大小: {BATCH_SIZE}")
logger.info(f"最大训练轮数: {EPOCHS}")
logger.info(f"模型维度: {D_MODEL} (CPU优化)")