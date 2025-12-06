import torch
import os
from utils.logger import get_config_logger

logger = get_config_logger()

# DirectML设备配置
try:
    import torch_directml

    if torch_directml.is_available():
        DEVICE = torch_directml.device()
        device_name = "DirectML设备"

        try:
            device_count = torch_directml.device_count()
            logger.info(f"检测到DirectML设备数量: {device_count}")
            logger.info("使用DirectML加速 (支持AMD/Intel显卡)")
        except:
            logger.info("DirectML设备已启用")

        USE_DIRECTML = True

    else:
        logger.warning("DirectML不可用，回退到CPU")
        DEVICE = torch.device("cpu")
        device_name = "CPU"
        USE_DIRECTML = False

except ImportError:
    logger.warning("未安装torch-directml，请运行: pip install torch-directml")
    logger.warning("回退到CPU模式")
    DEVICE = torch.device("cpu")
    device_name = "CPU"
    USE_DIRECTML = False

logger.info(f"当前设备: {device_name}")

# 模型架构参数
D_MODEL = 512
N_HEAD = 8
NUM_ENCODER_LAYERS = 8
DIM_FEEDFORWARD = 1024
DROPOUT = 0.05
NUM_CLASSES = 3

CNN_OUT_CHANNELS = 256

# 数据配置
SEQUENCE_LENGTH = 60
BATCH_SIZE = 128
NUM_WORKERS = 0
VALIDATION_SPLIT = 0.2

SEQUENCE_STRIDE = 15
LABEL_SMOOTHING = 0.1

DATA_DOWNLOAD_DIR = "sign_transformer/binance_data"
SYMBOLS = ["BNBUSDT", 'BTCUSDT', "XRPUSDT", "ETHUSDT"]
KLINE_INTERVAL = "1h"
START_DATE = "2023-01-01"
END_DATE = "2024-12-31"
PROFIT_THRESHOLD = 0.01
LOSS_THRESHOLD = 0.01
PREDICTION_HORIZON = 8

MAX_THREADS = 8
MIN_BATCH_SIZE = 1000
SEQUENCE_CREATION_THREADS = 8
CHUNK_SIZE = 10000
USE_MEMORY_MAPPING = True

# 训练参数
LEARNING_RATE = 2e-4
EPOCHS = 80
WEIGHT_DECAY = 1e-5

MAX_LR_MULTIPLIER = 12
PCT_START = 0.3
DIV_FACTOR = 20.0
FINAL_DIV_FACTOR = 5e3
ANNEAL_STRATEGY = 'cos'

# DirectML特定配置
USE_AMP = False
AMP_OPT_LEVEL = None

DML_MEMORY_FRACTION = 0.8
DML_ALLOW_GROWTH = True

# 早停和监控
EARLY_STOPPING_PATIENCE = 32
EARLY_STOPPING_MIN_DELTA = 0.001
OVERFITTING_WINDOW = 5

# 文件路径配置
TRAINING_CSV_PATH = "sign_transformer/training_data_v3.csv"
MODEL_SAVE_PATH = "sign_transformer/transformer_model_v3.pth"
SCALER_PATH = "sign_transformer/data_scaler_v3.pkl"

MODEL_BACKUP_DIR = "sign_transformer/model_backups"
MAX_BACKUP_COUNT = 4

# DirectML优化设置
PIN_MEMORY = False
NON_BLOCKING = False
PERSISTENT_WORKERS = False

EMPTY_CACHE_FREQUENCY = 15
MAX_MEMORY_FRACTION = 0.85

# 性能监控
LOG_INTERVAL = 75
SAVE_CHECKPOINT_INTERVAL = 8
PROFILE_TRAINING = False

# 数据增强
USE_DATA_AUGMENTATION = False
NOISE_FACTOR = 0.01
DROPOUT_AUGMENTATION = 0.05

# 优化配置
GRADIENT_CLIP_VAL = 0.8
ACCUMULATE_GRAD_BATCHES = 1

USE_LR_FINDER = False
LR_FINDER_START_LR = 1e-6
LR_FINDER_END_LR = 5e-2

def setup_directml_environment():
    """设置DirectML环境"""
    if USE_DIRECTML:
        try:
            if hasattr(torch_directml, 'set_memory_fraction'):
                torch_directml.set_memory_fraction(DML_MEMORY_FRACTION)
                logger.info(f"DirectML内存限制设置为: {DML_MEMORY_FRACTION*100:.1f}%")

            if hasattr(torch_directml, 'enable_optimization'):
                torch_directml.enable_optimization()
                logger.info("DirectML优化已启用")

        except Exception as e:
            logger.warning(f"DirectML环境设置警告: {e}")


def get_device_info():
    """获取设备信息"""
    if USE_DIRECTML:
        try:
            info = {
                'device_type': 'DirectML',
                'device_name': device_name,
                'supports_amp': False,
                'memory_management': 'DirectML托管'
            }
            return info
        except:
            pass

    return {
        'device_type': 'CPU',
        'device_name': 'CPU',
        'supports_amp': False,
        'memory_management': '系统内存'
    }


setup_directml_environment()

_config_loaded = os.environ.get('DML_CONFIG_LOADED', False)
if not _config_loaded:
    logger.info("DirectML配置文件已加载")
    logger.info(f"目标设备: {DEVICE}")
    logger.info(f"DirectML加速: {'启用' if USE_DIRECTML else '禁用'}")
    logger.info(f"批次大小: {BATCH_SIZE}")
    logger.info(f"最大训练轮数: {EPOCHS}")
    logger.info(f"模型维度: {D_MODEL} (DirectML优化)")

    if USE_DIRECTML:
        logger.info("DirectML使用提示:")
        logger.info("   - 支持AMD Radeon显卡 (RX 5000系列及以上)")
        logger.info("   - 支持Intel Arc显卡和集成显卡")
        logger.info("   - 支持NVIDIA显卡 (作为备选)")
        logger.info("   - 首次运行可能需要编译着色器，请耐心等待")
    else:
        logger.info("安装DirectML支持:")
        logger.info("   pip install torch-directml")
        logger.info("   然后重新运行训练脚本")

    os.environ['DML_CONFIG_LOADED'] = 'True'