# sign_transformer/config.py (V6 - 增加加权损失和AMP配置)
import torch
from multiprocessing import cpu_count

# 安全导入torch_directml，如果不可用则跳过
try:
    import torch_directml
    DIRECTML_AVAILABLE = True
except ImportError:
    DIRECTML_AVAILABLE = False
    print("⚠️ torch_directml 导入失败，将使用CPU模式")
except Exception as e:
    DIRECTML_AVAILABLE = False
    print(f"⚠️ torch_directml 初始化错误: {e}，将使用CPU模式")

# --- 数据路径配置 ---
# 新增数据下载目录
DATA_DOWNLOAD_DIR = "binance_data"
TRAINING_CSV_PATH = "training_data_v3.csv"
SCALER_PATH = "data_scaler_v3.pkl"
MODEL_SAVE_PATH = "transformer_model_v3.pth"

# --- TODO 1: 自动化数据下载配置 ---
SYMBOLS = ["BNBUSDT"]  # 使用更多主流币
KLINE_INTERVAL = "1h"
# 设置数据下载的起止日期
START_DATE = "2024-01-01"
END_DATE = "2024-12-31"

# --- 数据准备配置 ---
SEQUENCE_LENGTH = 120
PREDICTION_HORIZON = 8
PROFIT_THRESHOLD = 0.01  # 15m K线的1%阈值
LOSS_THRESHOLD = 0.01

# --- 滑窗和标签优化配置 ---
SEQUENCE_STRIDE = 60  # 滑窗间隔，每隔24个时间步创建一个序列（减少重叠到80%）
LABEL_SMOOTHING = 0.1  # 标签平滑参数，0表示不平滑

# --- 滑窗重叠控制配置 ---
# 可选的滑窗步长配置：
# SEQUENCE_STRIDE = 12  # 90%重叠 - 适合数据量较少的情况
# SEQUENCE_STRIDE = 24  # 80%重叠 - 平衡重叠和独立性
# SEQUENCE_STRIDE = 60  # 50%重叠 - 更好的独立性
# SEQUENCE_STRIDE = 120 # 0%重叠 - 完全独立但数据利用率低

# --- TODO 3: 模型配置 (V3 - CNN + Transformer) ---
D_MODEL = 512  # 进一步增加模型容量
N_HEAD = 16  # 256 % 16 == 0
NUM_ENCODER_LAYERS = 24 # 增加深度
DIM_FEEDFORWARD = 2048
DROPOUT = 0.05
NUM_CLASSES = 3
# 新增CNN配置
CNN_OUT_CHANNELS = 128  # CNN输出的通道数

# --- TODO 4: 训练效率优化配置 ---
VALIDATION_SPLIT = 0.2
BATCH_SIZE = 32  # 增大批次大小
EPOCHS = 40
LEARNING_RATE = 0.0001
# 设置多进程数据加载
NUM_WORKERS = 12  # 如果在Windows上遇到问题，可以设为0
# --- **新增: 自动混合精度(AMP)配置** ---
# 如果为True, 且使用CUDA设备, 将尝试使用FP16进行训练以加速并减少显存占用
USE_AMP = True 

# --- 新增: 训练监控和Early Stopping配置 ---
# Early Stopping 配置
EARLY_STOPPING_PATIENCE = 10  # 等待改善的轮数
EARLY_STOPPING_MIN_DELTA = 0.001  # 最小改善阈值

# 模型备份配置
MODEL_BACKUP_DIR = "model_backups"  # 备份目录
MAX_BACKUP_COUNT = 10  # 最大备份数量

# 过拟合检测配置
OVERFITTING_WINDOW = 5  # 检测窗口大小
OVERFITTING_THRESHOLD = 0.1  # 训练验证准确率差异阈值

# --- 新增: 多线程数据处理配置 ---
# 多线程配置
MAX_THREADS = 12  # 最大线程数，限制为12以避免过度占用资源
MIN_BATCH_SIZE = 1000  # 每个线程处理的最小批次大小
SEQUENCE_CREATION_THREADS = MAX_THREADS  # 序列创建使用的线程数

# 内存优化配置
CHUNK_SIZE = 10000  # 大数据集分块处理的大小
USE_MEMORY_MAPPING = True  # 是否使用内存映射优化大文件处理


def get_device():
    # 优先选择CUDA
    if torch.cuda.is_available():
        return torch.device("cuda")
    # 其次选择DirectML（如果可用）
    if DIRECTML_AVAILABLE:
        try:
            if torch_directml.is_available():
                return torch_directml.device()
        except Exception as e:
            if not hasattr(get_device, '_dml_error_printed'):
                print(f"⚠️ DirectML设备初始化失败: {e}")
                get_device._dml_error_printed = True
    
    # 使用变量控制是否打印
    if not hasattr(get_device, '_message_printed'):
        print("⚠️ CUDA和DirectML不可用，回退到CPU模式。")
        get_device._message_printed = True
    return torch.device("cpu")


DEVICE = get_device()