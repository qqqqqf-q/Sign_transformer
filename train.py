from env_setup import setup_environment
setup_environment()

from typing import Optional, Tuple, Dict, Any, List
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import warnings
import gc

# 导入统一的工具系统
from utils.logger import get_train_logger
from utils.exceptions import (
    handle_training_errors, 
    TrainingError, 
    ResourceError,
    ErrorContext
)

warnings.filterwarnings("ignore", category=FutureWarning)

try:
    from torch.amp import GradScaler, autocast
    AMP_AVAILABLE = True
except ImportError:
    try:
        from torch.cuda.amp import GradScaler, autocast
        AMP_AVAILABLE = True
    except ImportError:
        class GradScaler:
            def __init__(self, enabled=False):
                self.enabled = enabled
                
            def scale(self, loss):
                return loss
                
            def step(self, optimizer):
                optimizer.step()
                
            def update(self):
                pass
                
            def get_scale(self):
                return 1.0
                
            def unscale_(self, optimizer):
                pass
        
        class autocast:
            def __init__(self, device_type='cuda', enabled=True):
                self.enabled = enabled
                
            def __enter__(self):
                return self
                
            def __exit__(self, *args):
                pass
        
        AMP_AVAILABLE = False

from sklearn.preprocessing import StandardScaler
import joblib
import pandas as pd
from tqdm import tqdm
import logging
import time
import os
import shutil
from datetime import datetime
import numpy as np

# 延迟加载配置，避免重复初始化
def _get_config():
    """延迟获取全局配置，避免模块导入时重复初始化"""
    try:
        from config.global_config import get_global_config
        return get_global_config('auto')
    except ImportError:
        # 回退到原始配置
        import config
        return config, 'default'

from model import MarketTransformer
from dataset import MarketDataset

# 全局日志器
logger = get_train_logger()


class EarlyStopping:
    """早停机制实现类"""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.001, 
                 restore_best_weights: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss: Optional[float] = None
        self.counter = 0
        self.best_weights: Optional[Dict[str, torch.Tensor]] = None

    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.save_checkpoint(model)
        else:
            self.counter += 1

        if self.counter >= self.patience:
            if self.restore_best_weights and self.best_weights is not None:
                model.load_state_dict(self.best_weights)
            return True
        return False

    def save_checkpoint(self, model: nn.Module) -> None:
        """保存最佳权重，使用clone避免内存泄漏"""
        self.best_weights = {
            k: v.cpu().clone().detach() 
            for k, v in model.state_dict().items()
        }


class TrainingMonitor:
    """训练过程监控类"""
    
    def __init__(self, max_history: int = 50):
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.train_accuracies: List[float] = []
        self.val_accuracies: List[float] = []
        self.epoch_times: List[float] = []
        self.gpu_memory_usage: List[Optional[Dict[str, float]]] = []
        self.max_history = max_history  # 限制历史记录数量，避免内存泄漏

    def update(self, train_loss: float, val_loss: float, train_acc: float, 
               val_acc: float, epoch_time: float, gpu_mem: Optional[Dict[str, float]] = None) -> None:
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        self.train_accuracies.append(train_acc)
        self.val_accuracies.append(val_acc)
        self.epoch_times.append(epoch_time)
        if gpu_mem is not None:
            self.gpu_memory_usage.append(gpu_mem)
        
        # 限制历史记录长度，避免内存泄漏
        if len(self.train_losses) > self.max_history:
            self.train_losses = self.train_losses[-self.max_history:]
            self.val_losses = self.val_losses[-self.max_history:]
            self.train_accuracies = self.train_accuracies[-self.max_history:]
            self.val_accuracies = self.val_accuracies[-self.max_history:]
            self.epoch_times = self.epoch_times[-self.max_history:]
            if self.gpu_memory_usage:
                self.gpu_memory_usage = self.gpu_memory_usage[-self.max_history:]

    def get_trend_arrow(self, current: float, previous: Optional[float]) -> str:
        if previous is None:
            return ""
        if current > previous:
            return "↑"
        elif current < previous:
            return "↓"
        else:
            return "→"

    def get_color_code(self, value: float, is_loss: bool = False) -> str:
        if is_loss:
            if value > 0.5:
                return "\033[91m"
            elif value > 0.3:
                return "\033[93m"
            else:
                return "\033[92m"
        else:
            if value > 0.8:
                return "\033[92m"
            elif value > 0.6:
                return "\033[93m"
            else:
                return "\033[91m"

    def detect_overfitting(self, window=5):
        if len(self.train_losses) < window:
            return "训练中..."

        recent_train_loss = np.mean(self.train_losses[-window:])
        recent_val_loss = np.mean(self.val_losses[-window:])
        recent_train_acc = np.mean(self.train_accuracies[-window:])
        recent_val_acc = np.mean(self.val_accuracies[-window:])

        loss_ratio = recent_val_loss / recent_train_loss
        acc_diff = recent_train_acc - recent_val_acc
        
        if loss_ratio > 1.2 and acc_diff > 0.1:
            return "\033[91m 过拟合风险\033[0m"
        if recent_train_acc < 0.6 and recent_val_acc < 0.6:
            return "\033[93m 欠拟合风险\033[0m"
        if abs(acc_diff) < 0.05:
            return "\033[92m 训练良好\033[0m"
        return "\033[96m 监控中...\033[0m"

    def estimate_remaining_time(self, current_epoch, total_epochs):
        if len(self.epoch_times) == 0:
            return "计算中..."

        avg_epoch_time = np.mean(self.epoch_times)
        remaining_epochs = total_epochs - current_epoch
        remaining_seconds = avg_epoch_time * remaining_epochs

        hours, rem = divmod(remaining_seconds, 3600)
        minutes, seconds = divmod(rem, 60)

        if hours > 0:
            return f"{int(hours)}h {int(minutes)}m {int(seconds)}s"
        elif minutes > 0:
            return f"{int(minutes)}m {int(seconds)}s"
        else:
            return f"{int(seconds)}s"


@handle_training_errors
def create_backup(model_path: str, backup_dir: str = "model_backups", 
                 max_backup_count: int = 10) -> None:
    """创建模型备份并清理旧备份"""
    if not os.path.exists(model_path):
        return

    os.makedirs(backup_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_filename = f"model_backup_{timestamp}.pth"
    backup_path = os.path.join(backup_dir, backup_filename)

    shutil.copy2(model_path, backup_path)
    logger.info(f"模型备份已创建: {backup_path}")

    # 清理旧备份
    backups = sorted([
        f for f in os.listdir(backup_dir) 
        if f.startswith("model_backup_")
    ])
    if len(backups) > max_backup_count:
        for old_backup in backups[:-max_backup_count]:
            os.remove(os.path.join(backup_dir, old_backup))
            logger.info(f"删除旧备份: {old_backup}")


def get_gpu_memory_info() -> Optional[Dict[str, float]]:
    """获取GPU内存使用信息"""
    if not torch.cuda.is_available():
        return None
    
    try:
        device = torch.cuda.current_device()
        allocated = torch.cuda.memory_allocated(device) / (1024 ** 3)
        reserved = torch.cuda.memory_reserved(device) / (1024 ** 3)
        device_props = torch.cuda.get_device_properties(device)
        max_mem = device_props.total_memory / (1024 ** 3)
        
        return {
            "allocated": allocated,
            "reserved": reserved,
            "total": max_mem,
            "utilization": allocated / max_mem * 100
        }
    except Exception as e:
        logger.warning(f"无法获取GPU内存信息: {e}")
        return None


def detect_tensor_cores() -> bool:
    """检测GPU是否支持Tensor Cores"""
    if not torch.cuda.is_available():
        return False
    
    try:
        capability = torch.cuda.get_device_capability()
        major, minor = capability
        return major >= 7  # Volta架构及以上支持Tensor Cores
    except Exception as e:
        logger.warning(f"检测Tensor Cores时出错: {e}")
        return False


def optimize_for_tensor_cores(model: nn.Module, batch_size: int) -> Tuple[bool, List[str]]:
    """检查模型配置是否适合Tensor Cores优化"""
    tensor_core_friendly = True
    warnings_list = []
    
    if hasattr(model, 'd_model') and model.d_model % 8 != 0:
        warnings_list.append(f"d_model ({model.d_model}) 不是8的倍数")
        tensor_core_friendly = False
    
    if hasattr(model, 'd_hid') and model.d_hid % 8 != 0:
        warnings_list.append(f"d_hid ({model.d_hid}) 不是8的倍数")
        tensor_core_friendly = False
    
    if batch_size % 8 != 0:
        warnings_list.append(f"batch_size ({batch_size}) 不是8的倍数")
        tensor_core_friendly = False
    
    return tensor_core_friendly, warnings_list


def check_cuda_compatibility() -> Dict[str, Any]:
    """检查CUDA兼容性和功能支持"""
    if not torch.cuda.is_available():
        return {
            "available": False, 
            "reason": "CUDA不可用，请检查GPU驱动和PyTorch CUDA支持"
        }
    
    try:
        cuda_version = torch.version.cuda
        device_count = torch.cuda.device_count()
        current_device = torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(current_device)
        device_capability = torch.cuda.get_device_capability(current_device)
        
        cudnn_available = torch.backends.cudnn.is_available()
        cudnn_version = (torch.backends.cudnn.version() 
                        if cudnn_available else "不可用")
        
        # 测试基本CUDA操作
        try:
            torch.ones(1).cuda()
            basic_ops_work = True
            basic_ops_error = None
        except Exception as e:
            basic_ops_work = False
            basic_ops_error = str(e)
        
        tensor_cores = detect_tensor_cores()
        
        return {
            "available": True,
            "cuda_version": cuda_version,
            "device_count": device_count,
            "device_name": device_name,
            "compute_capability": f"{device_capability[0]}.{device_capability[1]}",
            "cudnn_available": cudnn_available,
            "cudnn_version": cudnn_version,
            "basic_ops_work": basic_ops_work,
            "basic_ops_error": basic_ops_error,
            "amp_support": AMP_AVAILABLE,
            "tensor_cores": tensor_cores
        }
    except Exception as e:
        return {
            "available": False, 
            "reason": f"检查CUDA兼容性时出错: {str(e)}"
        }


def check_xpu_compatibility() -> Dict[str, Any]:
    """检查Intel Arc XPU兼容性和功能支持"""
    try:
        if not torch.xpu.is_available():
            return {
                "available": False, 
                "reason": "Intel Arc XPU不可用，请检查Intel GPU驱动和PyTorch XPU支持"
            }
    except (ImportError, AttributeError):
        return {
            "available": False,
            "reason": "PyTorch XPU支持不可用，请安装支持XPU的PyTorch版本"
        }
    
    try:
        device_count = torch.xpu.device_count()
        current_device = torch.xpu.current_device()
        device_name = torch.xpu.get_device_name(current_device)
        device_props = torch.xpu.get_device_properties(current_device)
        xpu_memory = device_props.total_memory / 1024**3
        
        # 测试基本XPU操作
        try:
            test_tensor = torch.ones(1).to("xpu")
            basic_ops_work = True
            basic_ops_error = None
        except Exception as e:
            basic_ops_work = False
            basic_ops_error = str(e)
        
        return {
            "available": True,
            "device_count": device_count,
            "device_name": device_name,
            "xpu_memory": f"{xpu_memory:.1f} GB",
            "max_work_group_size": device_props.max_work_group_size,
            "basic_ops_work": basic_ops_work,
            "basic_ops_error": basic_ops_error,
            "amp_support": AMP_AVAILABLE
        }
    except Exception as e:
        return {
            "available": False, 
            "reason": f"检查XPU兼容性时出错: {str(e)}"
        }


@handle_training_errors
def save_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer, 
                   scheduler: torch.optim.lr_scheduler.LRScheduler, epoch: int,
                   best_val_accuracy: float, monitor: TrainingMonitor, 
                   checkpoint_dir: str) -> None:
    """保存训练检查点"""
    checkpoint_path = os.path.join(checkpoint_dir, "latest_checkpoint.pt")
    
    monitor_state = {
        'train_losses': monitor.train_losses,
        'val_losses': monitor.val_losses,
        'train_accuracies': monitor.train_accuracies,
        'val_accuracies': monitor.val_accuracies,
        'epoch_times': monitor.epoch_times
    }
    
    checkpoint_data = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_val_accuracy': best_val_accuracy,
        'monitor_state': monitor_state
    }
    
    torch.save(checkpoint_data, checkpoint_path)
    
    # 每5个epoch保存一个副本
    if epoch % 5 == 0:
        epoch_path = os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch}.pt")
        shutil.copy2(checkpoint_path, epoch_path)


@handle_training_errors
def train_model() -> None:
    """训练模型的主函数"""
    # 获取全局配置
    config, config_type = _get_config()
    
    # 添加训练检查点目录
    backup_dir = getattr(config, 'MODEL_BACKUP_DIR', 'model_backups')
    checkpoint_dir = os.path.join(backup_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # 检查设备兼容性
    device_type = getattr(config.DEVICE, 'type', str(config.DEVICE))
    
    if device_type == 'cuda':
        cuda_info = check_cuda_compatibility()
        if cuda_info["available"]:
            logger.info(" CUDA兼容性检查通过:")
            logger.info(f"   - CUDA版本: {cuda_info['cuda_version']}")
            logger.info(f"   - GPU设备: {cuda_info['device_name']} "
                        f"(计算能力 {cuda_info['compute_capability']})")
            cudnn_status = '可用' if cuda_info['cudnn_available'] else '不可用'
            logger.info(f"   - cuDNN: {cudnn_status} (版本 {cuda_info['cudnn_version']})")
            tc_status = '支持' if cuda_info['tensor_cores'] else '不支持'
            logger.info(f"   - Tensor Cores: {tc_status}")
            amp_status = '是' if cuda_info['amp_support'] else '否'
            logger.info(f"   - AMP支持: {amp_status}")
        else:
            logger.warning(f" CUDA兼容性检查失败: {cuda_info['reason']}")
            logger.info(" 将尝试继续训练，但可能会遇到问题")
    
    elif device_type == 'xpu':
        xpu_info = check_xpu_compatibility()
        if xpu_info["available"]:
            logger.info(" Intel Arc XPU兼容性检查通过:")
            logger.info(f"   - XPU设备: {xpu_info['device_name']}")
            logger.info(f"   - XPU显存: {xpu_info['xpu_memory']}")
            logger.info(f"   - 最大工作组大小: {xpu_info['max_work_group_size']}")
            amp_status = '是' if xpu_info['amp_support'] else '否'
            logger.info(f"   - AMP支持: {amp_status}")
            logger.info("   - 提醒: 请确保已启用Resizable BAR以获得最佳性能")
        else:
            logger.warning(f" Intel Arc XPU兼容性检查失败: {xpu_info['reason']}")
            logger.info(" 将尝试继续训练，但可能会遇到问题")
    
    # 获取设备信息
    device = config.DEVICE
    
    try:
        if device_type == 'cuda':
            device_name = torch.cuda.get_device_name(0)
            device_info = f"CUDA - {device_name}"
        elif device_type == 'xpu':
            device_name = torch.xpu.get_device_name(0)
            device_info = f"Intel Arc XPU - {device_name}"
        elif device_type == 'privateuseone':
            device_info = "DirectML"
        else:
            device_info = "CPU"
    except Exception as e:
        device_info = f"未知设备 (错误: {str(e)})"
        
    logger.info(f" 使用设备: {device} ({device_info})")

    # --- AMP配置 ---
    use_amp = False
    amp_device_type = 'cuda'
    
    # 从配置获取FP16设置
    enable_fp16 = getattr(config, 'USE_AMP', False)
    force_fp16 = getattr(config, 'FORCE_FP16', False)
    use_grad_scaler = getattr(config, 'USE_GRAD_SCALER', True)
    
    if enable_fp16 and AMP_AVAILABLE:
        if device_type == 'cuda':
            use_amp = True
            amp_device_type = 'cuda'
            logger.info(" CUDA自动混合精度(AMP/FP16)已启用")
        elif device_type == 'xpu':
            use_amp = True
            amp_device_type = 'xpu'
            logger.info(" Intel Arc XPU自动混合精度(AMP/FP16)已启用")
            if not use_grad_scaler:
                logger.info(" Arc A系列显卡已禁用GradScaler - 推荐配置")
        elif device_type == 'privateuseone' and force_fp16:
            use_amp = True
            amp_device_type = 'cuda'
            logger.info(" DirectML混合精度(FP16)已启用 - 实验性功能")
        elif force_fp16:
            use_amp = True
            amp_device_type = 'cpu'
            logger.info(" CPU混合精度模拟已启用 - 可能不会提升性能")
        else:
            logger.info(f" 设备 {device_type} 不支持AMP，将使用FP32训练")
    elif enable_fp16 and not AMP_AVAILABLE:
        logger.warning(" AMP不可用，将使用FP32训练")
    
    # 检测Tensor Cores支持
    tensor_cores_available = detect_tensor_cores()
    if tensor_cores_available and use_amp:
        logger.info(" 检测到Tensor Cores支持，FP16训练将获得显著加速")
    elif device_type == 'cuda' and not tensor_cores_available:
        logger.info(" 当前GPU不支持Tensor Cores，但仍可使用FP16节省显存")
    
    # 初始化GradScaler - Intel Arc A系列特殊处理
    scaler_enabled = use_amp and use_grad_scaler
    if device_type == 'xpu' and use_amp and not use_grad_scaler:
        logger.info(" Intel Arc显卡使用AMP但禁用GradScaler")
    scaler = GradScaler(enabled=scaler_enabled)
    
    # 设置CUDA优化
    if device_type == 'cuda':
        try:
            # 启用cuDNN基准测试以优化卷积性能
            torch.backends.cudnn.benchmark = True
            # 启用TensorFloat-32以在Ampere GPU上获得更好性能
            if hasattr(torch.backends.cudnn, 'allow_tf32'):
                torch.backends.cudnn.allow_tf32 = True
            if hasattr(torch.backends.cuda.matmul, 'allow_tf32'):
                torch.backends.cuda.matmul.allow_tf32 = True
            logger.info(" CUDA性能优化已启用 (cuDNN benchmark, TF32)")
        except Exception as e:
            logger.warning(f" 设置CUDA优化时出错: {str(e)}")
    
    # 设置Intel Arc XPU优化
    elif device_type == 'xpu':
        try:
            # XPU特定优化设置
            logger.info(" Intel Arc XPU性能优化已启用")
            # 可以在这里添加更多XPU特定的优化设置
            # 例如，如果有XPU后端特定的优化标志
            if hasattr(torch.backends, 'xpu'):
                logger.info("   - XPU后端优化可用")
        except Exception as e:
            logger.warning(f" 设置XPU优化时出错: {str(e)}")
    
    # 优化批次大小 - 确保是8的倍数以利用Tensor Cores
    original_batch_size = config.BATCH_SIZE
    if tensor_cores_available and original_batch_size % 8 != 0:
        # 向上取整到最近的8的倍数
        adjusted_batch_size = ((original_batch_size + 7) // 8) * 8
        logger.info(f" 为优化Tensor Cores性能，"
                    f"批次大小从 {original_batch_size} 调整为 {adjusted_batch_size}")
        batch_size = adjusted_batch_size
    else:
        batch_size = original_batch_size

    try:
        logger.info(" 加载未标准化的数据中...")
        raw_data = pd.read_csv(config.TRAINING_CSV_PATH)
        labels = raw_data["label"].values
        features_flat = raw_data.drop("label", axis=1).values
        
        logger.info(f"特征数据形状: {features_flat.shape}")
        
        # 检查特征数量与序列长度的兼容性
        if features_flat.shape[1] % config.SEQUENCE_LENGTH != 0:
            logger.warning(f" 特征总数 {features_flat.shape[1]} "
                          f"不能被序列长度 {config.SEQUENCE_LENGTH} 整除")
            
            # 寻找可能的特征数量
            possible_feature_counts = []
            for i in range(1, 101):
                if features_flat.shape[1] % i == 0:
                    possible_feature_counts.append(i)
            logger.info(f"可能的特征数量: {possible_feature_counts}")
            
            # 特殊处理1600特征的情况
            if 1600 in possible_feature_counts:
                logger.info("检测到特征总数可能为1600，尝试调整序列长度")
                for seq_len in [20, 25, 32, 40, 50, 64, 80, 100]:
                    if 1600 % seq_len == 0:
                        feature_count = 1600 // seq_len
                        logger.info(f"建议的序列长度: {seq_len}, "
                                   f"对应特征数: {feature_count}")
        
        # 计算特征数量
        feature_size = features_flat.shape[1]
        
        # 处理1600特征的特殊情况
        if feature_size == 1600:
            logger.info("检测到每个样本的特征总数为1600")
            # 调整为32序列长度，50特征数 (1600 = 32 * 50)
            adjusted_seq_len = 32
            adjusted_num_features = 50
            logger.info(f"调整序列长度为 {adjusted_seq_len}，"
                        f"特征数为 {adjusted_num_features}")
            
            config.SEQUENCE_LENGTH = adjusted_seq_len
            num_features = adjusted_num_features
        else:
            num_features = feature_size // config.SEQUENCE_LENGTH
            
        logger.info(f"最终使用的序列长度: {config.SEQUENCE_LENGTH}, "
                    f"特征数: {num_features}")

        logger.info(" 正在划分数据集...")

        n_samples = len(features_flat)
        test_split_ratio = config.VALIDATION_SPLIT
        val_split_ratio = 0.25 

        test_split_idx = int(n_samples * (1 - test_split_ratio))
        val_split_idx = int(test_split_idx * (1 - val_split_ratio))

        X_train = features_flat[:val_split_idx]
        y_train = labels[:val_split_idx]
        X_val = features_flat[val_split_idx:test_split_idx]
        y_val = labels[val_split_idx:test_split_idx]
        X_test = features_flat[test_split_idx:]
        y_test = labels[test_split_idx:]

        logger.info(" 数据集划分完毕 (时间顺序):")
        logger.info(f"   - 训练集: {len(X_train):,} 条 "
                    f"(样本 0 -> {val_split_idx-1:,})")
        logger.info(f"   - 验证集: {len(X_val):,} 条 "
                    f"(样本 {val_split_idx:,} -> {test_split_idx-1:,})")
        logger.info(f"   - 测试集: {len(X_test):,} 条 "
                    f"(样本 {test_split_idx:,} -> {n_samples-1:,})")

        if len(X_train) == 0 or len(X_val) == 0:
            logger.error(" 数据集划分后训练集或验证集为空，"
                         "请检查数据总量和划分比例！")
            return

        # 计算类别权重以处理标签不平衡
        logger.info(" 正在计算类别权重以解决标签不平衡问题...")
        class_counts = np.bincount(y_train.astype(int), 
                                  minlength=config.NUM_CLASSES)
        total_samples = y_train.shape[0]
        
        # 避免除以零
        class_weights_np = total_samples / (config.NUM_CLASSES * 
                                          (class_counts + 1e-6))
        class_weights = torch.tensor(class_weights_np, 
                                   dtype=torch.float32).to(device)
        
        logger.info(f"   - 训练集标签分布 (0:下跌, 1:持有, 2:上涨): {class_counts}")
        logger.info(f"   - 应用的类别权重: {class_weights.cpu().numpy().round(2)}")
        
        # Scaler拟合
        scaler_fit = StandardScaler()
        
        # 检查数据质量
        logger.info(" 检查数据中是否存在无穷大或过大的值...")
        has_inf = np.isinf(X_train).any()
        has_nan = np.isnan(X_train).any()
        
        if has_inf or has_nan:
            logger.warning(f" 检测到数据问题: "
                          f"包含无穷大: {has_inf}, 包含NaN: {has_nan}")
            logger.info(" 正在清理数据...")
            
            # 替换无穷大值为NaN
            X_train = np.nan_to_num(X_train, nan=np.nan, 
                                  posinf=np.nan, neginf=np.nan)
            
            # 计算每列的均值和标准差（忽略NaN值）
            col_means = np.nanmean(X_train, axis=0)
            col_stds = np.nanstd(X_train, axis=0)
            
            # 将NaN值替换为列均值
            for col in range(X_train.shape[1]):
                mask = np.isnan(X_train[:, col])
                X_train[mask, col] = col_means[col]
            
            logger.info(" 数据清理完成")
        
        # 确定正确的特征形状
        total_features = X_train.shape[1]
        logger.info(f"特征总数: {total_features}")
        
        # 寻找合适的序列长度和特征数组合
        possible_shapes = []
        for seq_len in [20, 25, 32, 40, 50, 60, 80]:
            if total_features % seq_len == 0:
                num_feat = total_features // seq_len
                possible_shapes.append((seq_len, num_feat))
        
        logger.info(f"可能的形状配置: {possible_shapes}")
        
        # 选择最合适的形状
        if possible_shapes:
            # 优先选择接近配置中序列长度的形状
            closest_shape = min(possible_shapes, 
                              key=lambda x: abs(x[0] - config.SEQUENCE_LENGTH))
            seq_len, num_feat = closest_shape
            logger.info(f"选择形状: 序列长度={seq_len}, 特征数={num_feat}")
        else:
            # 使用默认值
            seq_len = 32
            num_feat = total_features // seq_len
            if total_features % seq_len != 0:
                num_feat = total_features // seq_len + 1
                logger.warning(f" 特征总数 {total_features} "
                              f"不能被序列长度 {seq_len} 整除")
                logger.warning(f" 将使用序列长度={seq_len}, "
                              f"特征数={num_feat}，可能需要填充")
            else:
                logger.info(f"使用默认形状: 序列长度={seq_len}, 特征数={num_feat}")
        
        config.SEQUENCE_LENGTH = seq_len
        num_features = num_feat
        
        # 修复reshape错误：先将数据重塑为(样本数, 序列长度, 特征数)，再重塑为(样本数*序列长度, 特征数)
        try:
            # 检查是否需要调整数据大小
            expected_size = X_train.shape[0] * seq_len * num_feat
            actual_size = X_train.size
            
            if expected_size != actual_size:
                logger.warning(f" 数据大小不匹配: "
                              f"期望 {expected_size}, 实际 {actual_size}")
                
                # 处理大小不匹配的情况
                if actual_size < expected_size:
                    padding_size = expected_size - actual_size
                    logger.info(f" 添加 {padding_size} 个零填充以匹配预期形状")
                    padding = np.zeros(padding_size)
                    X_train_flat = np.append(X_train.flatten(), padding)
                    X_train = X_train_flat.reshape(-1, seq_len * num_feat)
                elif actual_size > expected_size:
                    logger.info(" 截断数据以匹配预期形状")
                    # 计算可以保留的完整样本数
                    samples_to_keep = actual_size // (seq_len * num_feat)
                    new_size = samples_to_keep * seq_len * num_feat
                    X_train = X_train[:new_size].reshape(-1, seq_len * num_feat)
                    y_train = y_train[:samples_to_keep]
            
            # 重塑为3D形状
            X_train_3d = X_train.reshape(X_train.shape[0], seq_len, num_feat)
            # 重塑为2D形状用于StandardScaler
            X_train_2d = X_train_3d.reshape(-1, num_feat)
            
            # 检查数据是否仍然包含无穷大或NaN值
            if np.isinf(X_train_2d).any() or np.isnan(X_train_2d).any():
                logger.warning(" 重塑后的数据仍包含无效值，进行最终清理")
                X_train_2d = np.nan_to_num(X_train_2d, nan=0.0, 
                                         posinf=0.0, neginf=0.0)
            
            # 拟合StandardScaler
            scaler_fit.fit(X_train_2d)
            logger.info(" Scaler拟合成功")
        except ValueError as e:
            logger.error(f" Scaler拟合失败: {str(e)}")
            # 尝试直接拟合，确保数据有效
            X_train_clean = np.nan_to_num(X_train, nan=0.0, 
                                        posinf=0.0, neginf=0.0)
            scaler_fit.fit(X_train_clean)
            logger.info(" 使用原始形状进行Scaler拟合")
        
        joblib.dump(scaler_fit, config.SCALER_PATH)
        logger.info(f" Scaler已保存到 {config.SCALER_PATH}")

        # 调整Windows上的工作进程数量
        num_workers = config.NUM_WORKERS
        if os.name == 'nt' and num_workers > 0:  # Windows平台
            recommended_workers = min(4, os.cpu_count() or 1)
            if num_workers > recommended_workers:
                logger.info(f" 在Windows上检测到较高的工作进程数 "
                           f"({num_workers})，调整为 {recommended_workers}")
                num_workers = recommended_workers
        
        # 关闭persistent_workers以避免内存泄漏
        persistent_workers = False

        # 创建数据集和数据加载器
        if feature_size == 1600:
            seq_len_for_dataset = 32
            num_features_for_dataset = 50
            logger.info(f"为数据集使用固定的序列长度 {seq_len_for_dataset} "
                        f"和特征数 {num_features_for_dataset}")
        else:
            seq_len_for_dataset = config.SEQUENCE_LENGTH
            num_features_for_dataset = num_features
        
        train_dataset = MarketDataset(X_train, y_train, seq_len_for_dataset, 
                                    num_features_for_dataset, scaler_fit)
        val_dataset = MarketDataset(X_val, y_val, seq_len_for_dataset, 
                                  num_features_for_dataset, scaler_fit)

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=device_type == 'cuda',
            persistent_workers=persistent_workers,
            prefetch_factor=2 if num_workers > 0 else None,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=device_type == 'cuda',
            persistent_workers=persistent_workers,
            prefetch_factor=2 if num_workers > 0 else None,
        )

        # 确保模型维度兼容性和Tensor Cores优化
        d_model = config.D_MODEL
        d_hid = config.DIM_FEEDFORWARD
        nhead = config.N_HEAD
        
        # 确保d_model能被nhead整除
        if d_model % nhead != 0:
            d_model = ((d_model + nhead - 1) // nhead) * nhead
            logger.info(f" 为确保兼容性，d_model从 {config.D_MODEL} "
                        f"调整为 {d_model} (必须能被nhead={nhead}整除)")
        
        # 优化Tensor Cores性能
        if tensor_cores_available:
            if d_model % 8 != 0:
                # 计算同时是8和nhead倍数的最小值
                lcm_value = np.lcm(8, nhead)
                d_model = ((d_model + lcm_value - 1) // lcm_value) * lcm_value
                logger.info(f" 为优化Tensor Cores性能，"
                           f"d_model从 {config.D_MODEL} 调整为 {d_model} "
                           f"(同时是8和nhead的倍数)")
            
            if d_hid % 8 != 0:
                d_hid = ((d_hid + 7) // 8) * 8
                logger.info(f" 为优化Tensor Cores性能，"
                           f"d_hid从 {config.DIM_FEEDFORWARD} 调整为 {d_hid}")
        
        # 创建模型
        if feature_size == 1600:
            model_num_features = 50
            logger.info(f"为模型使用固定的特征数量: {model_num_features}")
        else:
            model_num_features = num_features
            
        model = MarketTransformer(
            num_features=model_num_features,
            d_model=d_model,
            nhead=config.N_HEAD,
            d_hid=d_hid,
            nlayers=config.NUM_ENCODER_LAYERS,
            num_classes=config.NUM_CLASSES,
            cnn_out_channels=config.CNN_OUT_CHANNELS,
            dropout=config.DROPOUT,
        ).to(device)
        
        # Tensor Cores优化检查
        if tensor_cores_available and use_amp:
            tensor_core_friendly, tc_warnings = optimize_for_tensor_cores(
                model, batch_size)
            if tensor_core_friendly:
                logger.info(" 模型配置已针对Tensor Cores优化")
            else:
                logger.warning(" 模型配置未完全优化Tensor Cores:")
                for warning in tc_warnings:
                    logger.warning(f"   - {warning}")

        # 损失函数和优化器
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        
        # AdamW优化器配置
        weight_decay = getattr(config, 'WEIGHT_DECAY', 0.01)
        betas = getattr(config, 'BETAS', (0.9, 0.999))
        eps = getattr(config, 'EPS', 1e-8)
        amsgrad = getattr(config, 'AMSGRAD', False)
        
        optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr=config.LEARNING_RATE,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
            amsgrad=amsgrad
        )
        
        logger.info(" AdamW优化器配置:")
        logger.info(f"   - 学习率: {config.LEARNING_RATE:.2e}")
        logger.info(f"   - 权重衰减: {weight_decay}")

        # OneCycleLR学习率调度器
        total_steps = len(train_loader) * config.EPOCHS
        
        max_lr_multiplier = getattr(config, 'MAX_LR_MULTIPLIER', 10)
        pct_start = getattr(config, 'PCT_START', 0.3)
        div_factor = getattr(config, 'DIV_FACTOR', 25.0)
        final_div_factor = getattr(config, 'FINAL_DIV_FACTOR', 1e4)
        anneal_strategy = getattr(config, 'ANNEAL_STRATEGY', 'cos')
        
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=config.LEARNING_RATE * max_lr_multiplier,
            total_steps=total_steps,
            pct_start=pct_start,
            anneal_strategy=anneal_strategy,
            div_factor=div_factor,
            final_div_factor=final_div_factor,
        )
        
        logger.info(" OneCycleLR调度器已配置:")
        logger.info(f"   - 总步数: {total_steps:,}")
        logger.info(f"   - 最大学习率: {config.LEARNING_RATE * max_lr_multiplier:.2e}")

        early_stopping = EarlyStopping(
            patience=config.EARLY_STOPPING_PATIENCE,
            min_delta=config.EARLY_STOPPING_MIN_DELTA,
        )
        monitor = TrainingMonitor()
        best_val_accuracy = 0.0

        if os.path.exists(config.MODEL_SAVE_PATH):
            create_backup(config.MODEL_SAVE_PATH, config.MODEL_BACKUP_DIR, config.MAX_BACKUP_COUNT)

        logger.info(" 开始训练...")
        training_start_time = time.time()
        
        # 尝试加载检查点
        checkpoint_path = os.path.join(checkpoint_dir, "latest_checkpoint.pt")
        start_epoch = 0
        
        if os.path.exists(checkpoint_path):
            try:
                logger.info(" 发现检查点文件，尝试从中恢复训练...")
                checkpoint = torch.load(checkpoint_path, map_location=device)
                model.load_state_dict(checkpoint['model_state_dict'])
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                start_epoch = checkpoint['epoch'] + 1
                best_val_accuracy = checkpoint['best_val_accuracy']
                
                # 恢复监控器状态
                if 'monitor_state' in checkpoint:
                    monitor_state = checkpoint['monitor_state']
                    monitor.train_losses = monitor_state['train_losses']
                    monitor.val_losses = monitor_state['val_losses']
                    monitor.train_accuracies = monitor_state['train_accuracies']
                    monitor.val_accuracies = monitor_state['val_accuracies']
                    monitor.epoch_times = monitor_state['epoch_times']
                
                logger.info(f" 成功从检查点恢复训练 "
                           f"(从第 {start_epoch} 轮继续)")
            except Exception as e:
                logger.warning(f" 加载检查点失败: {str(e)}，"
                              "将从头开始训练")
                start_epoch = 0

        for epoch in range(start_epoch, config.EPOCHS):
            epoch_start_time = time.time()

            # 清理设备缓存
            try:
                if device_type == 'cuda':
                    torch.cuda.empty_cache()
                elif device_type == 'xpu':
                    torch.xpu.empty_cache()
                gc.collect()
            except Exception as e:
                logger.warning(f"清理设备缓存时出错: {str(e)}")

            model.train()
            train_loss, train_correct, train_total = 0.0, 0, 0
            train_loop = tqdm(train_loader, 
                            desc=f"Epoch {epoch+1}/{config.EPOCHS} [训练]", 
                            leave=False, position=0)
            
            # 监控梯度缩放器统计
            scale_stats = []
            # TODO: 考虑添加更详细的梯度统计
            
            for features, labels in train_loop:
                try:
                    features = features.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                    
                    # 更高效的梯度清零
                    optimizer.zero_grad(set_to_none=True)

                    # 使用autocast包装前向传播
                    if use_amp:
                        with autocast(device_type=amp_device_type, enabled=True):
                            outputs = model(features)
                            loss = criterion(outputs, labels)
                    else:
                        outputs = model(features)
                        loss = criterion(outputs, labels)

                    # 使用scaler进行反向传播
                    if use_amp:
                        scaler.scale(loss).backward()
                        # 记录当前缩放因子
                        scale_stats.append(scaler.get_scale())
                        
                        # 检查是否有梯度溢出
                        scaler.unscale_(optimizer)
                        
                        # 梯度裁剪 - 防止梯度爆炸
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()

                    # 每个batch后更新学习率
                    scheduler.step()

                    train_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    train_total += labels.size(0)
                    train_correct += (predicted == labels).sum().item()
                    current_acc = (train_correct / train_total) * 100
                    train_loop.set_postfix(
                        loss=loss.item(), 
                        acc=f"{current_acc:.2f}%"
                    )
                    
                    # 释放不需要的张量
                    del outputs, loss, predicted
                    
                    # 每50个batch清理一次缓存
                    batch_idx = len(train_loop) - train_loop.total + train_loop.n
                    if batch_idx % 50 == 0:
                        try:
                            if device_type == 'cuda':
                                torch.cuda.empty_cache()
                            elif device_type == 'xpu':
                                torch.xpu.empty_cache()
                        except Exception:
                            pass
                    
                except RuntimeError as e:
                    if "CUDA out of memory" in str(e):
                        logger.error(f" CUDA内存不足: {str(e)}")
                        logger.info(" 尝试减小批次大小或模型大小，"
                                   "或增加梯度累积步数")
                        
                        # 尝试释放内存
                        try:
                            if device_type == 'cuda':
                                torch.cuda.empty_cache()
                            elif device_type == 'xpu':
                                torch.xpu.empty_cache()
                            gc.collect()
                        except Exception as mem_e:
                            logger.warning(f"释放内存时出错: {str(mem_e)}")
                        
                        # 自动降低批次大小重新开始
                        if epoch == start_epoch and batch_size > 8:
                            new_batch_size = batch_size // 2
                            logger.info(f" 自动将批次大小从 {batch_size} "
                                       f"减小到 {new_batch_size} 并重新开始训练")
                            config.BATCH_SIZE = new_batch_size
                            return train_model()
                        else:
                            # 保存检查点
                            try:
                                save_checkpoint(model, optimizer, scheduler, 
                                              epoch-1, best_val_accuracy, 
                                              monitor, checkpoint_dir)
                                logger.info(f" 已保存检查点到 "
                                           f"{checkpoint_path}")
                            except Exception as save_err:
                                logger.error(f" 保存检查点失败: "
                                            f"{str(save_err)}")
                            return
                    else:
                        logger.error(f" 训练过程中出错: {str(e)}")
                        return

            avg_train_loss = train_loss / len(train_loader)
            train_accuracy = train_correct / train_total

            model.eval()
            val_loss, val_correct, val_total = 0.0, 0, 0
            val_loop = tqdm(val_loader, 
                          desc=f"Epoch {epoch+1}/{config.EPOCHS} [验证]", 
                          leave=False, position=0)
            
            with torch.no_grad():
                for features, labels in val_loop:
                    try:
                        features = features.to(device, non_blocking=True)
                        labels = labels.to(device, non_blocking=True)
                        
                        # 验证阶段也使用autocast
                        if use_amp:
                            with autocast(device_type=amp_device_type, enabled=True):
                                outputs = model(features)
                                loss = criterion(outputs, labels)
                        else:
                            outputs = model(features)
                            loss = criterion(outputs, labels)
                        
                        val_loss += loss.item()
                        _, predicted = torch.max(outputs.data, 1)
                        val_total += labels.size(0)
                        val_correct += (predicted == labels).sum().item()
                        current_val_acc = (val_correct / val_total) * 100
                        val_loop.set_postfix(
                            loss=loss.item(), 
                            acc=f"{current_val_acc:.2f}%"
                        )
                        
                        # 释放不需要的张量
                        del outputs, loss, predicted
                        
                    except Exception as e:
                        logger.error(f" 验证过程中出错: {str(e)}")
                        continue

            avg_val_loss = val_loss / len(val_loader)
            val_accuracy = val_correct / val_total

            epoch_time = time.time() - epoch_start_time
            
            # 获取GPU内存使用情况
            gpu_mem = get_gpu_memory_info() if device_type == 'cuda' else None
            
            monitor.update(avg_train_loss, avg_val_loss, train_accuracy, 
                         val_accuracy, epoch_time, gpu_mem)

            # 获取前一轮的指标用于趋势显示
            prev_train_loss = (monitor.train_losses[-2] 
                             if len(monitor.train_losses) > 1 else None)
            prev_val_loss = (monitor.val_losses[-2] 
                           if len(monitor.val_losses) > 1 else None)
            prev_train_acc = (monitor.train_accuracies[-2] 
                            if len(monitor.train_accuracies) > 1 else None)
            prev_val_acc = (monitor.val_accuracies[-2] 
                          if len(monitor.val_accuracies) > 1 else None)

            # 计算趋势箭头和颜色
            train_loss_arrow = monitor.get_trend_arrow(avg_train_loss, prev_train_loss)
            val_loss_arrow = monitor.get_trend_arrow(avg_val_loss, prev_val_loss)
            train_acc_arrow = monitor.get_trend_arrow(train_accuracy, prev_train_acc)
            val_acc_arrow = monitor.get_trend_arrow(val_accuracy, prev_val_acc)

            train_loss_color = monitor.get_color_code(avg_train_loss, is_loss=True)
            val_loss_color = monitor.get_color_code(avg_val_loss, is_loss=True)
            train_acc_color = monitor.get_color_code(train_accuracy, is_loss=False)
            val_acc_color = monitor.get_color_code(val_accuracy, is_loss=False)

            fitting_status = monitor.detect_overfitting(
                window=config.OVERFITTING_WINDOW)
            remaining_time = monitor.estimate_remaining_time(epoch + 1, config.EPOCHS)
            avg_epoch_time = np.mean(monitor.epoch_times)

            print(f"\n{'='*80}")
            print(f" Epoch {epoch+1}/{config.EPOCHS} | "
                  f" 用时: {epoch_time:.1f}s | "
                  f" 剩余: {remaining_time}")
            print(f" 训练损失: {train_loss_color}"
                  f"{avg_train_loss:.4f}\033[0m {train_loss_arrow} | "
                  f" 训练准确率: {train_acc_color}"
                  f"{train_accuracy:.4f}\033[0m {train_acc_arrow}")
            print(f" 验证损失: {val_loss_color}"
                  f"{avg_val_loss:.4f}\033[0m {val_loss_arrow} | "
                  f" 验证准确率: {val_acc_color}"
                  f"{val_accuracy:.4f}\033[0m {val_acc_arrow}")
            print(f" 拟合状态: {fitting_status}")
            print(f" 平均训练速度: {avg_epoch_time:.1f}s/epoch")
            
            # 显示GPU内存使用情况
            if gpu_mem:
                print(f" GPU内存: 已分配 {gpu_mem['allocated']:.2f}GB / "
                      f"总计 {gpu_mem['total']:.2f}GB ({gpu_mem['utilization']:.1f}%)")
            
            # 显示AMP统计信息
            if use_amp and scale_stats:
                avg_scale = sum(scale_stats) / len(scale_stats)
                min_scale = min(scale_stats)
                max_scale = max(scale_stats)
                print(f" AMP缩放因子: 平均 {avg_scale:.1f}, "
                      f"最小 {min_scale:.1f}, 最大 {max_scale:.1f}")
                
                # 检测梯度缩放问题
                if min_scale < 1.0:
                    print("\033[93m 检测到梯度缩放因子过小，"
                          "可能存在数值不稳定问题\033[0m")
            
            print(f"{'='*80}")

            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
                create_backup(config.MODEL_SAVE_PATH, config.MODEL_BACKUP_DIR, config.MAX_BACKUP_COUNT)
                logger.info(f" 发现更好的模型！"
                           f"验证准确率达到 {val_accuracy:.4f}，模型已保存并备份")

            # 保存训练检查点
            save_checkpoint(model, optimizer, scheduler, epoch, 
                          best_val_accuracy, monitor, checkpoint_dir)

            if early_stopping(avg_val_loss, model):
                logger.info(f" Early Stopping 触发！"
                           f"在第 {epoch+1} 轮停止训练")
                break

        total_training_time = time.time() - training_start_time
        hours, rem = divmod(total_training_time, 3600)
        minutes, seconds = divmod(rem, 60)

        print(f"\n 训练完成！")
        print(f" 总训练时间: {int(hours)}h {int(minutes)}m {int(seconds)}s")
        print(f" 最佳验证准确率: {best_val_accuracy:.4f}")
        print(f" 模型已保存到: {config.MODEL_SAVE_PATH}")
        
    except Exception as e:
        logger.error(f" 训练过程中发生错误: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())


if __name__ == "__main__":
    train_model()