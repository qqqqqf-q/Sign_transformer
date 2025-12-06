import torch
import os
import argparse
from utils.logger import get_config_logger

logger = get_config_logger()

# 安全的异常处理导入
try:
    from ..utils.exceptions import handle_config_errors
except ImportError:
    # 当作为独立模块运行时的回退
    def handle_config_errors(func):
        return func

# 全局单例控制 - 确保整个程序运行期间只检测一次
class _DetectionPrintControl:
    _instance = None
    detection_printed = False
    config_info_printed = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

_detection_control = _DetectionPrintControl()


class ConfigSelector:
    """配置选择器"""

    def __init__(self):
        self.available_configs = {
            'cuda': 'config_cuda',
            'xpu': 'config_xpu',
            'cpu': 'config_cpu',
            'dml': 'config_dml',
            'directml': 'config_dml',
            'auto': 'auto_detect'
        }

    @handle_config_errors
    def detect_directml(self) -> bool:
        """
        检测 DirectML 支持
        
        Returns:
            bool: 是否支持 DirectML
        """
        try:
            import torch_directml
            if torch_directml.is_available():
                device_count = (torch_directml.device_count()
                              if hasattr(torch_directml, 'device_count') else 1)
                logger.info(f"检测到DirectML设备: {device_count}个")
                logger.info("支持AMD/Intel显卡加速")
                return True
        except ImportError:
            pass
        return False

    def detect_xpu(self):
        """检测Intel Arc XPU支持"""
        try:
            if torch.xpu.is_available():
                return True
        except (ImportError, AttributeError, RuntimeError):
            pass
        return False

    def detect_best_config(self):
        """自动检测最佳配置"""
        # 优先级: CUDA > XPU > DirectML > CPU

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = (torch.cuda.get_device_properties(0).total_memory
                         / 1024**3)

            if not ConfigSelector._detection_printed:
                ConfigSelector._detection_printed = True

            if gpu_memory >= 4.0:
                return 'cuda'
            else:
                if not ConfigSelector._detection_printed:
                    logger.warning("NVIDIA显存不足，检查其他GPU选项...")

        if self.detect_xpu():
            global _detection_control
            _detection_control.detection_printed = True
            return 'xpu'

        if self.detect_directml():
            if not ConfigSelector._detection_printed:
                logger.info("推荐使用DirectML配置 (AMD/Intel GPU加速)")
                ConfigSelector._detection_printed = True
            return 'dml'

        if not ConfigSelector._detection_printed:
            cpu_count = os.cpu_count()
            logger.info(f"检测到CPU核心数: {cpu_count}")
            logger.info("推荐使用CPU优化配置")
            ConfigSelector._detection_printed = True
        return 'cpu'

    def load_config(self, config_type='auto'):
        """加载指定配置"""
        if config_type == 'auto':
            config_type = self.detect_best_config()

        try:
            if config_type == 'cuda':
                from . import config_cuda as config
                if hasattr(config, 'print_config_info'):
                    config.print_config_info()
            elif config_type == 'xpu':
                from . import config_xpu as config
                if hasattr(config, 'print_config_info'):
                    config.print_config_info()
            elif config_type == 'cpu':
                from . import config_cpu as config
                logger.info("已加载CPU优化配置")
            elif config_type in ['dml', 'directml']:
                from . import config_dml as config
                logger.info("已加载DirectML优化配置")
            else:
                raise ValueError(f"未知的配置类型: {config_type}")

            return config, config_type

        except ImportError as e:
            logger.error(f"配置加载失败: {e}")
            logger.warning("回退到默认配置")
            import sys
            sys.path.append('..')
            import config
            return config, 'default'

    def print_config_info(self, config, config_type):
        """打印配置信息"""
        global _detection_control
        if not _detection_control.config_info_printed:
            logger.info(f"\n{'='*60}")
            logger.info(f"当前配置: {config_type.upper()}")
            logger.info(f"设备: {config.DEVICE}")
            logger.info(f"批次大小: {config.BATCH_SIZE}")
            logger.info(f"模型维度: {config.D_MODEL}")
            logger.info(f"训练轮数: {config.EPOCHS}")
            logger.info(f"混合精度: {'启用' if config.USE_AMP else '禁用'}")
            logger.info(f"学习率: {config.LEARNING_RATE}")
            logger.info(f"{'='*60}\n")
            _detection_control.config_info_printed = True


def get_config_from_args():
    """从命令行参数获取配置"""
    parser = argparse.ArgumentParser(description='选择训练配置')
    parser.add_argument(
        '--config',
        type=str,
        default='auto',
        choices=['auto', 'cuda', 'xpu', 'cpu', 'dml', 'directml'],
        help='选择配置类型 (auto/cuda/xpu/cpu/dml/directml)'
    )

    args = parser.parse_args()
    return args.config


def load_optimal_config(config_type=None):
    """加载最优配置"""
    selector = ConfigSelector()

    if config_type is None:
        config_type = 'auto'

    config, actual_type = selector.load_config(config_type)
    selector.print_config_info(config, actual_type)

    return config, actual_type


if __name__ == "__main__":
    config_type = get_config_from_args()
    config, actual_type = load_optimal_config(config_type)

    logger.info("配置加载完成")
    logger.info("使用方法: from config.config_selector import load_optimal_config")
    logger.info("然后调用: config, config_type = load_optimal_config('auto')")