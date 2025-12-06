import threading
from typing import Optional, Tuple, Any

# 安全的相对导入处理
try:
    from ..utils.logger import get_config_logger
    from ..utils.exceptions import ConfigurationError, handle_config_errors
except ImportError:
    # 当作为独立模块运行时的回退导入
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    from utils.logger import get_config_logger
    from utils.exceptions import ConfigurationError, handle_config_errors


class GlobalConfig:
    """
    全局配置单例类
    
    提供线程安全的配置管理，支持自动检测最佳配置
    遵循单例模式确保全局配置的一致性
    """
    _instance = None
    _lock = threading.Lock()
    _config = None
    _config_type = None
    _initialized = False
    
    # 全局打印控制标志
    _init_message_printed = False
    _config_detection_printed = False
    _config_loaded_printed = False

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super(GlobalConfig, cls).__new__(cls)
        return cls._instance

    @handle_config_errors
    def initialize(self, config_type: str = 'auto') -> Tuple[Any, str]:
        """
        初始化配置系统
        
        Args:
            config_type: 配置类型 ('auto', 'cuda', 'xpu', 'cpu', 'dml')
            
        Returns:
            Tuple[Any, str]: (配置对象, 实际配置类型)
            
        Raises:
            ConfigurationError: 配置初始化失败时抛出
        """
        logger = get_config_logger()
        if self._initialized:
            return self._config, self._config_type

        with self._lock:
            if self._initialized:
                return self._config, self._config_type

            if not GlobalConfig._init_message_printed:
                logger.info("正在初始化全局配置系统...")
                GlobalConfig._init_message_printed = True

            try:
                from .config_selector import ConfigSelector
                selector = ConfigSelector()

                if config_type == 'auto':
                    logger.info("自动检测最佳配置类型")
                    config_type = selector.detect_best_config()
                    logger.info(f"检测到的配置类型: {config_type}")

                self._config, self._config_type = selector.load_config(config_type)
                logger.info(f"配置初始化成功: {self._config_type}")
                
                self._initialized = True

            except Exception as e:
                logger.error(f"配置初始化失败: {e}")
                logger.warning("回退到默认配置")
                
                try:
                    import sys
                    sys.path.append('..')
                    import config
                    self._config = config
                    self._config_type = 'default'
                    self._initialized = True
                    logger.info("默认配置加载成功")
                except Exception as fallback_error:
                    raise ConfigurationError(
                        f"配置初始化和回退都失败: 原始错误={e}, 回退错误={fallback_error}"
                    )

        return self._config, self._config_type

    def get_config(self) -> Tuple[Any, str]:
        """
        获取当前配置
        
        Returns:
            Tuple[Any, str]: (配置对象, 配置类型)
        """
        if not self._initialized:
            return self.initialize()
        return self._config, self._config_type

    def reset(self) -> None:
        """
        重置配置系统
        
        注意：重置后需要重新调用initialize()才能使用
        """
        logger = get_config_logger()
        logger.info("重置全局配置系统")
        with self._lock:
            self._config = None
            self._config_type = None
            self._initialized = False


_global_config = GlobalConfig()


def get_global_config(config_type: str = 'auto') -> Tuple[Any, str]:
    """
    获取全局配置的便捷函数
    
    Args:
        config_type: 配置类型，默认为'auto'自动检测
        
    Returns:
        Tuple[Any, str]: (配置对象, 实际配置类型)
    """
    if not _global_config._initialized:
        return _global_config.initialize(config_type)
    return _global_config.get_config()


def reset_global_config() -> None:
    """
    重置全局配置的便捷函数
    
    重置后需要重新获取配置才能使用
    """
    _global_config.reset()