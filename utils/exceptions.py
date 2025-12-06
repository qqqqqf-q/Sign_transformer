# utils/exceptions.py
"""
统一异常处理系统
提供专业的异常处理机制和错误恢复功能
"""

import logging
import traceback
import functools
from typing import Type, Optional, Any, Callable, Dict
from contextlib import contextmanager


# 项目专用异常类
class SignTransformerError(Exception):
    """项目基础异常类"""
    pass

class ConfigurationError(SignTransformerError):
    """配置相关错误"""
    pass

class DataProcessingError(SignTransformerError):
    """数据处理错误"""
    pass

class ModelError(SignTransformerError):
    """模型相关错误"""
    pass

class TrainingError(SignTransformerError):
    """训练过程错误"""
    pass

class EvaluationError(SignTransformerError):
    """评估过程错误"""
    pass

class ResourceError(SignTransformerError):
    """资源相关错误（内存、GPU等）"""
    pass


def log_and_raise(exception_class: Type[Exception], message: str, 
                 logger_name: str = "main"):
    """记录错误并抛出异常"""
    logger = logging.getLogger(logger_name)
    logger.error(message)
    raise exception_class(message)


@contextmanager
def ErrorContext(operation: str, logger_name: str = "main"):
    """错误上下文管理器"""
    logger = logging.getLogger(logger_name)
    try:
        logger.debug(f"开始执行: {operation}")
        yield
        logger.debug(f"完成执行: {operation}")
    except Exception as e:
        logger.error(f"执行失败 {operation}: {str(e)}")
        logger.debug(f"详细错误信息:\n{traceback.format_exc()}")
        raise


def handle_errors(exception_mapping: Optional[Dict[Type[Exception], str]] = None,
                 logger_name: str = "main",
                 reraise: bool = True):
    """通用错误处理装饰器"""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            logger = logging.getLogger(logger_name)
            try:
                return func(*args, **kwargs)
            except Exception as e:
                error_type = type(e)
                
                # 查找错误映射
                if exception_mapping and error_type in exception_mapping:
                    message = exception_mapping[error_type]
                    logger.error(f"{func.__name__} - {message}: {str(e)}")
                else:
                    logger.error(f"{func.__name__} 执行失败: {str(e)}")
                
                logger.debug(f"详细错误信息:\n{traceback.format_exc()}")
                
                if reraise:
                    raise
                return None
        return wrapper
    return decorator


# 专用错误处理装饰器
def handle_config_errors(func: Callable) -> Callable:
    """配置错误处理装饰器"""
    return handle_errors({
        FileNotFoundError: "配置文件未找到",
        KeyError: "配置项缺失",
        ValueError: "配置值无效"
    }, "config")(func)


def handle_data_errors(func: Callable) -> Callable:
    """数据处理错误装饰器"""
    return handle_errors({
        FileNotFoundError: "数据文件未找到",
        ValueError: "数据格式错误",
        KeyError: "数据字段缺失"
    }, "data")(func)


def handle_training_errors(func: Callable) -> Callable:
    """训练错误处理装饰器"""
    return handle_errors({
        RuntimeError: "训练运行时错误",
        ValueError: "训练参数错误",
        FileNotFoundError: "训练文件未找到"
    }, "train")(func)


def handle_eval_errors(func: Callable) -> Callable:
    """评估错误处理装饰器"""
    return handle_errors({
        FileNotFoundError: "评估文件未找到",
        RuntimeError: "评估运行时错误",
        ValueError: "评估参数错误"
    }, "eval")(func)


def safe_execute(func: Callable, *args, default_return: Any = None, 
                logger_name: str = "main", **kwargs) -> Any:
    """安全执行函数，捕获所有异常"""
    logger = logging.getLogger(logger_name)
    try:
        return func(*args, **kwargs)
    except Exception as e:
        logger.error(f"安全执行失败 {func.__name__}: {str(e)}")
        logger.debug(f"详细错误信息:\n{traceback.format_exc()}")
        return default_return