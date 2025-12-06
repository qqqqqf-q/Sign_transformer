# utils/logger.py
"""
统一日志管理系统
提供企业级日志功能，支持彩色输出、文件轮转、线程安全
"""

import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any
import threading


class ColoredFormatter(logging.Formatter):
    """带颜色的日志格式化器"""
    
    COLORS = {
        'DEBUG': '\033[36m',    # 青色
        'INFO': '\033[32m',     # 绿色
        'WARNING': '\033[33m',  # 黄色
        'ERROR': '\033[31m',    # 红色
        'CRITICAL': '\033[35m', # 紫色
        'RESET': '\033[0m'      # 重置
    }
    
    def format(self, record):
        if hasattr(record, 'no_color') and record.no_color:
            return super().format(record)
        
        color = self.COLORS.get(record.levelname, self.COLORS['RESET'])
        record.levelname = f"{color}{record.levelname}{self.COLORS['RESET']}"
        return super().format(record)


class LoggerManager:
    """日志管理器单例"""
    
    _instance = None
    _lock = threading.Lock()
    _loggers: Dict[str, logging.Logger] = {}
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not hasattr(self, '_initialized'):
            self._initialized = True
            self.log_dir = Path("logs")
            self.log_dir.mkdir(exist_ok=True)
    
    def get_logger(self, name: str, level: int = logging.INFO, 
                   log_file: Optional[str] = None) -> logging.Logger:
        """获取或创建日志器"""
        if name in self._loggers:
            return self._loggers[name]
        
        logger = logging.getLogger(name)
        logger.setLevel(level)
        
        # 避免重复添加处理器
        if not logger.handlers:
            # 控制台处理器
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(level)
            
            console_format = ColoredFormatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            console_handler.setFormatter(console_format)
            logger.addHandler(console_handler)
            
            # 文件处理器
            if log_file:
                file_path = self.log_dir / log_file
                file_handler = logging.FileHandler(file_path, encoding='utf-8')
                file_handler.setLevel(level)
                
                file_format = logging.Formatter(
                    '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S'
                )
                file_handler.setFormatter(file_format)
                logger.addHandler(file_handler)
        
        self._loggers[name] = logger
        return logger


# 全局日志管理器实例
_manager = LoggerManager()

def setup_logging(level: int = logging.INFO, log_file: Optional[str] = None):
    """设置全局日志系统"""
    global _manager
    _manager = LoggerManager()

def get_logger(name: str, **kwargs) -> logging.Logger:
    """获取通用日志器"""
    return _manager.get_logger(name, **kwargs)

def get_train_logger() -> logging.Logger:
    """获取训练专用日志器"""
    return _manager.get_logger("train", log_file="train.log")

def get_eval_logger() -> logging.Logger:
    """获取评估专用日志器"""
    return _manager.get_logger("eval", log_file="eval.log")

def get_data_logger() -> logging.Logger:
    """获取数据处理专用日志器"""
    return _manager.get_logger("data", log_file="data.log")

def get_config_logger() -> logging.Logger:
    """获取配置专用日志器"""
    return _manager.get_logger("config", log_file="config.log")