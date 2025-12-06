# sign_transformer/evaluate.py - 优化版本
"""
模型评估模块
提供统一的模型评估功能，支持多种设备类型和完整的性能监控
"""

import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import warnings
import os
import gc
from typing import Tuple, Dict, List, Optional, Any
from pathlib import Path

# 导入统一的工具模块
from utils.logger import get_eval_logger, get_logger
from utils.exceptions import (
    EvaluationError, ModelError, ConfigurationError, ResourceError,
    handle_eval_errors, ErrorContext, log_and_raise
)

# 条件导入设备支持
try:
    import torch_directml
    DML_AVAILABLE = True
except ImportError:
    DML_AVAILABLE = False

try:
    XPU_AVAILABLE = torch.xpu.is_available()
except (ImportError, AttributeError):
    XPU_AVAILABLE = False

# 初始化日志器
logger = get_eval_logger()

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# 设置matplotlib支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

@handle_eval_errors
def _get_config() -> Tuple[Any, str]:
    """延迟获取全局配置，避免模块导入时重复初始化"""
    try:
        from config.global_config import get_global_config
        config, config_type = get_global_config('auto')
        logger.debug(f"成功加载配置: {config_type}")
        return config, config_type
    except ImportError as e:
        logger.warning(f"无法加载全局配置，使用默认配置: {e}")
        import config
        
        # 确保默认config有必要的属性
        if not hasattr(config, 'DEVICE'):
            logger.warning("默认配置缺少DEVICE属性，添加默认设备")
            config.DEVICE = config.get_device() if hasattr(config, 'get_device') else 'cpu'
        
        return config, 'default'

from model import MarketTransformer
from dataset import MarketDataset

@handle_eval_errors
def check_device_compatibility(device_type: str) -> Dict[str, Any]:
    """检查设备兼容性和功能支持"""
    if device_type == 'xpu':
        return _check_xpu_compatibility()
    elif device_type == 'cuda':
        return _check_cuda_compatibility()
    elif device_type == 'privateuseone':
        return _check_dml_compatibility()
    else:
        return {"available": True, "device_name": "CPU", "reason": "CPU设备"}


def _check_xpu_compatibility() -> Dict[str, Any]:
    """检查Intel Arc XPU兼容性"""
    if not XPU_AVAILABLE:
        return {
            "available": False,
            "reason": "PyTorch XPU支持不可用"
        }
    
    try:
        device_count = torch.xpu.device_count()
        current_device = torch.xpu.current_device()
        device_name = torch.xpu.get_device_name(current_device)
        device_props = torch.xpu.get_device_properties(current_device)
        xpu_memory = device_props.total_memory / 1024**3
        
        # 测试基本操作
        test_tensor = torch.ones(1).to("xpu")
        del test_tensor  # 立即清理
        
        return {
            "available": True,
            "device_count": device_count,
            "device_name": device_name,
            "xpu_memory": f"{xpu_memory:.1f} GB",
            "max_work_group_size": device_props.max_work_group_size,
            "basic_ops_work": True
        }
    except Exception as e:
        return {"available": False, "reason": f"XPU兼容性检查失败: {str(e)}"}


def _check_cuda_compatibility() -> Dict[str, Any]:
    """检查CUDA兼容性"""
    if not torch.cuda.is_available():
        return {"available": False, "reason": "CUDA不可用"}
    
    try:
        device_name = torch.cuda.get_device_name(0)
        memory_info = torch.cuda.get_device_properties(0)
        total_memory = memory_info.total_memory / 1024**3
        
        return {
            "available": True,
            "device_name": device_name,
            "cuda_memory": f"{total_memory:.1f} GB",
            "basic_ops_work": True
        }
    except Exception as e:
        return {"available": False, "reason": f"CUDA兼容性检查失败: {str(e)}"}


def _check_dml_compatibility() -> Dict[str, Any]:
    """检查DirectML兼容性"""
    if not DML_AVAILABLE:
        return {"available": False, "reason": "DirectML不可用"}
    
    try:
        return {
            "available": True,
            "device_name": "DirectML",
            "basic_ops_work": True
        }
    except Exception as e:
        return {"available": False, "reason": f"DirectML兼容性检查失败: {str(e)}"}


class ModelEvaluator:
    """模型评估器类"""
    
    def __init__(self, config: Any, config_type: str):
        self.config = config
        self.config_type = config_type
        self.device = config.DEVICE
        self.device_type = getattr(config.DEVICE, 'type', str(config.DEVICE))
        self.logger = get_eval_logger()
        
    @handle_eval_errors
    def setup_device(self) -> str:
        """设置和验证评估设备"""
        device_name = self._get_device_name()
        self.logger.info(f"使用设备: {self.device} ({device_name})")
        
        # 检查设备兼容性
        compatibility_info = check_device_compatibility(self.device_type)
        if compatibility_info["available"]:
            self.logger.info("设备兼容性检查通过")
            for key, value in compatibility_info.items():
                if key not in ["available", "reason"]:
                    self.logger.debug(f"  {key}: {value}")
        else:
            self.logger.warning(f"设备兼容性检查失败: {compatibility_info['reason']}")
            
        return device_name
    
    def _get_device_name(self) -> str:
        """获取设备名称"""
        try:
            if self.device_type == 'privateuseone':
                return "DirectML"
            elif self.device_type == 'cuda':
                return torch.cuda.get_device_name(0)
            elif self.device_type == 'xpu':
                return torch.xpu.get_device_name(0)
            else:
                return "CPU"
        except Exception as e:
            self.logger.warning(f"获取设备名称失败: {e}")
            return f"未知设备 ({self.device_type})"
    
    @handle_eval_errors
    def load_and_prepare_data(self) -> Tuple[np.ndarray, np.ndarray, int, int]:
        """加载和准备评估数据"""
        with ErrorContext("数据加载", "eval"):
            self.logger.info("加载评估数据...")
            
            if not Path(self.config.TRAINING_CSV_PATH).exists():
                log_and_raise(
                    EvaluationError,
                    f"训练数据文件不存在: {self.config.TRAINING_CSV_PATH}",
                    "eval"
                )
            
            raw_data = pd.read_csv(self.config.TRAINING_CSV_PATH)
            labels = raw_data['label'].values
            features_flat = raw_data.drop('label', axis=1).values
            
            self.logger.info(f"数据形状: {features_flat.shape}")
            
            # 确定最优的序列长度和特征数
            seq_len, num_features = self._determine_optimal_shape(features_flat.shape[1])
            
            return features_flat, labels, seq_len, num_features
    
    def _determine_optimal_shape(self, total_features: int) -> Tuple[int, int]:
        """确定最优的序列长度和特征数组合"""
        self.logger.info(f"特征总数: {total_features}")
        
        # 寻找可能的形状配置
        possible_shapes = []
        for seq_len in [20, 25, 32, 40, 50, 60, 80]:
            if total_features % seq_len == 0:
                num_feat = total_features // seq_len
                possible_shapes.append((seq_len, num_feat))
        
        self.logger.debug(f"可能的形状配置: {possible_shapes}")
        
        if possible_shapes:
            # 选择最接近配置中序列长度的形状
            closest_shape = min(
                possible_shapes, 
                key=lambda x: abs(x[0] - self.config.SEQUENCE_LENGTH)
            )
            seq_len, num_features = closest_shape
            self.logger.info(f"选择形状: 序列长度={seq_len}, 特征数={num_features}")
        else:
            # 使用默认配置
            seq_len = self.config.SEQUENCE_LENGTH
            num_features = total_features // seq_len
            self.logger.warning(
                f"使用默认形状: 序列长度={seq_len}, 特征数={num_features}"
            )
            
        return seq_len, num_features
    @handle_eval_errors
    def load_scaler_and_model(self, features_flat: np.ndarray, seq_len: int, 
                             num_features: int) -> Tuple[Any, Any, DataLoader]:
        """加载标准化器和模型"""
        with ErrorContext("模型和标准化器加载", "eval"):
            # 加载标准化器
            scaler = self._load_scaler()
            
            # 准备测试数据
            test_loader = self._prepare_test_data(features_flat, seq_len, num_features, scaler)
            
            # 加载模型
            model = self._load_model(num_features)
            
            return scaler, model, test_loader
    
    def _load_scaler(self) -> Any:
        """加载标准化器"""
        try:
            if not Path(self.config.SCALER_PATH).exists():
                log_and_raise(
                    EvaluationError,
                    f"标准化器文件不存在: {self.config.SCALER_PATH}",
                    "eval"
                )
            
            scaler = joblib.load(self.config.SCALER_PATH)
            self.logger.info(f"成功加载标准化器，特征数: {scaler.n_features_in_}")
            return scaler
            
        except Exception as e:
            log_and_raise(
                EvaluationError,
                f"加载标准化器失败: {str(e)}",
                "eval"
            )
    
    def _prepare_test_data(self, features_flat: np.ndarray, seq_len: int, 
                          num_features: int, scaler: Any) -> DataLoader:
        """准备测试数据"""
        # 从原始数据中获取正确的标签
        raw_data = pd.read_csv(self.config.TRAINING_CSV_PATH)
        labels = raw_data['label'].values
        
        # 检查类别分布，避免分层采样时出错
        unique_labels, label_counts = np.unique(labels, return_counts=True)
        self.logger.info(f"标签分布: {dict(zip(unique_labels, label_counts))}")
        
        # 判断是否可以进行分层采样
        can_stratify = all(count >= 2 for count in label_counts)
        stratify_param = labels if can_stratify else None
        
        if not can_stratify:
            self.logger.warning("某些类别样本数不足2个，将使用随机分割而非分层分割")
        
        # 获取测试集
        _, X_test, _, y_test = train_test_split(
            features_flat, labels,
            test_size=self.config.VALIDATION_SPLIT,
            random_state=42,
            stratify=stratify_param
        )
        
        self.logger.info(f"测试集样本数: {len(X_test)}")
        
        # 创建数据集
        test_dataset = MarketDataset(X_test, y_test, seq_len, num_features, scaler)
        
        # 优化DataLoader配置
        num_workers = self._get_optimal_num_workers()
        pin_memory = self.device_type == 'cuda'
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config.BATCH_SIZE,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory
        )
        
        return test_loader
    
    def _get_optimal_num_workers(self) -> int:
        """获取最优的工作进程数"""
        num_workers = getattr(self.config, 'NUM_WORKERS', 0)
        if os.name == 'nt' and num_workers > 0:  # Windows平台优化
            recommended_workers = min(4, os.cpu_count() or 1)
            if num_workers > recommended_workers:
                self.logger.info(
                    f"Windows平台调整工作进程数: {num_workers} -> {recommended_workers}"
                )
                return recommended_workers
        return num_workers
    
    def _load_model(self, num_features: int) -> torch.nn.Module:
        """加载训练好的模型"""
        if not Path(self.config.MODEL_SAVE_PATH).exists():
            log_and_raise(
                ModelError,
                f"模型文件不存在: {self.config.MODEL_SAVE_PATH}",
                "eval"
            )
        
        try:
            # 加载模型状态字典
            state_dict = torch.load(self.config.MODEL_SAVE_PATH, map_location=self.device)
            
            # 从状态字典中推断模型配置
            model_num_features = self._infer_model_features(state_dict, num_features)
            
            # 创建模型
            model = MarketTransformer(
                num_features=model_num_features,
                d_model=self.config.D_MODEL,
                nhead=self.config.N_HEAD,
                d_hid=self.config.DIM_FEEDFORWARD,
                nlayers=self.config.NUM_ENCODER_LAYERS,
                num_classes=self.config.NUM_CLASSES,
                cnn_out_channels=self.config.CNN_OUT_CHANNELS,
                dropout=self.config.DROPOUT
            ).to(self.device)
            
            model.load_state_dict(state_dict)
            model.eval()
            
            self.logger.info("成功加载模型")
            return model
            
        except Exception as e:
            log_and_raise(
                ModelError,
                f"加载模型失败: {str(e)}",
                "eval"
            )
    
    def _infer_model_features(self, state_dict: Dict[str, torch.Tensor], 
                             default_features: int) -> int:
        """从模型状态字典推断特征数量"""
        if 'feature_extractor.0.weight' in state_dict:
            feature_extractor_shape = state_dict['feature_extractor.0.weight'].shape
            model_features = feature_extractor_shape[1]
            
            if model_features != default_features:
                self.logger.warning(
                    f"模型特征数 ({model_features}) 与数据特征数 ({default_features}) 不匹配，"
                    f"使用模型特征数"
                )
            return model_features
        
        return default_features

    @handle_eval_errors 
    def run_evaluation(self, model: torch.nn.Module, test_loader: DataLoader) -> Tuple[List[int], List[int]]:
        """运行模型评估"""
        with ErrorContext("模型评估执行", "eval"):
            self.logger.info("开始模型评估...")
            
            all_labels, all_preds = [], []
            total_batches = len(test_loader)
            
            # 启用评估模式
            model.eval()
            
            with torch.no_grad():
                for batch_idx, (features, labels) in enumerate(test_loader):
                    try:
                        # 数据传输优化
                        non_blocking = self.device_type in ['cuda', 'xpu']
                        features = features.to(self.device, non_blocking=non_blocking)
                        labels = labels.to(self.device, non_blocking=non_blocking)
                        
                        # 前向传播
                        outputs = model(features)
                        _, predicted = torch.max(outputs.data, 1)
                        
                        # 收集预测结果
                        all_labels.extend(labels.cpu().numpy())
                        all_preds.extend(predicted.cpu().numpy())
                        
                        # 内存管理
                        del outputs, predicted
                        
                        # 定期清理缓存
                        if batch_idx % 50 == 0:
                            self._cleanup_cache()
                            progress = (batch_idx + 1) / total_batches * 100
                            self.logger.debug(f"评估进度: {progress:.1f}%")
                            
                    except Exception as e:
                        self.logger.error(f"评估批次 {batch_idx} 失败: {e}")
                        continue
            
            self.logger.info(f"评估完成，处理了 {len(all_labels)} 个样本")
            return all_labels, all_preds
    
    def _cleanup_cache(self):
        """清理设备缓存"""
        try:
            if self.device_type == 'cuda':
                torch.cuda.empty_cache()
            elif self.device_type == 'xpu':
                torch.xpu.empty_cache()
            gc.collect()
        except Exception as e:
            self.logger.debug(f"缓存清理失败: {e}")

    @handle_eval_errors
    def generate_evaluation_report(self, all_labels: List[int], all_preds: List[int]) -> Dict[str, Any]:
        """生成详细的评估报告"""
        with ErrorContext("生成评估报告", "eval"):
            # 基本指标计算
            accuracy = accuracy_score(all_labels, all_preds)
            
            # 分类报告
            target_names = ['下跌 (0)', '持有 (1)', '上涨 (2)']
            report = classification_report(
                all_labels, all_preds, 
                target_names=target_names, 
                zero_division=0,
                output_dict=True
            )
            
            # 信号胜率分析
            signal_analysis = self._analyze_signal_performance(all_labels, all_preds)
            
            # 混淆矩阵
            cm = confusion_matrix(all_labels, all_preds, labels=[0, 1, 2])
            
            evaluation_report = {
                "accuracy": accuracy,
                "classification_report": report,
                "signal_analysis": signal_analysis,
                "confusion_matrix": cm.tolist(),
                "sample_count": len(all_labels)
            }
            
            # 输出报告
            self._print_evaluation_report(evaluation_report)
            
            # 生成可视化
            self._plot_confusion_matrix(cm, target_names)
            
            return evaluation_report
    
    def _analyze_signal_performance(self, labels: List[int], preds: List[int]) -> Dict[str, Any]:
        """分析交易信号表现"""
        labels_array = np.array(labels)
        preds_array = np.array(preds)
        
        # 预测信号统计
        predicted_up_indices = np.where(preds_array == 2)[0]
        predicted_down_indices = np.where(preds_array == 0)[0]
        
        # 成功信号统计
        true_pos_up = np.sum(labels_array[predicted_up_indices] == 2)
        true_pos_down = np.sum(labels_array[predicted_down_indices] == 0)
        
        total_up_signals = len(predicted_up_indices)
        total_down_signals = len(predicted_down_indices)
        total_signals = total_up_signals + total_down_signals
        
        if total_signals > 0:
            win_rate = (true_pos_up + true_pos_down) / total_signals
        else:
            win_rate = 0.0
        
        return {
            "total_up_signals": int(total_up_signals),
            "successful_up_signals": int(true_pos_up),
            "total_down_signals": int(total_down_signals),
            "successful_down_signals": int(true_pos_down),
            "total_signals": int(total_signals),
            "overall_win_rate": float(win_rate)
        }
    
    def _print_evaluation_report(self, report: Dict[str, Any]):
        """打印评估报告"""
        self.logger.info("\n" + "="*50)
        self.logger.info("模型评估报告 (独立测试集)")
        self.logger.info("="*50)
        
        self.logger.info(f"整体准确率: {report['accuracy']:.4f}")
        
        # 分类报告
        class_report = report['classification_report']
        self.logger.info("分类报告:")
        for class_name, metrics in class_report.items():
            if isinstance(metrics, dict) and 'precision' in metrics:
                self.logger.info(
                    f"{class_name}: 精确率={metrics['precision']:.3f}, "
                    f"召回率={metrics['recall']:.3f}, F1={metrics['f1-score']:.3f}"
                )
        
        # 信号分析
        signal = report['signal_analysis']
        self.logger.info("--- 交易信号分析 ---")
        self.logger.info(
            f"上涨信号: {signal['total_up_signals']} 次, "
            f"成功: {signal['successful_up_signals']} 次"
        )
        self.logger.info(
            f"下跌信号: {signal['total_down_signals']} 次, "
            f"成功: {signal['successful_down_signals']} 次"
        )
        self.logger.info(f"综合信号胜率: {signal['overall_win_rate']:.4f}")
        
        self.logger.info("\n" + "="*50)
    
    def _plot_confusion_matrix(self, cm: np.ndarray, target_names: List[str]):
        """绘制混淆矩阵"""
        try:
            plt.figure(figsize=(8, 6))
            sns.heatmap(
                cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names
            )
            plt.xlabel('预测标签')
            plt.ylabel('真实标签')
            plt.title('混淆矩阵')
            plt.tight_layout()
            plt.show()
        except Exception as e:
            self.logger.warning(f"绘制混淆矩阵失败: {e}")

    def evaluate(self) -> Optional[Dict[str, Any]]:
        """执行完整的模型评估流程"""
        try:
            # 设置设备
            device_name = self.setup_device()
            
            # 加载和准备数据
            features_flat, labels, seq_len, num_features = self.load_and_prepare_data()
            
            # 加载模型和标准化器
            scaler, model, test_loader = self.load_scaler_and_model(
                features_flat, seq_len, num_features
            )
            
            # 运行评估
            all_labels, all_preds = self.run_evaluation(model, test_loader)
            
            # 生成报告
            evaluation_report = self.generate_evaluation_report(all_labels, all_preds)
            
            self.logger.info("模型评估完成")
            return evaluation_report
            
        except Exception as e:
            self.logger.error(f"模型评估失败: {str(e)}")
            raise
        finally:
            # 最终清理
            self._cleanup_cache()


@handle_eval_errors
def evaluate_model() -> Optional[Dict[str, Any]]:
    """模型评估主函数"""
    # 获取配置
    config, config_type = _get_config()
    
    # 创建评估器并运行评估
    evaluator = ModelEvaluator(config, config_type)
    return evaluator.evaluate()
    


    

if __name__ == "__main__":
    evaluate_model()