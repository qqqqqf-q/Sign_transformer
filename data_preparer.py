# sign_transformer/data_preparer.py (V8.0 - 深度重构版)

# 环境设置
from env_setup import setup_environment
setup_environment()

from typing import Dict, List, Optional, Tuple, Union, Any
import pandas as pd
import pandas_ta as ta
import numpy as np
import logging
from tqdm import tqdm
import requests
import zipfile
import io
from datetime import datetime
from dateutil.relativedelta import relativedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import cpu_count
import threading
import os
from abc import ABC, abstractmethod

# 导入配置模块
try:
    from config.global_config import get_global_config
    config, config_type = get_global_config('auto')
except ImportError:
    import importlib.util
    config_path = os.path.join(os.path.dirname(__file__), 'config.py')
    spec = importlib.util.spec_from_file_location("config", config_path)
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)
    if not hasattr(config, '_config_initialized'):
        print("配置模块已初始化")
        config._config_initialized = True

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


class Constants:
    """技术指标和数据处理常量"""
    
    # 数据验证参数
    MIN_DATA_LENGTH = 100
    ZERO_THRESHOLD = 1e-8
    EXTREME_VALUE_CLIP = (-10, 10)
    SLOPE_CLIP = (-100, 100)
    RISK_REWARD_CLIP = (-10, 10)
    
    # 技术指标参数
    DEFAULT_ATR_LENGTH = 14
    DEFAULT_RSI_LENGTH = 14
    DEFAULT_MACD_FAST = 12
    DEFAULT_MACD_SLOW = 26
    DEFAULT_MACD_SIGNAL = 9
    DEFAULT_BB_LENGTH = 20
    DEFAULT_BB_STD = 2
    DEFAULT_STOCH_K = 14
    DEFAULT_STOCH_D = 3
    DEFAULT_STOCH_SMOOTH = 3
    DEFAULT_CCI_LENGTH = 20
    DEFAULT_ADX_LENGTH = 14
    DEFAULT_AROON_LENGTH = 14
    
    # RSI超买超卖阈值
    RSI_OVERBOUGHT = 70
    RSI_OVERSOLD = 30
    
    # CCI超买超卖阈值
    CCI_OVERBOUGHT = 100
    CCI_OVERSOLD = -100
    
    # ADX趋势强度阈值
    ADX_TREND_THRESHOLD = 25
    
    # Aroon阈值
    AROON_HIGH_THRESHOLD = 70
    AROON_LOW_THRESHOLD = 30
    
    # 常用窗口大小
    WINDOW_SIZES = {
        'short': [3, 5, 6],
        'medium': [10, 12, 14, 20],
        'long': [26, 50, 52]
    }
    
    # 移动平均线周期
    MA_PERIODS = [5, 10, 20, 50]
    
    # Ichimoku参数
    ICHIMOKU_TENKAN = 9
    ICHIMOKU_KIJUN = 26
    ICHIMOKU_SENKOU = 52
    
    # Parabolic SAR参数
    PSAR_AF_START = 0.02
    PSAR_AF_INCREMENT = 0.02
    PSAR_AF_MAX = 0.2


class DataValidator:
    """数据验证工具类"""
    
    @staticmethod
    def validate_dataframe(df: pd.DataFrame, min_length: int = Constants.MIN_DATA_LENGTH) -> bool:
        """验证数据框的有效性"""
        if df is None or df.empty:
            logging.error("输入数据为空")
            return False
        
        if len(df) < min_length:
            logging.error(f"数据长度不足：当前{len(df)}行，至少需要{min_length}行")
            return False
            
        required_columns = ['open', 'high', 'low', 'close', 'volume']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            logging.error(f"缺少必要的列: {missing_columns}")
            return False
            
        return True
    
    @staticmethod
    def handle_infinite_values(df: pd.DataFrame) -> pd.DataFrame:
        """处理无穷大值"""
        numeric_df = df.select_dtypes(include=[np.number])
        inf_counts = np.isinf(numeric_df.values).sum()
        
        if inf_counts > 0:
            logging.warning(f"检测到{inf_counts}个无穷大值，将替换为NaN")
            df = df.replace([np.inf, -np.inf], np.nan)
        
        return df
    
    @staticmethod
    def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
        """填充缺失值"""
        # 前向填充
        df = df.fillna(method="ffill")
        logging.info("已执行前向填充")
        
        # 剩余NaN用均值填充
        if df.isnull().sum().sum() > 0:
            logging.info("前向填充后仍有NaN值，使用列均值填充")
            for col in df.columns:
                if df[col].isnull().any():
                    mean_val = df[col].mean()
                    if pd.isna(mean_val):
                        mean_val = 0
                    df[col] = df[col].fillna(mean_val)
        
        return df


class ConfigValidator:
    """配置验证器"""
    
    @staticmethod
    def validate_sliding_window_config() -> bool:
        """验证滑窗配置的合理性"""
        if not hasattr(config, 'SEQUENCE_STRIDE'):
            logging.error("配置中缺少 SEQUENCE_STRIDE 参数")
            return False
        
        if config.SEQUENCE_STRIDE <= 0:
            logging.error("SEQUENCE_STRIDE 必须大于 0")
            return False
        
        if config.SEQUENCE_STRIDE > config.SEQUENCE_LENGTH:
            logging.warning(f"SEQUENCE_STRIDE ({config.SEQUENCE_STRIDE}) 大于 SEQUENCE_LENGTH ({config.SEQUENCE_LENGTH})")
            logging.warning("这将导致序列间无重叠，可能浪费数据")
        
        overlap_rate = (config.SEQUENCE_LENGTH - config.SEQUENCE_STRIDE) / config.SEQUENCE_LENGTH * 100
        
        if overlap_rate > 95:
            logging.warning(f"序列重叠率过高 ({overlap_rate:.1f}%)，可能导致过拟合")
        elif overlap_rate < 0:
            logging.warning(f"序列间有间隔 ({-overlap_rate:.1f}%)，可能浪费数据")
        else:
            logging.info(f"滑窗配置合理，重叠率: {overlap_rate:.1f}%")
        
        return True
    
    @staticmethod
    def analyze_data_independence(total_data_length: int, sequence_length: int, stride: int) -> Dict[str, Union[int, float]]:
        """分析数据独立性和重叠情况"""
        max_sequences = (total_data_length - sequence_length) // stride + 1
        overlap_rate = (sequence_length - stride) / sequence_length * 100
        
        # 计算有效独立样本数
        if stride >= sequence_length:
            effective_samples = max_sequences  # 无重叠
        else:
            effective_samples = max_sequences * (stride / sequence_length)
        
        analysis = {
            'total_data_length': total_data_length,
            'sequence_length': sequence_length,
            'stride': stride,
            'max_sequences': max_sequences,
            'overlap_rate': overlap_rate,
            'effective_samples': int(effective_samples),
            'data_utilization': (max_sequences * sequence_length) / total_data_length * 100
        }
        
        logging.info("数据独立性分析:")
        logging.info(f"   - 原始数据长度: {analysis['total_data_length']}")
        logging.info(f"   - 最大序列数: {analysis['max_sequences']}")
        logging.info(f"   - 序列重叠率: {analysis['overlap_rate']:.1f}%")
        logging.info(f"   - 有效独立样本数: {analysis['effective_samples']}")
        logging.info(f"   - 数据利用率: {analysis['data_utilization']:.1f}%")
        
        return analysis


class TechnicalIndicatorCalculator(ABC):
    """技术指标计算器抽象基类"""
    
    @abstractmethod
    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算指标"""
        pass


class BasicIndicatorCalculator(TechnicalIndicatorCalculator):
    """基础指标计算器"""
    
    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算基础价格指标"""
        try:
            # 计算中间价和平均价
            df['hl2'] = (df['high'] + df['low']) / 2
            df['ohlc4'] = (df['open'] + df['high'] + df['low'] + df['close']) / 4
            
            logging.info("基础指标计算完成")
        except Exception as e:
            logging.error(f"计算基础指标时出错: {e}")
        
        return df


class MomentumIndicatorCalculator(TechnicalIndicatorCalculator):
    """动量指标计算器"""
    
    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算动量相关指标"""
        try:
            # 对数收益率
            df['log_return_1h'] = np.log(df['close'] / df['close'].shift(1).replace(0, np.nan))
            df['log_return_3h'] = np.log(df['close'] / df['close'].shift(3).replace(0, np.nan))
            df['log_return_6h'] = np.log(df['close'] / df['close'].shift(6).replace(0, np.nan))
            
            # 动量指标
            df['momentum_3h'] = df['close'] - df['close'].shift(3)
            df['momentum_24h'] = df['close'] - df['close'].shift(24)
            
            # 跨尺度动量
            df['cross_scale_momentum'] = df['momentum_24h'] - df['momentum_3h']
            
            logging.info("动量指标计算完成")
        except Exception as e:
            logging.error(f"计算动量指标时出错: {e}")
        
        return df


class VolatilityIndicatorCalculator(TechnicalIndicatorCalculator):
    """波动率指标计算器"""
    
    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算波动率相关指标"""
        try:
            # 滚动标准差
            df['rolling_std_6h'] = df['close'].rolling(window=6).std()
            df['rolling_std_12h'] = df['close'].rolling(window=12).std()
            
            # ATR指标
            self._calculate_atr(df)
            
            # EWM指标
            df['ewm_mean_6h'] = df['close'].ewm(span=6).mean()
            df['ewm_std_6h'] = df['close'].ewm(span=6).std()
            
            logging.info("波动率指标计算完成")
        except Exception as e:
            logging.error(f"计算波动率指标时出错: {e}")
        
        return df
    
    def _calculate_atr(self, df: pd.DataFrame) -> None:
        """计算ATR指标"""
        try:
            df.ta.atr(length=Constants.DEFAULT_ATR_LENGTH, append=True)
            if 'ATR_14' not in df.columns:
                # 手动计算ATR
                high_low = df['high'] - df['low']
                high_close_prev = abs(df['high'] - df['close'].shift(1))
                low_close_prev = abs(df['low'] - df['close'].shift(1))
                true_range = np.maximum(high_low, np.maximum(high_close_prev, low_close_prev))
                df['ATR_14'] = true_range.rolling(window=Constants.DEFAULT_ATR_LENGTH).mean()
        except Exception as e:
            logging.warning(f"计算ATR时出错: {e}")
            # 简化版ATR
            df['ATR_14'] = (df['high'] - df['low']).rolling(window=Constants.DEFAULT_ATR_LENGTH).mean()


class PatternIndicatorCalculator(TechnicalIndicatorCalculator):
    """形态指标计算器"""
    
    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算形态相关指标"""
        try:
            # 价格比率
            df['open_close_ratio'] = df['close'] / df['open'].replace(0, np.nan)
            df['high_low_ratio'] = df['high'] / df['low'].replace(0, np.nan)
            
            # K线形态
            df['candle_body'] = abs(df['close'] - df['open'])
            df['upper_shadow'] = df['high'] - df[['open', 'close']].max(axis=1)
            df['lower_shadow'] = df[['open', 'close']].min(axis=1) - df['low']
            
            # 局部极值
            self._calculate_local_extremes(df)
            
            logging.info("形态指标计算完成")
        except Exception as e:
            logging.error(f"计算形态指标时出错: {e}")
        
        return df
    
    def _calculate_local_extremes(self, df: pd.DataFrame, window: int = 3) -> None:
        """计算局部极值"""
        df['is_local_max'] = 0
        df['is_local_min'] = 0
        
        for i in range(window, len(df) - window):
            if df['high'].iloc[i] == df['high'].iloc[i-window:i+window+1].max():
                df.loc[df.index[i], 'is_local_max'] = 1
            if df['low'].iloc[i] == df['low'].iloc[i-window:i+window+1].min():
                df.loc[df.index[i], 'is_local_min'] = 1


class VolumeIndicatorCalculator(TechnicalIndicatorCalculator):
    """成交量指标计算器"""
    
    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算成交量相关指标"""
        try:
            # 成交量Z分数
            vol_std = df['volume'].rolling(window=6).std()
            vol_mean = df['volume'].rolling(window=6).mean()
            df['volume_zscore_6h'] = np.where(
                vol_std > Constants.ZERO_THRESHOLD,
                (df['volume'] - vol_mean) / vol_std,
                0
            )
            
            # 波动/成交量比
            df['volatility_volume_ratio'] = df['rolling_std_6h'] / df['volume'].replace(0, np.nan)
            
            # OBV指标
            self._calculate_obv(df)
            
            logging.info("成交量指标计算完成")
        except Exception as e:
            logging.error(f"计算成交量指标时出错: {e}")
        
        return df
    
    def _calculate_obv(self, df: pd.DataFrame) -> None:
        """计算OBV指标"""
        try:
            df.ta.obv(append=True)
            if 'OBV' in df.columns:
                df['obv_sma'] = df['OBV'].rolling(window=10).mean()
                df['obv_position'] = np.where(
                    df['OBV'] > df['obv_sma'], 1,
                    np.where(df['OBV'] < df['obv_sma'], -1, 0)
                )
        except Exception as e:
            logging.warning(f"计算OBV时出错: {e}")


class TimeBasedIndicatorCalculator(TechnicalIndicatorCalculator):
    """时间相关指标计算器"""
    
    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算时间相关指标"""
        try:
            if isinstance(df.index, pd.DatetimeIndex):
                hours = df.index.hour
                weekdays = df.index.weekday
                
                # 周期性特征
                df['day_sin'] = np.sin(2 * np.pi * hours / 24)
                df['day_cos'] = np.cos(2 * np.pi * hours / 24)
                df['weekday_sin'] = np.sin(2 * np.pi * weekdays / 7)
                df['weekday_cos'] = np.cos(2 * np.pi * weekdays / 7)
                
                # 时间上下文
                df['hour'] = hours
                df['weekday'] = weekdays
            else:
                logging.warning("索引不是DatetimeIndex类型，无法计算时间周期特征")
                for col in ['day_sin', 'day_cos', 'weekday_sin', 'weekday_cos', 'hour', 'weekday']:
                    df[col] = 0
            
            logging.info("时间指标计算完成")
        except Exception as e:
            logging.error(f"计算时间指标时出错: {e}")
        
        return df


class AdvancedIndicatorCalculator(TechnicalIndicatorCalculator):
    """高级指标计算器"""
    
    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算高级技术指标"""
        try:
            # 移动平均线
            self._calculate_moving_averages(df)
            
            # MACD
            self._calculate_macd(df)
            
            # RSI
            self._calculate_rsi(df)
            
            # 布林带
            self._calculate_bollinger_bands(df)
            
            # KDJ
            self._calculate_kdj(df)
            
            logging.info("高级指标计算完成")
        except Exception as e:
            logging.error(f"计算高级指标时出错: {e}")
        
        return df
    
    def _calculate_moving_averages(self, df: pd.DataFrame) -> None:
        """计算移动平均线"""
        for period in Constants.MA_PERIODS:
            df[f'sma_{period}'] = df['close'].rolling(window=period).mean()
            df[f'ema_{period}'] = df['close'].ewm(span=period, adjust=False).mean()
        
        # 移动平均线交叉
        df['sma_5_10_cross'] = np.where(
            (df['sma_5'].shift(1) < df['sma_10'].shift(1)) & (df['sma_5'] > df['sma_10']), 1,
            np.where((df['sma_5'].shift(1) > df['sma_10'].shift(1)) & (df['sma_5'] < df['sma_10']), -1, 0)
        )
    
    def _calculate_macd(self, df: pd.DataFrame) -> None:
        """计算MACD指标"""
        try:
            macd = df.ta.macd(fast=Constants.DEFAULT_MACD_FAST, slow=Constants.DEFAULT_MACD_SLOW, signal=Constants.DEFAULT_MACD_SIGNAL)
            if macd is not None and not macd.empty:
                if len(macd.columns) >= 2:
                    macd.columns = ['macd_line', 'macd_histogram', 'macd_signal'] if len(macd.columns) == 3 else ['macd_line', 'macd_signal']
                    df = pd.concat([df, macd], axis=1)
                    
                    # MACD交叉信号
                    df['macd_cross'] = np.where(
                        (df['macd_line'].shift(1) < df['macd_signal'].shift(1)) & (df['macd_line'] > df['macd_signal']), 1,
                        np.where((df['macd_line'].shift(1) > df['macd_signal'].shift(1)) & (df['macd_line'] < df['macd_signal']), -1, 0)
                    )
        except Exception as e:
            logging.warning(f"计算MACD时出错: {e}")
    
    def _calculate_rsi(self, df: pd.DataFrame) -> None:
        """计算RSI指标"""
        try:
            df.ta.rsi(length=Constants.DEFAULT_RSI_LENGTH, append=True)
            if 'RSI_14' in df.columns:
                df['rsi_signal'] = np.where(
                    df['RSI_14'] > Constants.RSI_OVERBOUGHT, -1,
                    np.where(df['RSI_14'] < Constants.RSI_OVERSOLD, 1, 0)
                )
        except Exception as e:
            logging.warning(f"计算RSI时出错: {e}")
    
    def _calculate_bollinger_bands(self, df: pd.DataFrame) -> None:
        """计算布林带指标"""
        try:
            bollinger = df.ta.bbands(length=Constants.DEFAULT_BB_LENGTH, std=Constants.DEFAULT_BB_STD)
            if bollinger is not None and not bollinger.empty:
                if len(bollinger.columns) >= 3:
                    bollinger.columns = ['bb_lower', 'bb_middle', 'bb_upper'] + list(bollinger.columns[3:])
                    df = pd.concat([df, bollinger], axis=1)
                    
                    # 布林带位置和突破信号
                    df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
                    df['bb_breakout'] = np.where(
                        df['close'] > df['bb_upper'], 1,
                        np.where(df['close'] < df['bb_lower'], -1, 0)
                    )
        except Exception as e:
            logging.warning(f"计算布林带时出错: {e}")
    
    def _calculate_kdj(self, df: pd.DataFrame) -> None:
        """计算KDJ指标"""
        try:
            stoch = df.ta.stoch(k=Constants.DEFAULT_STOCH_K, d=Constants.DEFAULT_STOCH_D, smooth_k=Constants.DEFAULT_STOCH_SMOOTH)
            if stoch is not None and not stoch.empty:
                if len(stoch.columns) >= 2:
                    stoch.columns = ['stoch_k', 'stoch_d'] + list(stoch.columns[2:])
                    df = pd.concat([df, stoch], axis=1)
                    
                    # J值计算
                    df['stoch_j'] = 3 * df['stoch_k'] - 2 * df['stoch_d']
                    
                    # KDJ交叉信号
                    df['kdj_cross'] = np.where(
                        (df['stoch_k'].shift(1) < df['stoch_d'].shift(1)) & (df['stoch_k'] > df['stoch_d']), 1,
                        np.where((df['stoch_k'].shift(1) > df['stoch_d'].shift(1)) & (df['stoch_k'] < df['stoch_d']), -1, 0)
                    )
        except Exception as e:
            logging.warning(f"计算KDJ时出错: {e}")


class StatisticalIndicatorCalculator(TechnicalIndicatorCalculator):
    """统计指标计算器"""
    
    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算统计相关指标"""
        try:
            # 偏度和峰度
            self._calculate_skewness_kurtosis(df)
            
            # 趋势斜率
            self._calculate_trend_slope(df)
            
            # 价格排名
            self._calculate_price_rank(df)
            
            # 风险收益比
            self._calculate_risk_reward_ratio(df)
            
            # 连续行为统计
            self._calculate_consecutive_patterns(df)
            
            logging.info("统计指标计算完成")
        except Exception as e:
            logging.error(f"计算统计指标时出错: {e}")
        
        return df
    
    def _calculate_skewness_kurtosis(self, df: pd.DataFrame) -> None:
        """计算偏度和峰度"""
        try:
            df['rolling_skew_6h'] = df['log_return_1h'].rolling(window=6, min_periods=4).skew()
            df['rolling_skew_6h'] = df['rolling_skew_6h'].clip(*Constants.EXTREME_VALUE_CLIP)
            
            df['rolling_kurt_6h'] = df['log_return_1h'].rolling(window=6, min_periods=4).kurt()
            df['rolling_kurt_6h'] = df['rolling_kurt_6h'].clip(*Constants.EXTREME_VALUE_CLIP)
        except Exception as e:
            logging.warning(f"计算偏度峰度时出错: {e}")
            df['rolling_skew_6h'] = 0
            df['rolling_kurt_6h'] = 0
    
    def _calculate_trend_slope(self, df: pd.DataFrame, window: int = 6) -> None:
        """计算趋势斜率"""
        def polyfit_slope(series):
            try:
                if len(series) < window or series.isna().any():
                    return np.nan
                x = np.arange(len(series))
                slope, _ = np.polyfit(x, series, 1)
                return np.clip(slope, *Constants.SLOPE_CLIP)
            except:
                return np.nan
        
        df['polyfit_slope_6h'] = df['close'].rolling(window=window).apply(polyfit_slope, raw=False)
    
    def _calculate_price_rank(self, df: pd.DataFrame, window: int = 12) -> None:
        """计算价格排名"""
        def percentile_rank(series):
            if len(series) < window:
                return np.nan
            current_value = series.iloc[-1]
            rank = sum(series <= current_value) / len(series)
            return rank
        
        df['price_rank_12h'] = df['close'].rolling(window=window).apply(percentile_rank, raw=False)
    
    def _calculate_risk_reward_ratio(self, df: pd.DataFrame) -> None:
        """计算风险收益比"""
        std_nonzero = df['rolling_std_6h'].replace(0, np.nan)
        df['risk_reward_ratio'] = (df['log_return_1h'] / std_nonzero).clip(*Constants.RISK_REWARD_CLIP)
    
    def _calculate_consecutive_patterns(self, df: pd.DataFrame) -> None:
        """计算连续形态统计"""
        df['bull_count_5h'] = 0
        df['bear_count_5h'] = 0
        
        for i in range(5, len(df)):
            bull_count = sum(1 for j in range(1, 6) if df['close'].iloc[i-j] > df['open'].iloc[i-j])
            bear_count = sum(1 for j in range(1, 6) if df['close'].iloc[i-j] < df['open'].iloc[i-j])
            df.loc[df.index[i], 'bull_count_5h'] = bull_count
            df.loc[df.index[i], 'bear_count_5h'] = bear_count


class TechnicalIndicatorOrchestrator:
    """技术指标计算协调器"""
    
    def __init__(self):
        self.calculators = [
            BasicIndicatorCalculator(),
            MomentumIndicatorCalculator(),
            VolatilityIndicatorCalculator(),
            PatternIndicatorCalculator(),
            VolumeIndicatorCalculator(),
            TimeBasedIndicatorCalculator(),
            AdvancedIndicatorCalculator(),
            StatisticalIndicatorCalculator()
        ]
    
    def calculate_all_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算所有技术指标"""
        if not DataValidator.validate_dataframe(df):
            return pd.DataFrame()
        
        logging.info("开始计算技术指标...")
        logging.info(f"原始数据形状: {df.shape}")
        
        # 逐个计算指标
        for calculator in self.calculators:
            try:
                df = calculator.calculate(df)
            except Exception as e:
                logging.error(f"计算器 {calculator.__class__.__name__} 失败: {e}")
                continue
        
        # 数据清理和验证
        df = DataValidator.handle_infinite_values(df)
        df = DataValidator.fill_missing_values(df)
        
        # 删除初始的NaN行
        original_length = len(df)
        df = df.dropna()
        final_length = len(df)
        
        logging.info(f"数据清理完成: {final_length} 行 (移除了 {original_length - final_length} 行)")
        
        if final_length == 0:
            logging.error("处理后数据为空！请检查指标计算和数据源")
            return pd.DataFrame()
        
        logging.info("技术指标计算和数据处理完成")
        return df


class DataDownloader:
    """数据下载器"""
    
    @staticmethod
    def get_download_urls(symbol: str, interval: str, start_date_str: str, end_date_str: str) -> List[str]:
        """生成下载URL列表"""
        start_date = datetime.strptime(start_date_str, "%Y-%m-%d")
        end_date = datetime.strptime(end_date_str, "%Y-%m-%d")
        urls = []
        current_date = start_date
        
        while current_date <= end_date:
            year_month = current_date.strftime("%Y-%m")
            url = f"https://data.binance.vision/data/spot/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{year_month}.zip"
            urls.append(url)
            current_date += relativedelta(months=1)
        
        return urls
    
    @staticmethod
    def download_and_process_data(symbol: str, interval: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """下载并处理数据"""
        urls = DataDownloader.get_download_urls(symbol, interval, start_date, end_date)
        all_df = []
        download_dir = config.DATA_DOWNLOAD_DIR
        os.makedirs(download_dir, exist_ok=True)
        
        for url in tqdm(urls, desc=f"下载并处理 {symbol} 数据"):
            try:
                r = requests.get(url, stream=True, timeout=30)
                r.raise_for_status()
                
                with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                    csv_filename = z.namelist()[0]
                    with z.open(csv_filename) as f:
                        df = pd.read_csv(f, header=None)
                        df.columns = [
                            "kline_open_time", "open", "high", "low", "close", "volume",
                            "kline_close_time", "quote_asset_volume", "number_of_trades",
                            "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume", "ignore"
                        ]
                        all_df.append(df)
            except requests.exceptions.HTTPError as e:
                if e.response.status_code == 404:
                    logging.warning(f"URL未找到，跳过: {url}")
                else:
                    logging.error(f"下载失败: {url}, 错误: {e}")
            except Exception as e:
                logging.error(f"处理文件失败: {url}, 错误: {e}")
        
        if not all_df:
            return None
        
        final_df = pd.concat(all_df, ignore_index=True)
        final_df["kline_open_time"] = pd.to_datetime(final_df["kline_open_time"], unit="us")
        final_df = final_df.sort_values(by="kline_open_time").reset_index(drop=True)
        final_df.set_index("kline_open_time", inplace=True)
        final_df.index.name = "datetime"
        
        final_df = final_df[["open", "high", "low", "close", "volume"]].astype(float)
        return final_df


class LabelGenerator:
    """标签生成器"""
    
    @staticmethod
    def create_labels(df: pd.DataFrame) -> pd.DataFrame:
        """创建交易标签"""
        if df is None or df.empty:
            return df
        
        logging.info("正在创建标签...")
        profit_target = config.PROFIT_THRESHOLD
        loss_target = config.LOSS_THRESHOLD
        horizon = config.PREDICTION_HORIZON
        
        df["label"] = 1  # 默认标签：持有
        df["label"] = df["label"].astype(int)
        
        for i in tqdm(range(len(df) - horizon), desc="生成标签", leave=False):
            current_price = df["close"].iloc[i]
            future_window = df.iloc[i + 1: i + 1 + horizon]
            
            take_profit_price = current_price * (1 + profit_target)
            stop_loss_price = current_price * (1 - loss_target)
            
            hit_tp = (future_window["high"] >= take_profit_price).any()
            hit_sl = (future_window["low"] <= stop_loss_price).any()
            
            if hit_tp and hit_sl:
                # 比较哪个先触及
                time_to_tp = future_window.index[future_window["high"] >= take_profit_price].min()
                time_to_sl = future_window.index[future_window["low"] <= stop_loss_price].min()
                df.iat[i, df.columns.get_loc("label")] = 2 if time_to_tp < time_to_sl else 0
            elif hit_tp:
                df.iat[i, df.columns.get_loc("label")] = 2  # 买入信号
            elif hit_sl:
                df.iat[i, df.columns.get_loc("label")] = 0  # 卖出信号
        
        # 删除最后N行
        df = df.iloc[:-horizon]
        df["label"] = df["label"].astype(int)
        
        # 标签统计
        unique_labels = df["label"].unique()
        logging.info(f"标签创建完成。唯一标签值: {sorted(unique_labels)}")
        
        try:
            label_distribution = df['label'].value_counts(normalize=True).sort_index()
            logging.info(f"标签分布:\n{label_distribution}")
        except Exception as e:
            logging.warning(f"计算标签分布时出错: {e}")
        
        return df


class SequenceGenerator:
    """序列生成器"""
    
    @staticmethod
    def create_sequence_batch(df_values: np.ndarray, feature_cols_indices: List[int], 
                            label_col_index: int, start_idx: int, end_idx: int,
                            sequence_length: int, stride: int) -> Tuple[List[np.ndarray], List[int]]:
        """创建序列批次"""
        batch_features = []
        batch_labels = []
        
        try:
            for i in range(start_idx, end_idx, stride):
                if i + sequence_length <= len(df_values):
                    feature_sequence = df_values[i: i + sequence_length, feature_cols_indices]
                    label = df_values[i + sequence_length - 1, label_col_index]
                    
                    # 确保标签是整数
                    if isinstance(label, (float, np.floating)):
                        label = int(label)
                    elif not isinstance(label, (int, np.integer)):
                        label = int(float(label))
                    
                    batch_features.append(feature_sequence)
                    batch_labels.append(label)
                else:
                    break
        except Exception as e:
            logging.error(f"批次处理错误 ({start_idx}-{end_idx}): {e}")
            return [], []
        
        logging.debug(f"批次 ({start_idx}-{end_idx}) 创建了 {len(batch_features)} 个序列")
        return batch_features, batch_labels


class FeatureSelector:
    """特征选择器"""
    
    @staticmethod
    def get_feature_columns() -> List[str]:
        """获取所有特征列名"""
        # 基础K线数据
        base_features = ["open", "low", "volume", "hl2", "ohlc4"]
        
        # 动量类指标
        momentum_features = [
            "log_return_1h", "log_return_3h", "log_return_6h", 
            "momentum_3h", "momentum_24h", "cross_scale_momentum"
        ]
        
        # 波动率类指标
        volatility_features = [
            "rolling_std_6h", "rolling_std_12h", "ATR_14",
            "ewm_mean_6h", "ewm_std_6h"
        ]
        
        # 形态类指标
        pattern_features = [
            "open_close_ratio", "high_low_ratio", "candle_body",
            "upper_shadow", "lower_shadow", "is_local_max", "is_local_min"
        ]
        
        # 成交量类指标
        volume_features = [
            "volume_zscore_6h", "volatility_volume_ratio",
            "OBV", "obv_sma", "obv_position"
        ]
        
        # 时间类指标
        time_features = [
            "day_sin", "day_cos", "weekday_sin", "weekday_cos", "hour", "weekday"
        ]
        
        # 统计类指标
        statistical_features = [
            "rolling_skew_6h", "rolling_kurt_6h", "polyfit_slope_6h",
            "price_rank_12h", "risk_reward_ratio", "bull_count_5h", "bear_count_5h"
        ]
        
        # 移动平均线
        ma_features = [
            "sma_5", "sma_10", "sma_20", "sma_50",
            "ema_5", "ema_10", "ema_20", "ema_50", "sma_5_10_cross"
        ]
        
        # 高级技术指标
        advanced_features = [
            "macd_line", "macd_histogram", "macd_signal", "macd_cross",
            "RSI_14", "rsi_signal",
            "bb_lower", "bb_middle", "bb_upper", "bb_position", "bb_breakout",
            "stoch_k", "stoch_d", "stoch_j", "kdj_cross"
        ]
        
        # 组合所有特征
        all_features = (base_features + momentum_features + volatility_features + 
                       pattern_features + volume_features + time_features + 
                       statistical_features + ma_features + advanced_features)
        
        return all_features


class DataPreparerOrchestrator:
    """数据准备协调器"""
    
    def __init__(self):
        self.indicator_orchestrator = TechnicalIndicatorOrchestrator()
        self.data_downloader = DataDownloader()
        self.label_generator = LabelGenerator()
        self.sequence_generator = SequenceGenerator()
        self.feature_selector = FeatureSelector()
    
    def prepare_and_save_csv(self, df: pd.DataFrame) -> None:
        """准备并保存CSV数据"""
        if df is None or df.empty or len(df) <= config.SEQUENCE_LENGTH:
            logging.error("数据不足，无法创建训练CSV文件")
            return
        
        logging.info("正在准备序列数据并保存为CSV...")
        
        # 获取特征列
        feature_cols = self.feature_selector.get_feature_columns()
        available_cols = df.columns.tolist()
        feature_cols = [col for col in feature_cols if col in available_cols]
        
        missing_cols = [col for col in self.feature_selector.get_feature_columns() if col not in available_cols]
        if missing_cols:
            logging.warning(f"缺少以下特征列: {missing_cols}")
        
        logging.info(f"最终使用的特征列数量: {len(feature_cols)}")
        
        # 序列生成参数
        max_start_idx = len(df) - config.SEQUENCE_LENGTH
        if max_start_idx <= 0:
            logging.error("数据长度不足以创建序列")
            return
        
        total_sequences = (max_start_idx // config.SEQUENCE_STRIDE) + 1
        ConfigValidator.analyze_data_independence(len(df), config.SEQUENCE_LENGTH, config.SEQUENCE_STRIDE)
        
        # 准备数据
        feature_cols_indices = [df.columns.get_loc(col) for col in feature_cols]
        label_col_index = df.columns.get_loc("label")
        df_values = df.to_numpy()
        
        # 多线程配置
        num_threads = min(
            config.SEQUENCE_CREATION_THREADS,
            max(1, total_sequences // config.MIN_BATCH_SIZE)
        )
        sequences_per_thread = max(config.MIN_BATCH_SIZE, total_sequences // num_threads)
        
        # 创建批次范围
        batch_ranges = []
        for thread_idx in range(num_threads):
            start_seq = thread_idx * sequences_per_thread
            end_seq = min((thread_idx + 1) * sequences_per_thread, total_sequences)
            
            if start_seq < total_sequences:
                start_data_idx = start_seq * config.SEQUENCE_STRIDE
                end_data_idx = min(end_seq * config.SEQUENCE_STRIDE, max_start_idx + 1)
                batch_ranges.append((start_data_idx, end_data_idx))
        
        logging.info(f"多线程配置: {len(batch_ranges)} 个线程")
        
        # 多线程生成序列
        all_features, all_labels = [], []
        lock = threading.Lock()
        
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            future_to_batch = {
                executor.submit(
                    self.sequence_generator.create_sequence_batch,
                    df_values, feature_cols_indices, label_col_index,
                    start, end, config.SEQUENCE_LENGTH, config.SEQUENCE_STRIDE
                ): (start, end) for start, end in batch_ranges
            }
            
            for future in tqdm(as_completed(future_to_batch), total=len(batch_ranges), desc="多线程创建序列"):
                try:
                    batch_features, batch_labels = future.result()
                    if batch_features and batch_labels:
                        with lock:
                            all_features.extend(batch_features)
                            all_labels.extend(batch_labels)
                except Exception as e:
                    logging.error(f"批次处理失败: {e}")
        
        if not all_features or not all_labels:
            logging.error("没有成功创建任何序列，请检查数据和配置")
            return
        
        # 转换为numpy数组
        features = np.array(all_features)
        labels = np.array(all_labels)
        n_samples, seq_len, n_features = features.shape
        features_flat = features.reshape(n_samples, seq_len * n_features)
        
        # 验证结果
        logging.info(f"序列创建完成: {n_samples} 个样本, {seq_len} 序列长度, {n_features} 特征数")
        
        # 保存CSV
        csv_df = pd.DataFrame(features_flat)
        csv_df["label"] = labels.astype(int)
        csv_df.to_csv(config.TRAINING_CSV_PATH, index=False)
        
        logging.info(f"数据保存完成! 路径: {config.TRAINING_CSV_PATH}")
        logging.info(f"数据集信息: {n_samples} 个样本, {features_flat.shape[1]} 个特征")
    
    def process_symbol(self, symbol: str) -> Optional[pd.DataFrame]:
        """处理单个交易对"""
        logging.info(f"开始处理 {symbol}")
        
        # 下载数据
        df = self.data_downloader.download_and_process_data(
            symbol, config.KLINE_INTERVAL, config.START_DATE, config.END_DATE
        )
        if df is None:
            logging.warning(f"跳过 {symbol}：下载或处理数据失败")
            return None
        
        # 计算指标
        df_with_indicators = self.indicator_orchestrator.calculate_all_indicators(df)
        if df_with_indicators.empty:
            logging.warning(f"跳过 {symbol}：计算指标后数据为空")
            return None
        
        # 生成标签
        df_with_labels = self.label_generator.create_labels(df_with_indicators)
        if df_with_labels.empty:
            logging.warning(f"跳过 {symbol}：创建标签后数据为空")
            return None
        
        return df_with_labels


def validate_sliding_window_config():
    """验证滑窗配置的合理性（兼容性函数）"""
    return ConfigValidator.validate_sliding_window_config()


def analyze_data_independence(total_data_length, sequence_length, stride):
    """分析数据独立性和重叠情况（兼容性函数）"""
    return ConfigValidator.analyze_data_independence(total_data_length, sequence_length, stride)


def get_download_urls(symbol, interval, start_date_str, end_date_str):
    """获取下载URLs（兼容性函数）"""
    return DataDownloader.get_download_urls(symbol, interval, start_date_str, end_date_str)


def download_and_process_data(symbol, interval, start_date, end_date):
    """下载并处理数据（兼容性函数）"""
    return DataDownloader.download_and_process_data(symbol, interval, start_date, end_date)


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """计算所有技术指标（兼容性函数）"""
    orchestrator = TechnicalIndicatorOrchestrator()
    return orchestrator.calculate_all_indicators(df)


def create_labels(df: pd.DataFrame) -> pd.DataFrame:
    """创建标签（兼容性函数）"""
    return LabelGenerator.create_labels(df)


def create_sequence_batch(df_values, feature_cols_indices, label_col_index,
                         start_idx, end_idx, sequence_length, stride=None):
    """创建序列批次（兼容性函数）"""
    if stride is None:
        stride = config.SEQUENCE_STRIDE
    return SequenceGenerator.create_sequence_batch(
        df_values, feature_cols_indices, label_col_index,
        start_idx, end_idx, sequence_length, stride
    )


def prepare_and_save_csv_optimized(df: pd.DataFrame):
    """准备并保存CSV（兼容性函数）"""
    orchestrator = DataPreparerOrchestrator()
    return orchestrator.prepare_and_save_csv(df)


def main():
    """主函数"""
    # 验证滑窗配置
    if not ConfigValidator.validate_sliding_window_config():
        logging.error("滑窗配置验证失败，请检查配置文件")
        return
    
    # 创建协调器
    orchestrator = DataPreparerOrchestrator()
    all_processed_dfs = []
    symbols_to_process = [s for s in config.SYMBOLS if s]
    
    # 处理所有交易对
    for symbol in symbols_to_process:
        df = orchestrator.process_symbol(symbol)
        if df is not None:
            all_processed_dfs.append(df)
    
    if not all_processed_dfs:
        logging.error("所有交易对均未能成功处理，无法生成训练数据")
        return
    
    # 合并数据
    final_df = pd.concat(all_processed_dfs)
    final_df.sort_index(inplace=True)
    final_df.reset_index(drop=True, inplace=True)
    
    logging.info(f"所有交易对处理完毕，共合并 {len(final_df):,} 条数据")
    
    # 保存CSV
    orchestrator.prepare_and_save_csv(final_df)
    logging.info("数据准备全流程成功完成！")


if __name__ == "__main__":
    main()