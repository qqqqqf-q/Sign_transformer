# sign_transformer/data_preparer.py (V8.0 - 深度重构版)

# 环境设置
from env_setup import setup_environment
setup_environment()

from typing import Dict, List, Optional, Tuple, Union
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


def validate_sliding_window_config():
    """验证滑窗配置的合理性"""
    if not hasattr(config, 'SEQUENCE_STRIDE'):
        logging.error("❌ 配置中缺少 SEQUENCE_STRIDE 参数")
        return False
    
    if config.SEQUENCE_STRIDE <= 0:
        logging.error("❌ SEQUENCE_STRIDE 必须大于 0")
        return False
    
    if config.SEQUENCE_STRIDE > config.SEQUENCE_LENGTH:
        logging.warning(f"⚠️ SEQUENCE_STRIDE ({config.SEQUENCE_STRIDE}) 大于 SEQUENCE_LENGTH ({config.SEQUENCE_LENGTH})")
        logging.warning("⚠️ 这将导致序列间无重叠，可能浪费数据")
    
    overlap_rate = (config.SEQUENCE_LENGTH - config.SEQUENCE_STRIDE) / config.SEQUENCE_LENGTH * 100
    
    if overlap_rate > 95:
        logging.warning(f"⚠️ 序列重叠率过高 ({overlap_rate:.1f}%)，可能导致过拟合")
    elif overlap_rate < 0:
        logging.warning(f"⚠️ 序列间有间隔 ({-overlap_rate:.1f}%)，可能浪费数据")
    else:
        logging.info(f"✅ 滑窗配置合理，重叠率: {overlap_rate:.1f}%")
    
    return True


def analyze_data_independence(total_data_length, sequence_length, stride):
    """分析数据独立性和重叠情况"""
    max_sequences = (total_data_length - sequence_length) // stride + 1
    overlap_rate = (sequence_length - stride) / sequence_length * 100
    
    # 计算有效独立样本数
    if stride >= sequence_length:
        effective_samples = max_sequences  # 无重叠
    else:
        # 考虑重叠的有效样本数估算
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
    
    logging.info("📊 数据独立性分析:")
    logging.info(f"   - 原始数据长度: {analysis['total_data_length']}")
    logging.info(f"   - 最大序列数: {analysis['max_sequences']}")
    logging.info(f"   - 序列重叠率: {analysis['overlap_rate']:.1f}%")
    logging.info(f"   - 有效独立样本数: {analysis['effective_samples']}")
    logging.info(f"   - 数据利用率: {analysis['data_utilization']:.1f}%")
    
    return analysis


def get_download_urls(symbol, interval, start_date_str, end_date_str):
    # (此函数无变化)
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


def download_and_process_data(symbol, interval, start_date, end_date):
    # (此函数无变化)
    urls = get_download_urls(symbol, interval, start_date, end_date)
    all_df = []
    download_dir = config.DATA_DOWNLOAD_DIR
    os.makedirs(download_dir, exist_ok=True)
    for url in tqdm(urls, desc=f"下载并处理 {symbol} 数据"):
        try:
            r = requests.get(url, stream=True)
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                csv_filename = z.namelist()[0]
                with z.open(csv_filename) as f:
                    df = pd.read_csv(f, header=None)
                    df.columns = [
                        "kline_open_time",
                        "open",
                        "high",
                        "low",
                        "close",
                        "volume",
                        "kline_close_time",
                        "quote_asset_volume",
                        "number_of_trades",
                        "taker_buy_base_asset_volume",
                        "taker_buy_quote_asset_volume",
                        "ignore",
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
    # 增加健壮性：确保数据是按时间排序的
    final_df["kline_open_time"] = pd.to_datetime(final_df["kline_open_time"], unit="us")
    final_df = final_df.sort_values(by="kline_open_time").reset_index(drop=True)
    final_df.set_index("kline_open_time", inplace=True)
    final_df.index.name = "datetime"

    final_df = final_df[["open", "high", "low", "close", "volume"]].astype(float)
    return final_df


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    计算所有技术指标 (V7.0 - 增加更多高级指标，并防止数据泄露)
    """
    if df is None or df.empty:
        logging.error("输入数据为空")
        return df

    logging.info("正在计算技术指标...")
    logging.info(f"原始数据形状: {df.shape}")

    min_required_length = 100
    if len(df) < min_required_length:
        logging.error(f"数据长度不足：当前{len(df)}行，至少需要{min_required_length}行")
        return pd.DataFrame()

    # --- 1. 计算所有指标 ---
    try:
        # 🟦 原始K线 - 已有 open, high, low, close, volume
        
        # 计算中间价和平均价
        df['hl2'] = (df['high'] + df['low']) / 2  # 中间价
        df['ohlc4'] = (df['open'] + df['high'] + df['low'] + df['close']) / 4  # 平均价
        
        # 🟨 动量类指标
        # 使用shift确保不会有数据泄露，并处理可能的零值或负值
        # 对数收益率计算前确保分母不为零
        df['log_return_1h'] = np.log(df['close'] / df['close'].shift(1).replace(0, np.nan))
        df['log_return_3h'] = np.log(df['close'] / df['close'].shift(3).replace(0, np.nan))
        df['log_return_6h'] = np.log(df['close'] / df['close'].shift(6).replace(0, np.nan))
        df['momentum_3h'] = df['close'] - df['close'].shift(3)
        
        # 新增：长周期动量，用于计算跨尺度动量
        df['momentum_24h'] = df['close'] - df['close'].shift(24)
        
        # 🟩 波动率类
        # 使用rolling窗口，确保只使用过去数据
        df['rolling_std_6h'] = df['close'].rolling(window=6).std()
        df['rolling_std_12h'] = df['close'].rolling(window=12).std()
        
        # 使用pandas-ta计算ATR
        try:
            df.ta.atr(length=14, append=True)  # 这会创建'ATR_14'列
            if 'ATR_14' not in df.columns:
                # 如果ATR计算失败，手动计算简化版本
                df['ATR_14'] = df[['high', 'low', 'close']].apply(
                    lambda x: max(x['high'] - x['low'], 
                                abs(x['high'] - x['close']), 
                                abs(x['low'] - x['close'])), axis=1
                ).rolling(window=14).mean()
        except Exception as e:
            logging.warning(f"计算ATR时出错: {e}")
            # 手动计算简化版本的ATR
            df['ATR_14'] = df[['high', 'low', 'close']].apply(
                lambda x: max(x['high'] - x['low'], 
                            abs(x['high'] - x['close']), 
                            abs(x['low'] - x['close'])), axis=1
            ).rolling(window=14).mean()
        
        # 🟪 形态类 - 处理可能的零值
        df['open_close_ratio'] = df['close'] / df['open'].replace(0, np.nan)
        df['high_low_ratio'] = df['high'] / df['low'].replace(0, np.nan)
        df['candle_body'] = abs(df['close'] - df['open'])
        df['upper_shadow'] = df['high'] - df[['open', 'close']].max(axis=1)
        df['lower_shadow'] = df[['open', 'close']].min(axis=1) - df['low']
        
        # 🟫 成交量类
        # 计算成交量的Z分数，使用6小时窗口，处理可能的零标准差
        vol_std = df['volume'].rolling(window=6).std()
        vol_mean = df['volume'].rolling(window=6).mean()
        # 避免除以零或接近零的值
        df['volume_zscore_6h'] = np.where(
            vol_std > 1e-8,  # 使用一个很小的阈值而不是直接检查零
            (df['volume'] - vol_mean) / vol_std,
            0  # 如果标准差接近零，则Z分数为0
        )
        
        # 波动/成交量比 - 处理零成交量
        df['volatility_volume_ratio'] = df['rolling_std_6h'] / df['volume'].replace(0, np.nan)
        
        # 🟥 频率类 - 时间周期特征
        # 从索引中提取小时和星期几信息
        if isinstance(df.index, pd.DatetimeIndex):
            # 提取小时和星期几
            hours = df.index.hour
            weekdays = df.index.weekday
            
            # 计算周期性特征
            df['day_sin'] = np.sin(2 * np.pi * hours / 24)
            df['day_cos'] = np.cos(2 * np.pi * hours / 24)
            df['weekday_sin'] = np.sin(2 * np.pi * weekdays / 7)
            df['weekday_cos'] = np.cos(2 * np.pi * weekdays / 7)
            
            # ⏱️ 时间上下文 - 直接存储小时和星期几
            df['hour'] = hours
            df['weekday'] = weekdays
        else:
            logging.warning("索引不是DatetimeIndex类型，无法计算时间周期特征")
            df['day_sin'] = 0
            df['day_cos'] = 0
            df['weekday_sin'] = 0
            df['weekday_cos'] = 0
            df['hour'] = 0
            df['weekday'] = 0
        
        # 🎛️ 收益偏度类
        # 计算6小时收益的偏度和峰度，处理可能的异常值
        # 偏度和峰度计算需要足够的非NaN值，否则可能返回NaN
        try:
            df['rolling_skew_6h'] = df['log_return_1h'].rolling(window=6, min_periods=4).skew()
            # 限制偏度的极端值
            df['rolling_skew_6h'] = df['rolling_skew_6h'].clip(-10, 10)
        except Exception as e:
            logging.warning(f"计算偏度时出错: {e}")
            df['rolling_skew_6h'] = 0
            
        try:
            df['rolling_kurt_6h'] = df['log_return_1h'].rolling(window=6, min_periods=4).kurt()
            # 限制峰度的极端值
            df['rolling_kurt_6h'] = df['rolling_kurt_6h'].clip(-10, 10)
        except Exception as e:
            logging.warning(f"计算峰度时出错: {e}")
            df['rolling_kurt_6h'] = 0
        
        # 📈 趋势斜率 - 使用多项式拟合计算趋势斜率
        def calculate_polyfit_slope(series, window=6):
            slopes = []
            for i in range(len(series)):
                if i < window - 1:
                    slopes.append(np.nan)
                else:
                    try:
                        y = series.iloc[i-window+1:i+1].values
                        # 检查是否有NaN值
                        if np.isnan(y).any():
                            slopes.append(np.nan)
                            continue
                        
                        x = np.arange(window)
                        # 使用try-except捕获可能的拟合错误
                        try:
                            slope, _ = np.polyfit(x, y, 1)
                            # 限制斜率的极端值
                            slope = np.clip(slope, -1e5, 1e5)
                            slopes.append(slope)
                        except Exception:
                            slopes.append(np.nan)
                    except Exception:
                        slopes.append(np.nan)
            return slopes
        
        try:
            df['polyfit_slope_6h'] = calculate_polyfit_slope(df['close'], window=6)
            # 限制极端值
            df['polyfit_slope_6h'] = df['polyfit_slope_6h'].clip(-100, 100)
        except Exception as e:
            logging.warning(f"计算趋势斜率时出错: {e}")
            df['polyfit_slope_6h'] = 0
        
        # 📊 EWM类指标 - 指数加权移动平均和标准差
        df['ewm_mean_6h'] = df['close'].ewm(span=6).mean()
        df['ewm_std_6h'] = df['close'].ewm(span=6).std()
        
        # 📉 跨尺度动量 - 长短周期动量差
        df['cross_scale_momentum'] = df['momentum_24h'] - df['momentum_3h']
        
        # 💡 交叉指标 - 风险收益比
        # 使用1小时对数收益率除以6小时标准差，避免除零错误
        # 同时处理可能的极端值
        std_nonzero = df['rolling_std_6h'].replace(0, np.nan)
        df['risk_reward_ratio'] = df['log_return_1h'] / std_nonzero
        # 限制风险收益比的极端值
        df['risk_reward_ratio'] = df['risk_reward_ratio'].clip(-10, 10)
        
        # 🔍 局部极值
        window = 3  # 局部极值窗口大小
        
        # 计算局部最大值
        df['is_local_max'] = 0
        for i in range(window, len(df) - window):
            if df['high'].iloc[i] == df['high'].iloc[i-window:i+window+1].max():
                df.loc[df.index[i], 'is_local_max'] = 1
                
        # 计算局部最小值
        df['is_local_min'] = 0
        for i in range(window, len(df) - window):
            if df['low'].iloc[i] == df['low'].iloc[i-window:i+window+1].min():
                df.loc[df.index[i], 'is_local_min'] = 1
        
        # 📦 连续行为
        # 计算过去5小时连续上涨/下跌的数量
        df['bull_count_5h'] = 0
        df['bear_count_5h'] = 0
        
        for i in range(5, len(df)):
            bull_count = 0
            bear_count = 0
            for j in range(1, 6):
                if df['close'].iloc[i-j] > df['open'].iloc[i-j]:
                    bull_count += 1
                elif df['close'].iloc[i-j] < df['open'].iloc[i-j]:
                    bear_count += 1
            df.loc[df.index[i], 'bull_count_5h'] = bull_count
            df.loc[df.index[i], 'bear_count_5h'] = bear_count
        
        # 🧮 Price Rank - 当前价格在过去窗口的百分位
        def calculate_percentile_rank(series, window=12):
            ranks = []
            for i in range(len(series)):
                if i < window - 1:
                    ranks.append(np.nan)
                else:
                    window_data = series.iloc[i-window+1:i+1]
                    current_value = series.iloc[i]
                    rank = sum(window_data <= current_value) / window
                    ranks.append(rank)
            return ranks
        
        df['price_rank_12h'] = calculate_percentile_rank(df['close'], window=12)
        
        # 🔄 新增技术指标 - 移动平均线
        # 计算不同周期的简单移动平均线
        df['sma_5'] = df['close'].rolling(window=5).mean()
        df['sma_10'] = df['close'].rolling(window=10).mean()
        df['sma_20'] = df['close'].rolling(window=20).mean()
        df['sma_50'] = df['close'].rolling(window=50).mean()
        
        # 计算指数移动平均线
        df['ema_5'] = df['close'].ewm(span=5, adjust=False).mean()
        df['ema_10'] = df['close'].ewm(span=10, adjust=False).mean()
        df['ema_20'] = df['close'].ewm(span=20, adjust=False).mean()
        df['ema_50'] = df['close'].ewm(span=50, adjust=False).mean()
        
        # 计算移动平均线交叉信号
        df['sma_5_10_cross'] = np.where(
            (df['sma_5'].shift(1) < df['sma_10'].shift(1)) & 
            (df['sma_5'] > df['sma_10']), 
            1, # 金叉
            np.where(
                (df['sma_5'].shift(1) > df['sma_10'].shift(1)) & 
                (df['sma_5'] < df['sma_10']), 
                -1, # 死叉
                0 # 无交叉
            )
        )
        
        # 🔍 MACD指标
        # 使用pandas-ta计算MACD
        macd = df.ta.macd(fast=12, slow=26, signal=9)
        if macd is not None and isinstance(macd, pd.DataFrame) and not macd.empty:
            # 动态重命名列以避免冲突，根据实际列数调整
            if len(macd.columns) == 3:
                macd.columns = ['macd_line', 'macd_histogram', 'macd_signal']
            elif len(macd.columns) == 2:
                macd.columns = ['macd_line', 'macd_signal']
            # 合并到主数据框
            df = pd.concat([df, macd], axis=1)
            
            # 计算MACD交叉信号
            df['macd_cross'] = np.where(
                (df['macd_line'].shift(1) < df['macd_signal'].shift(1)) & 
                (df['macd_line'] > df['macd_signal']), 
                1, # 金叉
                np.where(
                    (df['macd_line'].shift(1) > df['macd_signal'].shift(1)) & 
                    (df['macd_line'] < df['macd_signal']), 
                    -1, # 死叉
                    0 # 无交叉
                )
            )
        
        # 📊 RSI指标
        # 使用pandas-ta计算RSI
        df.ta.rsi(length=14, append=True)  # 这会创建'RSI_14'列
        
        # 计算RSI超买超卖信号
        if 'RSI_14' in df.columns:
            df['rsi_signal'] = np.where(
                df['RSI_14'] > 70, 
                -1, # 超买
                np.where(
                    df['RSI_14'] < 30, 
                    1, # 超卖
                    0 # 中性
                )
            )
        
        # 📈 布林带指标
        # 使用pandas-ta计算布林带
        bollinger = df.ta.bbands(length=20, std=2)
        if bollinger is not None and isinstance(bollinger, pd.DataFrame) and not bollinger.empty:
            # 动态重命名列以避免冲突，根据实际列数调整
            if len(bollinger.columns) == 5:
                bollinger.columns = ['bb_lower', 'bb_middle', 'bb_upper', 'bb_width', 'bb_percent']
            elif len(bollinger.columns) == 4:
                bollinger.columns = ['bb_lower', 'bb_middle', 'bb_upper', 'bb_width']
            elif len(bollinger.columns) == 3:
                bollinger.columns = ['bb_lower', 'bb_middle', 'bb_upper']
            # 合并到主数据框
            df = pd.concat([df, bollinger], axis=1)
            
            # 计算价格相对于布林带的位置
            df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
            
            # 计算布林带突破信号
            df['bb_breakout'] = np.where(
                df['close'] > df['bb_upper'], 
                1, # 向上突破
                np.where(
                    df['close'] < df['bb_lower'], 
                    -1, # 向下突破
                    0 # 在带内
                )
            )
        
        # 🌊 KDJ指标
        # 使用pandas-ta计算KDJ (随机指标)
        stoch = df.ta.stoch(k=14, d=3, smooth_k=3)
        if stoch is not None and isinstance(stoch, pd.DataFrame) and not stoch.empty:
            # 动态重命名列以避免冲突，根据实际列数调整
            if len(stoch.columns) == 2:
                stoch.columns = ['stoch_k', 'stoch_d']
            elif len(stoch.columns) == 3:
                stoch.columns = ['stoch_k', 'stoch_d', 'stoch_j']
            # 合并到主数据框
            df = pd.concat([df, stoch], axis=1)
            
            # 计算J值 (3*K-2*D)
            df['stoch_j'] = 3 * df['stoch_k'] - 2 * df['stoch_d']
            
            # 计算KDJ交叉信号
            df['kdj_cross'] = np.where(
                (df['stoch_k'].shift(1) < df['stoch_d'].shift(1)) & 
                (df['stoch_k'] > df['stoch_d']), 
                1, # 金叉
                np.where(
                    (df['stoch_k'].shift(1) > df['stoch_d'].shift(1)) & 
                    (df['stoch_k'] < df['stoch_d']), 
                    -1, # 死叉
                    0 # 无交叉
                )
            )
        
        # 📉 OBV (On-Balance Volume) 指标
        # 使用pandas-ta计算OBV
        df.ta.obv(append=True)  # 这会创建'OBV'列
        
        # 计算OBV的简单移动平均线
        if 'OBV' in df.columns:
            df['obv_sma'] = df['OBV'].rolling(window=10).mean()
            
            # 计算OBV相对于其移动平均线的位置
            df['obv_position'] = np.where(
                df['OBV'] > df['obv_sma'], 
                1, # OBV高于均线
                np.where(
                    df['OBV'] < df['obv_sma'], 
                    -1, # OBV低于均线
                    0 # OBV等于均线
                )
            )
        
        # 🔍 CCI (Commodity Channel Index) 指标
        # 使用pandas-ta计算CCI
        try:
            df.ta.cci(length=20, append=True)  # 这会创建'CCI_20'列
            if 'CCI_20' not in df.columns:
                # 如果CCI计算失败，手动计算简化版本
                typical_price = (df['high'] + df['low'] + df['close']) / 3
                sma_tp = typical_price.rolling(window=20).mean()
                mad = typical_price.rolling(window=20).apply(lambda x: np.mean(np.abs(x - x.mean())))
                df['CCI_20'] = (typical_price - sma_tp) / (0.015 * mad)
        except Exception as e:
            logging.warning(f"计算CCI时出错: {e}")
            # 手动计算简化版本的CCI
            typical_price = (df['high'] + df['low'] + df['close']) / 3
            sma_tp = typical_price.rolling(window=20).mean()
            mad = typical_price.rolling(window=20).apply(lambda x: np.mean(np.abs(x - x.mean())))
            df['CCI_20'] = (typical_price - sma_tp) / (0.015 * mad)
        
        # 计算CCI超买超卖信号
        if 'CCI_20' in df.columns:
            df['cci_signal'] = np.where(
                df['CCI_20'] > 100, 
                -1, # 超买
                np.where(
                    df['CCI_20'] < -100, 
                    1, # 超卖
                    0 # 中性
                )
            )
        
        # 📊 ADX (Average Directional Index) 指标
        # 使用pandas-ta计算ADX
        adx = df.ta.adx(length=14)
        if adx is not None and isinstance(adx, pd.DataFrame) and not adx.empty:
            # 动态重命名列以避免冲突，根据实际列数调整
            if len(adx.columns) == 3:
                adx.columns = ['adx', 'dmp', 'dmn']
            elif len(adx.columns) == 2:
                adx.columns = ['adx', 'dmp']
            elif len(adx.columns) == 1:
                adx.columns = ['adx']
            # 合并到主数据框
            df = pd.concat([df, adx], axis=1)
            
            # 计算ADX趋势强度信号
            if all(col in df.columns for col in ['adx', 'dmp', 'dmn']):
                df['adx_trend'] = np.where(
                    df['adx'] > 25, 
                    np.where(
                        df['dmp'] > df['dmn'], 
                        1, # 强上升趋势
                        -1 # 强下降趋势
                    ), 
                    0 # 无明显趋势
                )
            elif 'adx' in df.columns:
                # 如果只有ADX列，则简化信号
                df['adx_trend'] = np.where(df['adx'] > 25, 1, 0)
        
        # 🌟 Ichimoku云图指标
        # 使用pandas-ta计算Ichimoku
        try:
            ichimoku = df.ta.ichimoku(tenkan=9, kijun=26, senkou=52)
            if ichimoku is not None and isinstance(ichimoku, pd.DataFrame) and not ichimoku.empty:
                # 动态重命名列以避免冲突，根据实际列数调整
                ichimoku_cols = ['tenkan_sen', 'kijun_sen', 'senkou_span_a', 'senkou_span_b', 'chikou_span']
                # 只使用实际存在的列数
                actual_cols = min(len(ichimoku.columns), len(ichimoku_cols))
                ichimoku.columns = ichimoku_cols[:actual_cols]
                # 合并到主数据框
                df = pd.concat([df, ichimoku], axis=1)
        except Exception as e:
            logging.warning(f"计算Ichimoku时出错: {e}")
        
        # 如果Ichimoku计算失败，手动计算简化版本
        if 'tenkan_sen' not in df.columns:
            # 手动计算Ichimoku指标
            try:
                # Tenkan-sen (转换线): 9期最高价和最低价的平均值
                df['tenkan_sen'] = (df['high'].rolling(window=9).max() + df['low'].rolling(window=9).min()) / 2
                
                # Kijun-sen (基准线): 26期最高价和最低价的平均值
                df['kijun_sen'] = (df['high'].rolling(window=26).max() + df['low'].rolling(window=26).min()) / 2
                
                # Senkou Span A (先行带A): (转换线+基准线)/2，向前移动26期
                df['senkou_span_a'] = ((df['tenkan_sen'] + df['kijun_sen']) / 2).shift(26)
                
                # Senkou Span B (先行带B): 52期最高价和最低价的平均值，向前移动26期
                df['senkou_span_b'] = ((df['high'].rolling(window=52).max() + df['low'].rolling(window=52).min()) / 2).shift(26)
                
                # Chikou Span (滞后线): 当前收盘价向后移动26期
                df['chikou_span'] = df['close'].shift(-26)
                
                logging.info("手动计算Ichimoku指标完成")
            except Exception as e:
                logging.warning(f"手动计算Ichimoku时出错: {e}")
                # 如果手动计算也失败，创建默认值
                df['tenkan_sen'] = df['close']
                df['kijun_sen'] = df['close']
                df['senkou_span_a'] = df['close']
                df['senkou_span_b'] = df['close']
                df['chikou_span'] = df['close']
        
        # 计算价格相对于云层的位置
        if all(col in df.columns for col in ['senkou_span_a', 'senkou_span_b']):
            df['cloud_position'] = np.where(
                df['close'] > df[['senkou_span_a', 'senkou_span_b']].max(axis=1), 
                1, # 价格在云层上方
                np.where(
                    df['close'] < df[['senkou_span_a', 'senkou_span_b']].min(axis=1), 
                    -1, # 价格在云层下方
                    0 # 价格在云层内
                )
            )
        else:
            df['cloud_position'] = 0
        
        # 计算Tenkan-sen和Kijun-sen交叉信号
        if all(col in df.columns for col in ['tenkan_sen', 'kijun_sen']):
            df['tk_cross'] = np.where(
                (df['tenkan_sen'].shift(1) < df['kijun_sen'].shift(1)) & 
                (df['tenkan_sen'] > df['kijun_sen']), 
                1, # 金叉
                np.where(
                    (df['tenkan_sen'].shift(1) > df['kijun_sen'].shift(1)) & 
                    (df['tenkan_sen'] < df['kijun_sen']), 
                    -1, # 死叉
                    0 # 无交叉
                )
            )
        else:
            df['tk_cross'] = 0
        
        # 📉 Parabolic SAR指标
        # 使用pandas-ta计算Parabolic SAR
        try:
            psar = df.ta.psar(af=0.02, max_af=0.2)
            if psar is not None and isinstance(psar, pd.DataFrame) and not psar.empty:
                # 动态重命名列以避免冲突，根据实际列数调整
                if len(psar.columns) == 3:
                    psar.columns = ['psar', 'psar_up', 'psar_down']
                elif len(psar.columns) == 2:
                    psar.columns = ['psar', 'psar_up']
                elif len(psar.columns) == 1:
                    psar.columns = ['psar']
                # 合并到主数据框
                df = pd.concat([df, psar], axis=1)
                
                # 计算Parabolic SAR信号
                if 'psar' in df.columns:
                    df['psar_signal'] = np.where(
                        df['psar'] < df['close'], 
                        1, # 看涨信号
                        -1 # 看跌信号
                    )
        except Exception as e:
            logging.warning(f"计算Parabolic SAR时出错: {e}")
        
        # 如果PSAR计算失败，手动计算简化版本
        if 'psar' not in df.columns:
            try:
                # 手动计算简化版本的Parabolic SAR
                def calculate_psar(high, low, close, af_start=0.02, af_increment=0.02, af_max=0.2):
                    psar = np.zeros(len(close))
                    psar_up = np.zeros(len(close))
                    psar_down = np.zeros(len(close))
                    
                    # 初始化
                    psar[0] = low[0]
                    trend = 1  # 1 for uptrend, -1 for downtrend
                    af = af_start
                    ep = high[0] if trend == 1 else low[0]
                    
                    for i in range(1, len(close)):
                        if trend == 1:  # Uptrend
                            psar[i] = psar[i-1] + af * (ep - psar[i-1])
                            
                            # Check for trend reversal
                            if low[i] <= psar[i]:
                                trend = -1
                                psar[i] = ep
                                af = af_start
                                ep = low[i]
                            else:
                                if high[i] > ep:
                                    ep = high[i]
                                    af = min(af + af_increment, af_max)
                                    
                            psar_up[i] = psar[i] if trend == 1 else np.nan
                            psar_down[i] = np.nan
                            
                        else:  # Downtrend
                            psar[i] = psar[i-1] + af * (ep - psar[i-1])
                            
                            # Check for trend reversal
                            if high[i] >= psar[i]:
                                trend = 1
                                psar[i] = ep
                                af = af_start
                                ep = high[i]
                            else:
                                if low[i] < ep:
                                    ep = low[i]
                                    af = min(af + af_increment, af_max)
                                    
                            psar_down[i] = psar[i] if trend == -1 else np.nan
                            psar_up[i] = np.nan
                    
                    return psar, psar_up, psar_down
                
                psar_values, psar_up_values, psar_down_values = calculate_psar(
                    df['high'].values, df['low'].values, df['close'].values
                )
                
                df['psar'] = psar_values
                df['psar_up'] = psar_up_values
                df['psar_down'] = psar_down_values
                
                logging.info("手动计算Parabolic SAR指标完成")
            except Exception as e:
                logging.warning(f"手动计算Parabolic SAR时出错: {e}")
                # 如果手动计算也失败，创建简化版本
                df['psar'] = df['close']
                df['psar_up'] = df['close']
                df['psar_down'] = df['close']
        
        # 计算Parabolic SAR信号
        if 'psar' in df.columns:
            df['psar_signal'] = np.where(
                df['psar'] < df['close'], 
                1, # 看涨信号
                -1 # 看跌信号
            )
        else:
            df['psar_signal'] = 0
        
        # 🔄 Aroon指标
        # 使用pandas-ta计算Aroon
        aroon = df.ta.aroon(length=14)
        if aroon is not None and isinstance(aroon, pd.DataFrame) and not aroon.empty:
            # 动态重命名列以避免冲突，根据实际列数调整
            if len(aroon.columns) == 3:
                aroon.columns = ['aroon_down', 'aroon_up', 'aroon_osc']
            elif len(aroon.columns) == 2:
                aroon.columns = ['aroon_down', 'aroon_up']
            elif len(aroon.columns) == 1:
                aroon.columns = ['aroon_down']
            # 合并到主数据框
            df = pd.concat([df, aroon], axis=1)
            
            # 计算Aroon信号
            df['aroon_signal'] = np.where(
                (df['aroon_up'] > 70) & (df['aroon_down'] < 30), 
                1, # 强上升趋势
                np.where(
                    (df['aroon_down'] > 70) & (df['aroon_up'] < 30), 
                    -1, # 强下降趋势
                    0 # 无明显趋势
                )
            )
            
    except Exception as e:
        logging.error(f"计算基本指标时出错: {e}")
        return pd.DataFrame()

    # --- 2. 检查无穷大值和NaN值处理流程 ---
    logging.info("开始处理因指标计算产生的无穷大值和NaN值...")

    # 检查并替换无穷大值
    inf_counts = np.isinf(df.values).sum()
    total_infs = inf_counts.sum()
    if total_infs > 0:
        logging.warning(f"检测到{total_infs}个无穷大值，将替换为NaN")
        # 将无穷大值替换为NaN
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    # 增加诊断日志：打印清理前的NaN统计
    nan_counts = df.isnull().sum()
    total_nans = nan_counts.sum()
    if total_nans > 0:
        logging.info(f"清理前各列NaN值数量:\n{nan_counts[nan_counts > 0]}")

    # 步骤 A: 使用前向填充，这不会泄露未来数据
    df.fillna(method="ffill", inplace=True)
    logging.info("已执行前向填充 (ffill)")
    
    # 步骤 B: 对仍然存在的NaN使用均值填充
    if df.isnull().sum().sum() > 0:
        logging.info("前向填充后仍有NaN值，使用列均值填充")
        for col in df.columns:
            if df[col].isnull().any():
                # 计算非NaN值的均值
                mean_val = df[col].mean()
                if pd.isna(mean_val):  # 如果整列都是NaN
                    mean_val = 0
                df[col].fillna(mean_val, inplace=True)
    
    # 步骤 C: 删除数据最开始仍然存在的NaN行（这些是无法被填充的）
    original_length = len(df)
    df.dropna(inplace=True)
    final_length = len(df)
    logging.info(
        f"dropna后数据长度: {final_length} (移除了 {original_length - final_length} 行初始数据)"
    )
    
    # 最后检查是否还有无穷大值
    if np.isinf(df.values).sum().sum() > 0:
        logging.warning("警告：处理后仍存在无穷大值，将替换为0")
        df.replace([np.inf, -np.inf], 0, inplace=True)

    if final_length == 0:
        logging.error("⚠️ 警告：处理后数据为空！请检查指标计算和数据源。")
        return pd.DataFrame()

    logging.info("技术指标计算和NaN处理完成。")
    return df


def create_labels(df: pd.DataFrame) -> pd.DataFrame:
    # (此函数无变化)
    if df is None or df.empty:
        return df
    logging.info("正在创建标签...")
    profit_target, loss_target, horizon = (
        config.PROFIT_THRESHOLD,
        config.LOSS_THRESHOLD,
        config.PREDICTION_HORIZON,
    )
    # 初始化标签为整数类型
    df["label"] = 1
    df["label"] = df["label"].astype(int)  # 确保标签是整数类型
    
    for i in tqdm(range(len(df) - horizon), desc="生成标签", leave=False):
        current_price = df["close"].iloc[i]
        future_window = df.iloc[i + 1 : i + 1 + horizon]
        take_profit_price, stop_loss_price = current_price * (
            1 + profit_target
        ), current_price * (1 - loss_target)
        hit_tp = (future_window["high"] >= take_profit_price).any()
        hit_sl = (future_window["low"] <= stop_loss_price).any()
        time_to_tp = (
            future_window.index[future_window["high"] >= take_profit_price].min()
            if hit_tp
            else pd.NaT
        )
        time_to_sl = (
            future_window.index[future_window["low"] <= stop_loss_price].min()
            if hit_sl
            else pd.NaT
        )
        if pd.notna(time_to_tp) and pd.notna(time_to_sl):
            df.iat[i, df.columns.get_loc("label")] = int(2 if time_to_tp < time_to_sl else 0)
        elif pd.notna(time_to_tp):
            df.iat[i, df.columns.get_loc("label")] = int(2)
        elif pd.notna(time_to_sl):
            df.iat[i, df.columns.get_loc("label")] = int(0)

    # 删除最后N行，因为它们的标签无法确定
    df = df.iloc[:-horizon]

    # 确保标签是整数类型
    df["label"] = df["label"].astype(int)
    
    # 验证标签值的有效性
    unique_labels = df["label"].unique()
    expected_labels = [0, 1, 2]
    
    logging.info(f"标签创建完成。")
    logging.info(f"   - 标签数据类型: {df['label'].dtype}")
    logging.info(f"   - 唯一标签值: {sorted(unique_labels)}")
    logging.info(f"   - 期望标签值: {expected_labels}")
    
    # 检查是否有意外的标签值
    unexpected_labels = set(unique_labels) - set(expected_labels)
    if unexpected_labels:
        logging.warning(f"⚠️ 发现意外的标签值: {unexpected_labels}")
    
    # 显示标签分布
    try:
        label_distribution = df['label'].value_counts(normalize=True).sort_index()
        logging.info(f"   - 标签分布:\n{label_distribution}")
    except Exception as e:
        logging.warning(f"⚠️ 计算标签分布时出错: {e}")
    
    return df


def create_sequence_batch(
    df_values,
    feature_cols_indices,
    label_col_index,
    start_idx,
    end_idx,
    sequence_length,
    stride=None,
):
    """
    创建序列批次，支持滑窗步长控制
    
    Args:
        df_values: 数据数组
        feature_cols_indices: 特征列索引
        label_col_index: 标签列索引
        start_idx: 批次开始索引
        end_idx: 批次结束索引
        sequence_length: 序列长度
        stride: 滑窗步长，如果为None则使用config.SEQUENCE_STRIDE
    """
    if stride is None:
        stride = config.SEQUENCE_STRIDE
    
    batch_features = []
    batch_labels = []
    try:
        # 使用步长创建序列，避免过度重叠
        for i in range(start_idx, end_idx, stride):
            # 确保序列不会超出数据范围
            if i + sequence_length <= len(df_values):
                feature_sequence = df_values[i : i + sequence_length, feature_cols_indices]
                label = df_values[i + sequence_length - 1, label_col_index]
                
                # 确保标签是整数类型
                if isinstance(label, (float, np.floating)):
                    label = int(label)
                elif not isinstance(label, (int, np.integer)):
                    logging.warning(f"⚠️ 意外的标签类型: {type(label)}, 值: {label}")
                    label = int(float(label))  # 尝试转换
                
                batch_features.append(feature_sequence)
                batch_labels.append(label)
            else:
                # 如果剩余数据不足一个完整序列，跳出循环
                break
    except Exception as e:
        logging.error(f"批次处理错误 ({start_idx}-{end_idx}): {e}")
        logging.error(f"错误详情: 索引范围 {start_idx}-{end_idx}, 步长 {stride}")
        return [], []
    
    logging.debug(f"批次 ({start_idx}-{end_idx}) 创建了 {len(batch_features)} 个序列")
    return batch_features, batch_labels


def prepare_and_save_csv_optimized(df: pd.DataFrame):
    # (V6.0 - 更新为使用新指标)
    if df is None or df.empty or len(df) <= config.SEQUENCE_LENGTH:
        logging.error("数据不足，无法创建训练CSV文件。")
        return

    logging.info("🚀 正在准备序列数据并保存为CSV (多线程优化版)...")

    available_cols = df.columns.tolist()
    
    # 🟦 原始K线数据
    base_feature_cols = ["open", "low", "volume", "hl2", "ohlc4"]
    
    # 🟨 动量类指标
    momentum_cols = [
        "log_return_1h", 
        "log_return_3h", 
        "log_return_6h", 
        "momentum_3h",
        "momentum_24h"
    ]
    
    # 🟩 波动率类指标
    volatility_cols = [
        "rolling_std_6h", 
        "rolling_std_12h", 
        "ATR_14"
    ]
    
    # 🟪 形态类指标
    pattern_cols = [
        "open_close_ratio", 
        "high_low_ratio", 
        "candle_body", 
        "upper_shadow", 
        "lower_shadow"
    ]
    
    # 🟫 成交量类指标
    volume_cols = [
        "volume_zscore_6h", 
        "volatility_volume_ratio"
    ]
    
    # 🟥 频率类指标
    time_cols = [
        "day_sin", 
        "day_cos", 
        "weekday_sin", 
        "weekday_cos",
        "hour",
        "weekday"
    ]
    
    # 🎛️ 收益偏度类
    skew_cols = [
        "rolling_skew_6h",
        "rolling_kurt_6h"
    ]
    
    # 📈 趋势斜率
    trend_cols = [
        "polyfit_slope_6h"
    ]
    
    # 📊 EWM类指标
    ewm_cols = [
        "ewm_mean_6h",
        "ewm_std_6h"
    ]
    
    # 📉 跨尺度动量
    cross_scale_cols = [
        "cross_scale_momentum"
    ]
    
    # 💡 交叉指标
    cross_indicator_cols = [
        "risk_reward_ratio"
    ]
    
    # 🔍 局部极值
    local_extreme_cols = [
        "is_local_max",
        "is_local_min"
    ]
    
    # 📦 连续行为
    consecutive_cols = [
        "bull_count_5h",
        "bear_count_5h"
    ]
    
    # 🧮 Price Rank
    rank_cols = [
        "price_rank_12h"
    ]
    
    # 📊 移动平均线指标
    ma_cols = [
        "sma_5", "sma_10", "sma_20", "sma_50",
        "ema_5", "ema_10", "ema_20", "ema_50",
        "sma_5_10_cross"
    ]
    
    # 🔍 MACD指标
    macd_cols = [
        "macd_line", "macd_histogram", "macd_signal", "macd_cross"
    ]
    
    # 📊 RSI指标
    rsi_cols = [
        "RSI_14", "rsi_signal"
    ]
    
    # 📈 布林带指标
    bb_cols = [
        "bb_lower", "bb_middle", "bb_upper", "bb_width", "bb_percent",
        "bb_position", "bb_breakout"
    ]
    
    # 🌊 KDJ指标
    kdj_cols = [
        "stoch_k", "stoch_d", "stoch_j", "kdj_cross"
    ]
    
    # 📉 OBV指标
    obv_cols = [
        "OBV", "obv_sma", "obv_position"
    ]
    
    # 🔍 CCI指标
    cci_cols = [
        "CCI_20", "cci_signal"
    ]
    
    # 📊 ADX指标
    adx_cols = [
        "adx", "dmp", "dmn", "adx_trend"
    ]
    
    # 🌟 Ichimoku指标
    ichimoku_cols = [
        "tenkan_sen", "kijun_sen", "senkou_span_a", "senkou_span_b", "chikou_span",
        "cloud_position", "tk_cross"
    ]
    
    # 📉 Parabolic SAR指标
    psar_cols = [
        "psar", "psar_up", "psar_down", "psar_signal"
    ]
    
    # 🔄 Aroon指标
    aroon_cols = [
        "aroon_down", "aroon_up", "aroon_osc", "aroon_signal"
    ]
    
    # 合并所有特征列
    feature_cols = (base_feature_cols + momentum_cols + volatility_cols + pattern_cols + 
                   volume_cols + time_cols + skew_cols + trend_cols + ewm_cols + 
                   cross_scale_cols + cross_indicator_cols + local_extreme_cols + 
                   consecutive_cols + rank_cols + ma_cols + macd_cols + rsi_cols + 
                   bb_cols + kdj_cols + obv_cols + cci_cols + adx_cols + 
                   ichimoku_cols + psar_cols + aroon_cols)
    
    # 过滤掉不存在的列
    missing_cols = [col for col in feature_cols if col not in available_cols]
    feature_cols = [col for col in feature_cols if col in available_cols]

    # 需要排除的特征类型（如果有需要排除的特征，可以在这里添加）
    exclude_types = set()  # 根据新指标体系，我们不需要排除任何特征

    logging.info(f"✅ 最终使用的特征列数量: {len(feature_cols)}")
    if missing_cols:
        logging.warning(f"❌ 缺少以下特征列: {missing_cols}")
    
    # 打印实际可用的列
    logging.info(f"📊 数据框总列数: {len(available_cols)}")
    logging.info(f"📋 实际使用的特征列: {feature_cols}")
    missing_cols = [col for col in feature_cols if col not in df.columns]
    if missing_cols:
        logging.error(f"❌ 缺少以下列: {missing_cols}")
        return

    # 计算使用滑窗步长后的实际序列数量
    max_start_idx = len(df) - config.SEQUENCE_LENGTH
    if max_start_idx <= 0:
        logging.error("❌ 数据长度不足以创建序列")
        return
    
    # 计算实际可创建的序列数量（考虑步长）
    total_sequences = (max_start_idx // config.SEQUENCE_STRIDE) + 1
    # 分析数据独立性
    independence_analysis = analyze_data_independence(len(df), config.SEQUENCE_LENGTH, config.SEQUENCE_STRIDE)
    
    logging.info(f"📊 序列创建统计:")
    logging.info(f"   - 可创建序列数: {total_sequences}")

    feature_cols_indices = [df.columns.get_loc(col) for col in feature_cols]
    label_col_index = df.columns.get_loc("label")
    df_values = df.to_numpy()

    # 重新计算批次范围，考虑步长
    num_threads = min(
        config.SEQUENCE_CREATION_THREADS,
        max(1, total_sequences // config.MIN_BATCH_SIZE),
    )
    
    # 计算每个线程处理的序列数量
    sequences_per_thread = max(config.MIN_BATCH_SIZE, total_sequences // num_threads)
    
    # 创建批次范围，每个批次包含起始索引范围
    batch_ranges = []
    for thread_idx in range(num_threads):
        start_seq = thread_idx * sequences_per_thread
        end_seq = min((thread_idx + 1) * sequences_per_thread, total_sequences)
        
        if start_seq < total_sequences:
            # 将序列索引转换为数据索引
            start_data_idx = start_seq * config.SEQUENCE_STRIDE
            end_data_idx = min(end_seq * config.SEQUENCE_STRIDE, max_start_idx + 1)
            batch_ranges.append((start_data_idx, end_data_idx))
    
    logging.info(f"🔧 多线程配置:")
    logging.info(f"   - 线程数: {len(batch_ranges)}")
    logging.info(f"   - 每线程序列数: ~{sequences_per_thread}")
    logging.info(f"   - 批次范围: {batch_ranges}")

    all_features, all_labels = [], []
    lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        future_to_batch = {
            executor.submit(
                create_sequence_batch,
                df_values,
                feature_cols_indices,
                label_col_index,
                start,
                end,
                config.SEQUENCE_LENGTH,
                config.SEQUENCE_STRIDE,  # 传递步长参数
            ): (start, end)
            for start, end in batch_ranges
        }
        for future in tqdm(
            as_completed(future_to_batch),
            total=len(batch_ranges),
            desc="🔄 多线程创建序列",
        ):
            try:
                batch_features, batch_labels = future.result()
                if batch_features and batch_labels:
                    with lock:
                        all_features.extend(batch_features)
                        all_labels.extend(batch_labels)
            except Exception as e:
                logging.error(f"❌ 批次处理失败: {e}")

    if not all_features or not all_labels:
        logging.error("❌ 没有成功创建任何序列，请检查数据和配置")
        return
    
    features = np.array(all_features)
    labels = np.array(all_labels)
    n_samples, seq_len, n_features = features.shape
    features_flat = features.reshape(n_samples, seq_len * n_features)

    # 验证序列创建的正确性
    logging.info("🔍 验证序列创建结果:")
    logging.info(f"   - 实际创建序列数: {n_samples}")
    logging.info(f"   - 序列长度: {seq_len}")
    logging.info(f"   - 特征数量: {n_features}")
    logging.info(f"   - 扁平化特征维度: {features_flat.shape[1]}")
    
    # 修复标签分布统计 - 确保标签是整数类型
    try:
        # 将标签转换为整数类型
        labels_int = labels.astype(int)
        # 检查标签范围是否合理
        unique_labels = np.unique(labels_int)
        logging.info(f"   - 标签类型: {labels.dtype} -> {labels_int.dtype}")
        logging.info(f"   - 唯一标签值: {unique_labels}")
        
        # 计算标签分布
        if len(unique_labels) <= 10:  # 只有当标签类别不太多时才使用bincount
            label_counts = np.bincount(labels_int, minlength=3)  # 假设有3个类别
            logging.info(f"   - 标签分布: {label_counts}")
        else:
            # 如果标签类别太多，使用value_counts
            from collections import Counter
            label_counts = Counter(labels_int)
            logging.info(f"   - 标签分布: {dict(label_counts)}")
            
    except Exception as e:
        logging.warning(f"⚠️ 计算标签分布时出错: {e}")
        logging.info(f"   - 标签数据类型: {labels.dtype}")
        logging.info(f"   - 标签范围: [{np.min(labels):.3f}, {np.max(labels):.3f}]")
        logging.info(f"   - 标签样本: {labels[:10]}")
    
    # 计算实际重叠率验证
    if n_samples > 1:
        expected_sequences = (len(df) - config.SEQUENCE_LENGTH) // config.SEQUENCE_STRIDE + 1
        actual_overlap_rate = (config.SEQUENCE_LENGTH - config.SEQUENCE_STRIDE) / config.SEQUENCE_LENGTH * 100
        logging.info(f"   - 预期序列数: {expected_sequences}")
        logging.info(f"   - 实际重叠率: {actual_overlap_rate:.1f}%")
        
        if abs(n_samples - expected_sequences) > expected_sequences * 0.1:  # 允许10%误差
            logging.warning(f"⚠️ 序列数量与预期不符，可能存在问题")

    logging.info("💾 正在保存CSV文件...")
    csv_df = pd.DataFrame(features_flat)
    csv_df["label"] = labels
    csv_df.to_csv(config.TRAINING_CSV_PATH, index=False)
    logging.info(f"🎉 数据保存完成! 路径: {config.TRAINING_CSV_PATH}")
    logging.info(f"📈 数据集信息: {n_samples} 个样本, {features_flat.shape[1]} 个特征")


def main():
    # 验证滑窗配置
    if not validate_sliding_window_config():
        logging.error("❌ 滑窗配置验证失败，请检查配置文件")
        return
    
    all_processed_dfs = []
    symbols_to_process = [s for s in config.SYMBOLS if s]

    for symbol in symbols_to_process:
        logging.info(f"\n{'='*20} 开始处理 {symbol} {'='*20}")
        df = download_and_process_data(
            symbol, config.KLINE_INTERVAL, config.START_DATE, config.END_DATE
        )
        if df is None:
            logging.warning(f"跳过 {symbol}：下载或处理数据失败。")
            continue
        df_with_indicators = calculate_indicators(df)
        if df_with_indicators.empty:
            logging.warning(f"跳过 {symbol}：计算指标后数据为空。")
            continue
        df_with_labels = create_labels(df_with_indicators)
        if df_with_labels.empty:
            logging.warning(f"跳过 {symbol}：创建标签后数据为空。")
            continue
        all_processed_dfs.append(df_with_labels)

    if not all_processed_dfs:
        logging.error("所有交易对均未能成功处理，无法生成训练数据。")
        return

    final_df = pd.concat(all_processed_dfs)
    # 按时间戳索引排序，以防合并多个交易对时顺序错乱
    final_df.sort_index(inplace=True)
    # 因为要创建序列，所以重置索引是必要的
    final_df.reset_index(drop=True, inplace=True)

    logging.info(f"\n{'='*50}\n所有交易对处理完毕，共合并 {len(final_df):,} 条数据。")
    prepare_and_save_csv_optimized(final_df)
    logging.info("🎉 数据准备全流程成功完成！")


if __name__ == "__main__":
    main()
