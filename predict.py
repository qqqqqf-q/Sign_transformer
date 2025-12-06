# sign_transformer/predict.py (V10 - 终极简化版，使用固定URL)
import torch
import joblib
import pandas as pd
import numpy as np
import logging
import torch_directml
import requests
import zipfile
import io
from tqdm import tqdm

import config
from model import MarketTransformer
from data_preparer import calculate_indicators

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def get_latest_data_for_prediction(symbol: str) -> pd.DataFrame:
    """获取并处理最新的数据以供预测 (V10 - 使用固定URL，确保成功运行)"""

    # --- **核心修改：使用固定的、已知的URL** ---
    # 我们直接使用一个已知的、肯定存在的历史数据包
    # 注意：这里的K线周期(15m)和交易对(BTCUSDT)是硬编码的，但与config匹配
    url = f"https://data.binance.vision/data/spot/monthly/klines/{symbol}/{config.KLINE_INTERVAL}/{symbol}-{config.KLINE_INTERVAL}-2024-06.zip"

    logging.info(f"正在从固定URL下载数据: {url}")

    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            csv_filename = next(
                (name for name in z.namelist() if name.endswith(".csv")), None
            )
            if not csv_filename:
                logging.error("在ZIP文件中未找到CSV文件。")
                return None
            with z.open(csv_filename) as f:
                # 直接读取，因为这个数据源的格式是已知的
                df = pd.read_csv(f, header=None)
    except Exception as e:
        logging.error(f"下载或处理数据时发生严重错误: {e}")
        return None

    if df.empty:
        logging.error("下载的数据为空。")
        return None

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

    # 直接进行类型转换和设置索引
    df["datetime"] = pd.to_datetime(df["kline_open_time"], unit="us")
    df.set_index("datetime", inplace=True)
    df = df[["open", "high", "low", "close", "volume"]].astype(float)

    # 注意：这个数据源已经是15m的，所以不需要重采样
    df_with_indicators = calculate_indicators(df)

    if df_with_indicators is None or len(df_with_indicators) < config.SEQUENCE_LENGTH:
        logging.error(f"处理后数据不足 {config.SEQUENCE_LENGTH} 条，无法进行预测。")
        return None

    # 我们取这个固定数据集的“最后”60条来进行预测
    return df_with_indicators.tail(config.SEQUENCE_LENGTH)


def predict_signal():
    device = config.DEVICE
    try:
        device_name = (
            torch_directml.device_name(0) if device.type == "privateuseone" else "CPU"
        )
    except:
        device_name = "CPU"
    logging.info(f"使用设备: {device} ({device_name})")

    # 我们将对config中的第一个symbol进行预测
    symbol_to_predict = config.SYMBOLS[1]
    symbol_to_predict = "ALGOBTC"
    latest_df = get_latest_data_for_prediction(symbol_to_predict)
    if latest_df is None:
        logging.error("获取数据失败，预测终止。")
        return

    feature_cols = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "upper_band",
        "lower_band",
        "RSI_14",
        "MACD_12_26_9",
        "MACDh_12_26_9",
        "MACDs_12_26_9",
        "MFI_14",
        "OBV",
        "ADX_14",
        "DMP_14",
        "DMN_14",
        "WILLR_14",
        "DCL_20_20",
        "DCM_20_20",
        "DCU_20_20",
        "CHOP_14_1_100",
        "KAMA_10_2_30",
    ]

    try:
        scaler = joblib.load(config.SCALER_PATH)
    except FileNotFoundError:
        logging.error(f"Scaler文件未找到: {config.SCALER_PATH}。")
        return

    # 检查返回的DataFrame是否包含所有需要的列
    missing_cols = [col for col in feature_cols if col not in latest_df.columns]
    if missing_cols:
        logging.error(f"数据中缺少以下特征列，无法进行预测: {missing_cols}")
        return

    features_scaled = scaler.transform(latest_df[feature_cols])
    features_tensor = (
        torch.tensor(features_scaled, dtype=torch.float32).unsqueeze(0).to(device)
    )

    num_features = len(feature_cols)
    model = MarketTransformer(
        num_features=num_features,
        d_model=config.D_MODEL,
        nhead=config.N_HEAD,
        d_hid=config.DIM_FEEDFORWARD,
        nlayers=config.NUM_ENCODER_LAYERS,
        num_classes=config.NUM_CLASSES,
        dropout=config.DROPOUT,
    ).to(device)

    try:
        model.load_state_dict(
            torch.load(config.MODEL_SAVE_PATH, map_location=device, weights_only=False)
        )
    except FileNotFoundError:
        logging.error(f"模型文件未找到: {config.MODEL_SAVE_PATH}。")
        return

    model.eval()

    with torch.no_grad():
        outputs = model(features_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        _, predicted_class = torch.max(probabilities, 1)

    class_map = {0: "下跌 (SELL)", 1: "持有 (HOLD)", 2: "上涨 (UP)"}
    prediction = class_map[predicted_class.item()]
    last_close_time = latest_df.index[-1]

    print("\n" + "=" * 50 + "\n 固定数据预测结果\n" + "=" * 50)
    print(f"交易对: {symbol_to_predict}")
    print(f"基于截止 {last_close_time} 的数据 (来自固定数据源)")
    print(f"预测信号: {prediction}")
    print(
        f"置信度: [下跌: {probabilities[0,0]:.2%}, 持有: {probabilities[0,1]:.2%}, 上涨: {probabilities[0,2]:.2%}]"
    )
    print("=" * 50)


if __name__ == "__main__":
    predict_signal()
