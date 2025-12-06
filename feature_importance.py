"""使用树模型计算特征重要性并排序"""

import pandas as pd

try:
    from lightgbm import LGBMClassifier
    _LIGHTGBM_AVAILABLE = True
except ImportError:  # pragma: no cover - lightgbm may not be installed
    _LIGHTGBM_AVAILABLE = False

try:
    from xgboost import XGBClassifier
    _XGBOOST_AVAILABLE = True
except ImportError:  # pragma: no cover - xgboost may not be installed
    _XGBOOST_AVAILABLE = False

import config


def create_feature_name_mapping():
    """创建特征名称映射，将数字索引转换为有意义的特征名称"""
    # 基础特征列
    base_features = ["open", "high", "low", "close", "volume"]
    
    # 技术指标特征列
    indicator_features = [
        "RSI_14", "MACD_12_26_9", "MACDh_12_26_9", "MACDs_12_26_9",
        "MFI_14", "OBV", "ADX_14", "DMP_14", "DMN_14", "WILLR_14",
        "DCL_20_20", "DCM_20_20", "DCU_20_20", "CHOP_14_1_100",
        "STOCHk_14_3_3", "STOCHd_14_3_3", "MOM_10", "ATRr_14",
        "CCI_14_0.015", "EMA_10", "BBL_5_2.0", "BBM_5_2.0",
        "BBU_5_2.0", "BBB_5_2.0", "upper_band", "lower_band",
        "fib_retracement"
    ]
    
    # 合并所有特征
    all_features = base_features + indicator_features
    num_features = len(all_features)
    sequence_length = config.SEQUENCE_LENGTH
    
    # 创建映射字典
    feature_mapping = {}
    for i in range(sequence_length * num_features):
        time_step = i // num_features
        feature_idx = i % num_features
        feature_name = all_features[feature_idx]
        feature_mapping[str(i)] = f"t{time_step:02d}_{feature_name}"
    
    return feature_mapping


def rank_features(csv_path: str | None = None) -> pd.DataFrame:
    """读取训练数据, 使用树模型计算特征重要性并返回排序后的DataFrame"""
    if not csv_path:
        csv_path = config.TRAINING_CSV_PATH

    df = pd.read_csv(csv_path)
    if "label" not in df.columns:
        raise ValueError("数据集中缺少 'label' 列")

    X = df.drop("label", axis=1)
    y = df["label"]

    # 创建特征名称映射
    feature_mapping = create_feature_name_mapping()
    
    # 重命名特征列
    X_renamed = X.copy()
    for col in X.columns:
        if col in feature_mapping:
            X_renamed = X_renamed.rename(columns={col: feature_mapping[col]})

    if _LIGHTGBM_AVAILABLE:
        model = LGBMClassifier(n_estimators=200, random_state=42)
        model.fit(X_renamed, y)
        importances = model.feature_importances_
        importance_df = pd.DataFrame({"feature": X_renamed.columns, "importance": importances})
    elif _XGBOOST_AVAILABLE:
        num_class = len(set(y))
        model = XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            objective="multi:softprob" if num_class > 2 else "binary:logistic",
            num_class=num_class if num_class > 2 else None,
            eval_metric="mlogloss" if num_class > 2 else "logloss",
            tree_method="hist",
            random_state=42,
        )
        model.fit(X_renamed, y)
        booster = model.get_booster()
        score = booster.get_score(importance_type="gain")
        importance_df = (
            pd.DataFrame(list(score.items()), columns=["feature", "importance"])
            .reindex(X_renamed.columns, level=0)
            .fillna(0)
        )
    else:
        raise ImportError("lightgbm 和 xgboost 均未安装")

    importance_df.sort_values(by="importance", ascending=False, inplace=True)
    importance_df.reset_index(drop=True, inplace=True)
    return importance_df


def main() -> None:
    """运行特征重要性计算并打印结果"""
    df = rank_features()
    print("\n特征重要性排序:")
    print("=" * 80)
    print(f"{'排名':<4} {'特征名称':<50} {'重要性':<10}")
    print("=" * 80)
    
    for i, row in df.iterrows():
        feature_name = row['feature']
        importance = row['importance']
        
        # 解析特征名称，提取时间步和特征类型
        if feature_name.startswith('t'):
            try:
                parts = feature_name.split('_', 1)
                time_step = parts[0]
                feature_type = parts[1] if len(parts) > 1 else feature_name
                print(f"{i+1:3d}. {time_step:>4}_{feature_type:<45} {importance:>8.2f}")
            except:
                print(f"{i+1:3d}. {feature_name:<50} {importance:>8.2f}")
        else:
            print(f"{i+1:3d}. {feature_name:<50} {importance:>8.2f}")
    
    print("=" * 80)
    print(f"\n总计分析了 {len(df)} 个特征")
    
    # 显示最重要的特征类型统计
    print("\n最重要的特征类型统计 (按重要性分数):")
    feature_types = {}
    
    # 按重要性分数统计特征类型
    for _, row in df.iterrows():
        feature_name = row['feature']
        importance = row['importance']
        
        if feature_name.startswith('t'):
            try:
                feature_type = feature_name.split('_', 1)[1]
                if feature_type not in feature_types:
                    feature_types[feature_type] = {'total_importance': 0, 'count': 0, 'avg_importance': 0}
                feature_types[feature_type]['total_importance'] += importance
                feature_types[feature_type]['count'] += 1
            except:
                pass
    
    # 计算平均重要性并排序
    for feature_type in feature_types:
        feature_types[feature_type]['avg_importance'] = (
            feature_types[feature_type]['total_importance'] / feature_types[feature_type]['count']
        )
    
    # 按平均重要性排序
    sorted_features = sorted(
        feature_types.items(), 
        key=lambda x: x[1]['avg_importance'], 
        reverse=True
    )
    
    print(f"{'特征类型':<20} {'平均重要性':<12} {'总重要性':<12} {'出现次数':<8}")
    print("-" * 60)
    
    for feature_type, stats in sorted_features:
        print(f"{feature_type:<20} {stats['avg_importance']:<12.2f} {stats['total_importance']:<12.2f} {stats['count']:<8}")
    
    # 显示前10个最重要的特征类型
    print(f"\n前10个最重要的特征类型:")
    for i, (feature_type, stats) in enumerate(sorted_features[:10], 1):
        print(f"{i:2d}. {feature_type:<20} (平均重要性: {stats['avg_importance']:.2f})")


if __name__ == "__main__":
    main()