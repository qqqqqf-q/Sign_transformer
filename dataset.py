# sign_transformer/dataset.py
import torch
from torch.utils.data import Dataset
import numpy as np

class MarketDataset(Dataset):
    """
    自定义数据集，支持传入scaler进行动态标准化。
    """
    def __init__(self, features, labels, sequence_length, num_features, scaler=None):
        self.features_flat = features
        self.labels = labels
        self.sequence_length = sequence_length
        self.num_features = num_features
        self.scaler = scaler

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        features_flat_row = self.features_flat[idx]
        label = self.labels[idx]
        
        # 获取特征总数
        actual_size = features_flat_row.size
        
        # 尝试使用传入的参数重塑数据
        try:
            features_2d = features_flat_row.reshape(self.sequence_length, self.num_features)
        except ValueError:
            # 如果重塑失败，尝试找到合适的形状
            # 检查一些常见的序列长度
            for seq_len in [60, 32, 50, 40, 80]:
                if actual_size % seq_len == 0:
                    num_feat = actual_size // seq_len
                    features_2d = features_flat_row.reshape(seq_len, num_feat)
                    break
            else:
                # 如果没有找到能整除的序列长度，使用默认值并填充
                seq_len = self.sequence_length
                num_feat = actual_size // seq_len
                if actual_size % seq_len != 0:
                    import numpy as np
                    num_feat = actual_size // seq_len + 1
                    expected_size = seq_len * num_feat
                    # 填充
                    padding = np.zeros(expected_size - actual_size)
                    features_flat_row = np.concatenate([features_flat_row, padding])
                
                features_2d = features_flat_row.reshape(seq_len, num_feat)
        
        if self.scaler:
            try:
                # 首先处理无穷大值和过大的值
                import numpy as np
                
                # 检查并替换无穷大值和NaN值
                features_2d = np.nan_to_num(features_2d, nan=0.0, posinf=1.0, neginf=-1.0)
                
                # 限制极端值，防止数值过大
                max_value = 1e6  # 设置一个合理的最大值
                features_2d = np.clip(features_2d, -max_value, max_value)
                
                # 检查特征数量是否匹配
                scaler_n_features = self.scaler.n_features_in_
                features_n_features = features_2d.shape[1]
                
                if scaler_n_features != features_n_features:
                    # 如果特征数量不匹配，进行调整
                    if features_n_features > scaler_n_features:
                        # 如果特征太多，只使用scaler期望的特征数
                        features_2d = features_2d[:, :scaler_n_features]
                    else:
                        # 如果特征太少，填充零
                        padding = np.zeros((features_2d.shape[0], scaler_n_features - features_n_features))
                        features_2d = np.hstack((features_2d, padding))
                
                # 应用scaler转换
                features_2d = self.scaler.transform(features_2d)
                
                # 再次检查并处理转换后可能出现的无穷大值和NaN值
                features_2d = np.nan_to_num(features_2d, nan=0.0, posinf=1.0, neginf=-1.0)
                features_2d = np.clip(features_2d, -max_value, max_value)
                
            except Exception as e:
                # 如果转换失败，跳过scaler并进行手动标准化
                import numpy as np
                print(f"Scaler转换失败: {e}，使用简单标准化")
                
                # 确保数据是浮点型
                features_2d = features_2d.astype(np.float32)
                
                # 处理无穷大值和NaN值
                features_2d = np.nan_to_num(features_2d, nan=0.0, posinf=1.0, neginf=-1.0)
                
                # 简单的标准化：减去均值，除以标准差
                # 对每个特征列单独计算
                for col in range(features_2d.shape[1]):
                    col_data = features_2d[:, col]
                    col_mean = np.mean(col_data)
                    col_std = np.std(col_data)
                    # 避免除以零
                    if col_std > 1e-10:
                        features_2d[:, col] = (col_data - col_mean) / col_std
                    else:
                        features_2d[:, col] = 0.0
                
                # 限制极端值
                features_2d = np.clip(features_2d, -5.0, 5.0)
        
        features_tensor = torch.tensor(features_2d, dtype=torch.float32)
        label_tensor = torch.tensor(label, dtype=torch.long)
        
        return features_tensor, label_tensor