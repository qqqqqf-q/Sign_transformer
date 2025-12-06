# sign_transformer/model.py (V3 - CNN + Transformer)
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# 配置将通过参数传递，避免模块级别的重复初始化

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)

class MarketTransformer(nn.Module):
    """
    Transformer模型 (V3 - CNN特征提取 + Transformer)
    """
    def __init__(self, num_features: int, d_model: int, nhead: int, d_hid: int,
                 nlayers: int, num_classes: int, cnn_out_channels: int = 64, dropout: float = 0.5):
        super().__init__()
        self.model_type = 'Transformer'
        self.d_model = d_model
        
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(
                in_channels=num_features, 
                out_channels=cnn_out_channels, 
                kernel_size=3, 
                padding=1
            ),
            nn.BatchNorm1d(cnn_out_channels),
            nn.GELU(),
            nn.Conv1d(
                in_channels=cnn_out_channels,
                out_channels=d_model,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm1d(d_model),
            nn.GELU()
        )
        
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        
        encoder_layers = nn.TransformerEncoderLayer(
            d_model, nhead, d_hid, dropout, 
            activation=F.gelu,
            batch_first=False
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, nlayers)
        
        self.final_norm = nn.LayerNorm(d_model)
        self.output_linear = nn.Linear(d_model, num_classes)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        # src: [batch_size, seq_len, num_features]
        src = src.permute(0, 2, 1) # -> [batch_size, num_features, seq_len]
        src = self.feature_extractor(src) # -> [batch_size, d_model, seq_len]
        src = src.permute(2, 0, 1) # -> [seq_len, batch_size, d_model]

        src = self.pos_encoder(src)
        output = self.transformer_encoder(src)
        output = output[-1, :, :] # -> [batch_size, d_model]
        
        output = self.final_norm(output)
        output = self.output_linear(output) # -> [batch_size, num_classes]
        
        return output