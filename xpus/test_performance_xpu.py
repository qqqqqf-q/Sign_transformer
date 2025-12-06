import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import torchvision.models as models
import torchvision.transforms as transforms
from collections import defaultdict
import psutil
import gc
from typing import Dict, List, Tuple
import math

# XPU环境设置
os.environ["XPU_ENABLE_KINETO"] = "1"

# 导入XPU配置
from config.config_selector import load_optimal_config

class ViTTransformer(nn.Module):
    """Vision Transformer实现"""
    def __init__(self, img_size=224, patch_size=16, in_channels=3, num_classes=1000, 
                 embed_dim=768, num_heads=12, num_layers=12, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        
        # Patch embedding
        self.patch_embed = nn.Conv2d(in_channels, embed_dim, 
                                   kernel_size=patch_size, stride=patch_size)
        
        # Position embedding
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches + 1, embed_dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Classification head
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        B = x.shape[0]
        
        # Patch embedding: (B, C, H, W) -> (B, embed_dim, H/patch_size, W/patch_size)
        x = self.patch_embed(x)  # (B, embed_dim, 14, 14)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        
        # Add class token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)  # (B, num_patches+1, embed_dim)
        
        # Add position embedding
        x = x + self.pos_embed
        x = self.dropout(x)
        
        # Transformer layers
        x = self.transformer(x)
        
        # Classification
        x = self.norm(x)
        cls_token_final = x[:, 0]  # Take class token
        return self.head(cls_token_final)

class PerformanceProfiler:
    """性能分析器"""
    def __init__(self, device):
        self.device = device
        self.results = defaultdict(list)
        self.memory_stats = defaultdict(list)
        
    def measure_model_performance(self, model, data_loader, model_name: str, 
                                num_warmup: int = 5, num_test: int = 20) -> Dict:
        """测量模型性能"""
        model.eval()
        results = {
            'model_name': model_name,
            'batch_times': [],
            'throughput': [],
            'memory_usage': [],
            'device': str(self.device)
        }
        
        print(f"\n测试 {model_name} 性能...")
        print(f"预热阶段: {num_warmup} 次迭代")
        
        # 预热阶段
        for i, (data, _) in enumerate(data_loader):
            if i >= num_warmup:
                break
            data = data.to(self.device, non_blocking=True)
            
            with torch.no_grad():
                _ = model(data)
            
            if self.device.type == 'xpu':
                torch.xpu.synchronize()
            else:
                torch.cuda.synchronize() if torch.cuda.is_available() else None
        
        print(f"性能测试阶段: {num_test} 次迭代")
        
        # 性能测试阶段
        for i, (data, _) in enumerate(data_loader):
            if i >= num_test:
                break
                
            data = data.to(self.device, non_blocking=True)
            batch_size = data.size(0)
            
            # 记录内存使用
            if self.device.type == 'xpu':
                memory_used = torch.xpu.memory_allocated() / 1024**2  # MB
            elif self.device.type == 'cuda':
                memory_used = torch.cuda.memory_allocated() / 1024**2  # MB
            else:
                memory_used = psutil.Process().memory_info().rss / 1024**2  # MB
            
            # 计时推理
            start_time = time.perf_counter()
            
            with torch.no_grad():
                outputs = model(data)
            
            if self.device.type == 'xpu':
                torch.xpu.synchronize()
            else:
                torch.cuda.synchronize() if torch.cuda.is_available() else None
                
            end_time = time.perf_counter()
            
            batch_time = end_time - start_time
            throughput = batch_size / batch_time  # samples/sec
            
            results['batch_times'].append(batch_time * 1000)  # ms
            results['throughput'].append(throughput)
            results['memory_usage'].append(memory_used)
            
            if (i + 1) % 5 == 0:
                print(f"  迭代 {i+1}/{num_test}: "
                      f"{batch_time*1000:.2f}ms, "
                      f"{throughput:.1f} samples/sec")
        
        # 统计结果
        results['avg_batch_time'] = sum(results['batch_times']) / len(results['batch_times'])
        results['avg_throughput'] = sum(results['throughput']) / len(results['throughput'])
        results['max_memory'] = max(results['memory_usage'])
        results['min_batch_time'] = min(results['batch_times'])
        results['max_batch_time'] = max(results['batch_times'])
        
        return results

def create_synthetic_dataset(batch_size: int = 32, num_batches: int = 50, 
                           img_size: int = 224) -> DataLoader:
    """创建合成数据集用于性能测试"""
    # 生成随机图像数据
    num_samples = batch_size * num_batches
    images = torch.randn(num_samples, 3, img_size, img_size)
    labels = torch.randint(0, 1000, (num_samples,))
    
    dataset = TensorDataset(images, labels)
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=0,  # XPU测试时避免多进程问题
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return dataloader

def test_resnet50(device, batch_size: int = 32):
    """测试ResNet50性能"""
    print(f"\n{'='*60}")
    print("ResNet50 性能测试")
    print(f"{'='*60}")
    
    # 创建ResNet50模型
    model = models.resnet50(weights=None)  # 不加载预训练权重以加快初始化
    model.to(device)
    model.eval()
    
    # 创建测试数据
    data_loader = create_synthetic_dataset(batch_size=batch_size, num_batches=30)
    
    # 性能测试
    profiler = PerformanceProfiler(device)
    results = profiler.measure_model_performance(
        model, data_loader, "ResNet50", 
        num_warmup=5, num_test=25
    )
    
    return results

def test_vit_transformer(device, batch_size: int = 32):
    """测试ViT Transformer性能"""
    print(f"\n{'='*60}")
    print("Vision Transformer (ViT) 性能测试")
    print(f"{'='*60}")
    
    # 创建ViT模型 (较小配置适合测试)
    model = ViTTransformer(
        img_size=224,
        patch_size=16, 
        embed_dim=384,     # 较小的embedding维度
        num_heads=6,       # 较少的attention头
        num_layers=6,      # 较少的transformer层
        num_classes=1000,
        dropout=0.1
    )
    model.to(device)
    model.eval()
    
    # 创建测试数据
    data_loader = create_synthetic_dataset(batch_size=batch_size, num_batches=30)
    
    # 性能测试
    profiler = PerformanceProfiler(device)
    results = profiler.measure_model_performance(
        model, data_loader, "ViT-Small", 
        num_warmup=5, num_test=25
    )
    
    return results

def print_performance_summary(results_list: List[Dict]):
    """打印性能总结"""
    print(f"\n{'='*80}")
    print("性能测试总结")
    print(f"{'='*80}")
    
    for results in results_list:
        print(f"\n模型: {results['model_name']}")
        print(f"设备: {results['device']}")
        print(f"平均批次处理时间: {results['avg_batch_time']:.2f} ms")
        print(f"平均吞吐量: {results['avg_throughput']:.1f} samples/sec")
        print(f"最大内存使用: {results['max_memory']:.1f} MB")
        print(f"最快批次时间: {results['min_batch_time']:.2f} ms")
        print(f"最慢批次时间: {results['max_batch_time']:.2f} ms")
        print(f"时间标准差: {(max(results['batch_times']) - min(results['batch_times'])):.2f} ms")

def cleanup_memory(device):
    """清理内存"""
    gc.collect()
    if device.type == 'xpu':
        torch.xpu.empty_cache()
    elif device.type == 'cuda':
        torch.cuda.empty_cache()

def run_performance_tests():
    """运行完整性能测试"""
    print("Intel XPU 深度学习模型性能测试")
    print("测试模型: ResNet50, Vision Transformer (ViT)")
    print("注意: 此测试不使用IPEX，仅使用原生PyTorch XPU支持")
    
    # 加载XPU配置
    try:
        config, config_type = load_optimal_config('xpu')
        device = config.DEVICE
        print(f"\n使用配置: {config_type}")
        print(f"目标设备: {device}")
        
        if device.type != 'xpu':
            print("警告: 未检测到XPU设备，请检查Intel GPU驱动和PyTorch XPU支持")
            print("安装命令: pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/xpu")
            return
            
    except Exception as e:
        print(f"配置加载失败: {e}")
        print("回退到CPU测试...")
        device = torch.device('cpu')
    
    # 获取设备信息
    if device.type == 'xpu':
        print(f"\nXPU设备信息:")
        print(f"设备名称: {torch.xpu.get_device_name(0)}")
        print(f"设备数量: {torch.xpu.device_count()}")
        props = torch.xpu.get_device_properties(0)
        print(f"总显存: {props.total_memory / 1024**3:.1f} GB")
        print(f"最大工作组大小: {props.max_work_group_size}")
    
    # 测试不同批次大小
    batch_sizes = [16, 32]  # 适合测试的批次大小
    if device.type == 'xpu':
        # 根据显存调整批次大小
        props = torch.xpu.get_device_properties(0)
        memory_gb = props.total_memory / 1024**3
        if memory_gb >= 8:
            batch_sizes.append(64)
    
    all_results = []
    
    for batch_size in batch_sizes:
        print(f"\n{'='*80}")
        print(f"批次大小: {batch_size}")
        print(f"{'='*80}")
        
        # 测试ResNet50
        try:
            cleanup_memory(device)
            resnet_results = test_resnet50(device, batch_size)
            resnet_results['batch_size'] = batch_size
            all_results.append(resnet_results)
        except Exception as e:
            print(f"ResNet50测试失败: {e}")
        
        # 测试ViT Transformer  
        try:
            cleanup_memory(device)
            vit_results = test_vit_transformer(device, batch_size)
            vit_results['batch_size'] = batch_size
            all_results.append(vit_results)
        except Exception as e:
            print(f"ViT Transformer测试失败: {e}")
    
    # 打印总结
    print_performance_summary(all_results)
    
    # 保存结果到文件
    try:
        import json
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"xpu_performance_results_{timestamp}.json"
        
        # 转换结果为可序列化格式
        serializable_results = []
        for result in all_results:
            serializable_result = {}
            for key, value in result.items():
                if isinstance(value, list):
                    serializable_result[key] = value
                else:
                    serializable_result[key] = str(value) if not isinstance(value, (int, float)) else value
            serializable_results.append(serializable_result)
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)
        
        print(f"\n性能测试结果已保存到: {filename}")
        
    except Exception as e:
        print(f"保存结果失败: {e}")

if __name__ == "__main__":
    run_performance_tests()