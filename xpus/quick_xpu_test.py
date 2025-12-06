import torch
import time
import torch.nn as nn
import torchvision.models as models
from test_xpu_config import get_xpu_device, VIT_CONFIG

class SimpleViT(nn.Module):
    """简化版ViT用于快速测试"""
    def __init__(self, config):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, config['embed_dim'], 
                                   kernel_size=config['patch_size'], 
                                   stride=config['patch_size'])
        
        num_patches = (config['img_size'] // config['patch_size']) ** 2
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, config['embed_dim']))
        self.cls_token = nn.Parameter(torch.randn(1, 1, config['embed_dim']))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config['embed_dim'],
            nhead=config['num_heads'],
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config['num_layers'])
        self.head = nn.Linear(config['embed_dim'], config['num_classes'])
        
    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.transformer(x)
        return self.head(x[:, 0])

def quick_perf_test(model, model_name, device, batch_size=32):
    """快速性能测试"""
    model.eval()
    
    # 生成测试数据
    test_data = torch.randn(batch_size, 3, 224, 224).to(device)
    
    print(f"测试 {model_name} (batch_size={batch_size})")
    
    # 预热
    for _ in range(3):
        with torch.no_grad():
            _ = model(test_data)
        if device.type == 'xpu':
            torch.xpu.synchronize()
    
    # 性能测试
    times = []
    for i in range(10):
        start = time.perf_counter()
        with torch.no_grad():
            output = model(test_data)
        if device.type == 'xpu':
            torch.xpu.synchronize()
        end = time.perf_counter()
        
        batch_time = (end - start) * 1000  # ms
        times.append(batch_time)
        
        if i % 3 == 0:
            throughput = batch_size / (batch_time / 1000)
            print(f"  第{i+1}次: {batch_time:.2f}ms, {throughput:.1f} samples/sec")
    
    avg_time = sum(times) / len(times)
    avg_throughput = batch_size / (avg_time / 1000)
    
    print(f"  平均: {avg_time:.2f}ms, {avg_throughput:.1f} samples/sec")
    print(f"  输出形状: {output.shape}")
    
    return avg_time, avg_throughput

def main():
    print("Intel XPU 快速性能测试")
    print("="*50)
    
    # 获取设备
    device = get_xpu_device()
    
    # 测试ResNet50
    print("\n1. ResNet50 测试:")
    try:
        resnet = models.resnet50(weights=None).to(device)
        resnet_time, resnet_throughput = quick_perf_test(resnet, "ResNet50", device)
        del resnet
        if device.type == 'xpu':
            torch.xpu.empty_cache()
    except Exception as e:
        print(f"ResNet50 测试失败: {e}")
    
    # 测试简化ViT
    print("\n2. 简化ViT 测试:")
    try:
        vit = SimpleViT(VIT_CONFIG).to(device)  
        vit_time, vit_throughput = quick_perf_test(vit, "SimpleViT", device)
        del vit
        if device.type == 'xpu':
            torch.xpu.empty_cache()
    except Exception as e:
        print(f"ViT 测试失败: {e}")
    
    print("\n测试完成!")

if __name__ == "__main__":
    main()