"""
空间 - 光谱注意力机制模块
基于论文第 4.1 节：空间 - 光谱注意力模块
独立实现，可被其他模块复用
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class SpatialAttention(nn.Module):
    """
    空间注意力模块
    关注图像空间位置的重要性
    """
    
    def __init__(self, kernel_size: int = 7):
        """
        初始化空间注意力模块
        
        Args:
            kernel_size: 卷积核大小
        """
        super(SpatialAttention, self).__init__()
        
        assert kernel_size in (3, 5, 7), 'kernel size must be 3, 5 or 7'
        padding = kernel_size // 2
        
        # 使用通道维度的最大池化和平均池化来捕捉空间信息
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入特征图 (batch, channels, height, width)
            
        Returns:
            加权后的特征图
        """
        # 沿通道维度计算最大池化和平均池化
        max_out, _ = torch.max(x, dim=1, keepdim=True)  # (batch, 1, height, width)
        avg_out = torch.mean(x, dim=1, keepdim=True)    # (batch, 1, height, width)
        
        # 拼接后通过卷积层
        spatial_feat = torch.cat([max_out, avg_out], dim=1)  # (batch, 2, height, width)
        spatial_weight = self.sigmoid(self.conv(spatial_feat))
        
        # 应用空间注意力权重
        return x * spatial_weight


class SpectralAttention(nn.Module):
    """
    光谱注意力模块
    关注不同光谱波段的重要性
    """
    
    def __init__(self, in_channels: int, reduction_ratio: int = 8):
        """
        初始化光谱注意力模块
        
        Args:
            in_channels: 输入通道数（光谱波段数）
            reduction_ratio: 通道缩减比例
        """
        super(SpectralAttention, self).__init__()
        
        self.in_channels = in_channels
        self.reduced_channels = max(in_channels // reduction_ratio, 1)
        
        # 全局平均池化 + 全连接层
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(in_channels, self.reduced_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(self.reduced_channels, in_channels, bias=False),
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入特征图 (batch, channels, height, width)
            
        Returns:
            加权后的特征图
        """
        batch_size, channels, _, _ = x.shape
        
        # 全局平均池化
        spectral_feat = self.avg_pool(x).view(batch_size, channels)
        
        # 通过全连接层计算光谱权重
        spectral_weight = self.fc(spectral_feat).view(batch_size, channels, 1, 1)
        
        # 应用光谱注意力权重
        return x * spectral_weight


class SpatialSpectralAttention(nn.Module):
    """
    空间 - 光谱联合注意力模块
    论文第 4.1 节：空间 - 光谱注意力模块
    
    同时考虑空间位置和光谱波段的重要性，
    通过并行或串行方式融合两种注意力机制
    """
    
    def __init__(self, in_channels: int, 
                 reduction_ratio: int = 8,
                 spatial_kernel_size: int = 7,
                 fusion_mode: str = 'parallel'):
        """
        初始化空间 - 光谱联合注意力模块
        
        Args:
            in_channels: 输入通道数
            reduction_ratio: 光谱注意力的通道缩减比例
            spatial_kernel_size: 空间注意力的卷积核大小
            fusion_mode: 融合模式 ('parallel' 或 'sequential')
                - parallel: 并行计算空间和光谱注意力，然后相乘
                - sequential: 先应用空间注意力，再应用光谱注意力
        """
        super(SpatialSpectralAttention, self).__init__()
        
        self.fusion_mode = fusion_mode
        
        # 空间注意力分支
        self.spatial_attention = SpatialAttention(kernel_size=spatial_kernel_size)
        
        # 光谱注意力分支
        self.spectral_attention = SpectralAttention(in_channels, reduction_ratio)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入特征图 (batch, channels, height, width)
            
        Returns:
            加权后的特征图
        """
        if self.fusion_mode == 'parallel':
            # 并行模式：分别计算空间和光谱注意力，然后相乘
            spatial_weight = self.spatial_attention(x) / (x + 1e-8)
            spectral_weight = self.spectral_attention(x) / (x + 1e-8)
            
            # 融合两种注意力权重
            combined_weight = spatial_weight * spectral_weight
            return x * combined_weight
            
elif self.fusion_mode == 'sequential':
            # 串行模式：先空间后光谱
            x_spatial = self.spatial_attention(x)
            x_final = self.spectral_attention(x_spatial)
            return x_final
else:
            raise ValueError(f"Unknown fusion_mode: {self.fusion_mode}")


class EnhancedSpatialSpectralAttention(nn.Module):
    """
    增强的空间 - 光谱注意力模块
    在基础版本上添加残差连接和通道混合
    """
    
    def __init__(self, in_channels: int,
                 reduction_ratio: int = 8,
                 spatial_kernel_size: int = 7,
                 dropout: float = 0.1):
        """
        初始化增强的空间 - 光谱注意力模块
        
        Args:
            in_channels: 输入通道数
            reduction_ratio: 通道缩减比例
            spatial_kernel_size: 空间注意力卷积核大小
            dropout: Dropout 比例
        """
        super(EnhancedSpatialSpectralAttention, self).__init__()
        
        self.in_channels = in_channels
        
        # 基础空间 - 光谱注意力
        self.attention = SpatialSpectralAttention(
            in_channels, 
            reduction_ratio, 
            spatial_kernel_size,
            fusion_mode='parallel'
        )
        
        # 通道混合层
        self.channel_mix = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=1),
            nn.BatchNorm2d(in_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels)
        )
        
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入特征图 (batch, channels, height, width)
            
        Returns:
            增强后的特征图
        """
        # 残差连接
        residual = x
        
        # 应用空间 - 光谱注意力
        x = self.attention(x)
        
        # 通道混合
        x = self.channel_mix(x)
        x = self.dropout(x)
        
        # 残差连接 + ReLU
        x = self.relu(x + residual)
        
        return x


def create_attention_module(attention_type: str, 
                           in_channels: int,
                           **kwargs) -> nn.Module:
    """
    创建注意力模块的工厂函数
    
    Args:
        attention_type: 注意力类型
            - 'spatial': 仅空间注意力
            - 'spectral': 仅光谱注意力
            - 'spatial_spectral': 空间 - 光谱联合注意力
            - 'enhanced': 增强的空间 - 光谱注意力
        in_channels: 输入通道数
        **kwargs: 其他参数
        
    Returns:
        注意力模块实例
    """
    if attention_type == 'spatial':
        return SpatialAttention(**kwargs)
    elif attention_type == 'spectral':
        return SpectralAttention(in_channels, **kwargs)
    elif attention_type == 'spatial_spectral':
        return SpatialSpectralAttention(in_channels, **kwargs)
    elif attention_type == 'enhanced':
        return EnhancedSpatialSpectralAttention(in_channels, **kwargs)
    else:
        raise ValueError(f"Unknown attention_type: {attention_type}")


if __name__ == "__main__":
    # 模块测试
    print("=" * 60)
    print("空间 - 光谱注意力模块测试")
    print("=" * 60)
    
    # 创建模拟输入
    batch_size = 4
    channels = 64
    height = 32
    width = 32
    
    x = torch.randn(batch_size, channels, height, width)
    
    print(f"\n输入形状：{x.shape}")
    
    # 测试空间注意力
    print("\n1. 测试空间注意力模块...")
    spatial_attn = SpatialAttention(kernel_size=7)
    out_spatial = spatial_attn(x)
    print(f"   输出形状：{out_spatial.shape}")
    
    # 测试光谱注意力
    print("\n2. 测试光谱注意力模块...")
    spectral_attn = SpectralAttention(in_channels=channels, reduction_ratio=8)
    out_spectral = spectral_attn(x)
    print(f"   输出形状：{out_spectral.shape}")
    
    # 测试空间 - 光谱联合注意力
    print("\n3. 测试空间 - 光谱联合注意力模块（并行模式）...")
    ss_attn_parallel = SpatialSpectralAttention(
        in_channels=channels, 
        fusion_mode='parallel'
    )
    out_ss_parallel = ss_attn_parallel(x)
    print(f"   输出形状：{out_ss_parallel.shape}")
    
    print("\n4. 测试空间 - 光谱联合注意力模块（串行模式）...")
    ss_attn_sequential = SpatialSpectralAttention(
        in_channels=channels, 
        fusion_mode='sequential'
    )
    out_ss_sequential = ss_attn_sequential(x)
    print(f"   输出形状：{out_ss_sequential.shape}")
    
    # 测试增强的空间 - 光谱注意力
    print("\n5. 测试增强的空间 - 光谱注意力模块...")
    enhanced_attn = EnhancedSpatialSpectralAttention(in_channels=channels)
    out_enhanced = enhanced_attn(x)
    print(f"   输出形状：{out_enhanced.shape}")
    
    # 测试工厂函数
    print("\n6. 测试工厂函数...")
    attn_module = create_attention_module('spatial_spectral', channels)
    out_factory = attn_module(x)
    print(f"   输出形状：{out_factory.shape}")
    
    print("\n" + "=" * 60)
    print("所有注意力模块测试完成！")
    print("=" * 60)

























































































































































































































































































































