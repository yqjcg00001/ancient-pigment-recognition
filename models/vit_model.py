"""
ViT 模型模块
基于论文第 4 章：基于图谱融合的深度学习模型
包含：空间 - 光谱注意力机制、ViT 模型实现
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple


  class SpatialSpectralAttention(nn.Module):
    """
    空间 - 光谱注意力机制
    论文第 4.1 节：空间 - 光谱注意力模块
    """
    
    def __init__(self, in_channels: int, reduction_ratio: int = 8):
        """
        初始化空间 - 光谱注意力模块
        
        Args:
            in_channels: 输入通道数
            reduction_ratio: 通道缩减比例
        """
    super(SpatialSpectralAttention, self).__init__()
        
        self.in_channels = in_channels
        self.reduced_channels = in_channels // reduction_ratio
        
        # 空间注意力分支
    self.spatial_conv = nn.Sequential(
      nn.Conv2d(in_channels, self.reduced_channels, kernel_size=1),
      nn.BatchNorm2d(self.reduced_channels),
      nn.ReLU(inplace=True),
      nn.Conv2d(self.reduced_channels, in_channels, kernel_size=1),
      nn.Sigmoid()
    )
        
        # 光谱注意力分支
    self.spectral_fc = nn.Sequential(
      nn.Linear(in_channels, self.reduced_channels),
      nn.ReLU(inplace=True),
      nn.Linear(self.reduced_channels, in_channels),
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
        batch_size, channels, height, width = x.shape
        
        # 空间注意力
    spatial_weight = self.spatial_conv(x)
        x_spatial = x * spatial_weight
        
        # 光谱注意力（全局平均池化后通过全连接层）
    spectral_feat = F.adaptive_avg_pool2d(x_spatial, (1, 1)).squeeze(-1).squeeze(-1)
    spectral_weight = self.spectral_fc(spectral_feat)
    spectral_weight = spectral_weight.view(batch_size, channels, 1, 1)
        
        # 融合空间和光谱注意力
        x_weighted = x_spatial * spectral_weight
        
        return x_weighted


    class PatchEmbedding(nn.Module):
    """
    图像块嵌入层
    将输入图像分割为固定大小的 patch 并映射到嵌入维度
    """
    
      def __init__(self, img_size: int = 64, patch_size: int = 8, in_channels: int = 3, embed_dim: int = 768):
        """
        初始化 Patch 嵌入层
        
        Args:
            img_size: 输入图像尺寸
            patch_size: 每个 patch 的尺寸
            in_channels: 输入通道数
            embed_dim: 嵌入维度
        """
      super(PatchEmbedding, self).__init__()
        
        self.img_size = img_size
        self.patch_size = patch_size
      self.n_patches = (img_size // patch_size) ** 2
        
        self.projection = nn.Conv2d(
            in_channels, 
            embed_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
        x: 输入图像 (batch, channels, height, width)
            
        Returns:
        patch 嵌入序列 (batch, n_patches, embed_dim)
        """
        # 投影到嵌入维度
        x = self.projection(x)  # (batch, embed_dim, n_patches_h, n_patches_w)
        
        # 展平空间维度
        x = x.flatten(2)  # (batch, embed_dim, n_patches)
        
        # 转置为 (batch, n_patches, embed_dim)
        x = x.transpose(1, 2)
        
        return x


        class MultiHeadSelfAttention(nn.Module):
    """
    多头自注意力机制
    """
    
          def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.1):
        """
        初始化多头自注意力
        
        Args:
            embed_dim: 嵌入维度
            num_heads: 注意力头数
            dropout: Dropout 比例
        """
          super(MultiHeadSelfAttention, self).__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
          self.query = nn.Linear(embed_dim, embed_dim)
          self.key = nn.Linear(embed_dim, embed_dim)
          self.value = nn.Linear(embed_dim, embed_dim)
        
          self.attention_dropout = nn.Dropout(dropout)
          self.output_dropout = nn.Dropout(dropout)
        
          self.out_projection = nn.Linear(embed_dim, embed_dim)
        
          def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播
        
        Args:
          x: 输入序列 (batch, seq_len, embed_dim)
            attention_mask: 注意力掩码
            
        Returns:
          输出序列 (batch, seq_len, embed_dim)
        """
        batch_size, seq_len, embed_dim = x.shape
        
        # 计算 Q, K, V
          query = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
          key = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
          value = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 计算注意力分数
          attention_scores = torch.matmul(query, key.transpose(-2, -1)) / np.sqrt(self.head_dim)
        
        # 应用注意力掩码（如果有）
        if attention_mask is not None:
          attention_scores = attention_scores.masked_fill(attention_mask == 0, -1e9)
        
        # Softmax 和 Dropout
          attention_probs = F.softmax(attention_scores, dim=-1)
          attention_probs = self.attention_dropout(attention_probs)
        
        # 加权求和
          context = torch.matmul(attention_probs, value)  # (batch, num_heads, seq_len, head_dim)
        
        # 合并多头
          context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)
        
        # 输出投影
          output = self.out_projection(context)
          output = self.output_dropout(output)
        
        return output


          class TransformerBlock(nn.Module):
    """
    Transformer 编码器块
    """
    
            def __init__(self, embed_dim: int, num_heads: int = 8, mlp_ratio: float = 4.0, dropout: float = 0.1):
        """
        初始化 Transformer 块
        
        Args:
            embed_dim: 嵌入维度
            num_heads: 注意力头数
            mlp_ratio: MLP 隐藏层维度与 embed_dim 的比例
            dropout: Dropout 比例
        """
            super(TransformerBlock, self).__init__()
        
            self.norm1 = nn.LayerNorm(embed_dim)
            self.attention = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        
            self.norm2 = nn.LayerNorm(embed_dim)
            mlp_hidden_dim = int(embed_dim * mlp_ratio)
            self.mlp = nn.Sequential(
              nn.Linear(embed_dim, mlp_hidden_dim),
              nn.GELU(),
              nn.Dropout(dropout),
              nn.Linear(mlp_hidden_dim, embed_dim),
              nn.Dropout(dropout)
            )
        
            def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入序列 (batch, seq_len, embed_dim)
            attention_mask: 注意力掩码
            
        Returns:
            输出序列 (batch, seq_len, embed_dim)
        """
        # 多头自注意力（带残差连接）
            x = x + self.attention(self.norm1(x), attention_mask)
        
        # MLP（带残差连接）
            x = x + self.mlp(self.norm2(x))
        
        return x


            class ViTModel(nn.Module):
    """
    Vision Transformer 模型
    论文第 4.2 节：基于 ViT 的高光谱图像分类模型
    """
    
              def __init__(self, 
                 img_size: int = 64,
                 patch_size: int = 8,
                 in_channels: int = 3,
                 num_classes: int = 10,
                 embed_dim: int = 768,
                 num_heads: int = 8,
                 num_layers: int = 6,
                 mlp_ratio: float = 4.0,
                           dropout: float = 0.1):
        """
        初始化 ViT 模型
        
        Args:
            img_size: 输入图像尺寸
            patch_size: 每个 patch 的尺寸
            in_channels: 输入通道数
            num_classes: 分类类别数
            embed_dim: 嵌入维度
            num_heads: 注意力头数
            num_layers: Transformer 块数量
            mlp_ratio: MLP 隐藏层维度比例
            dropout: Dropout 比例
        """
              super(ViTModel, self).__init__()
        
        self.img_size = img_size
        self.patch_size = patch_size
        
        # Patch 嵌入
              self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
              n_patches = (img_size // patch_size) ** 2
        
        # 位置编码
                self.pos_embedding = nn.Parameter(torch.randn(1, n_patches + 1, embed_dim))
        
                # [CLS] token
                self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        
        # 空间 - 光谱注意力预处理
                self.spatial_spectral_attention = SpatialSpectralAttention(in_channels)
        
        # Transformer 编码器
                self.transformer_blocks = nn.ModuleList([
                  TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
                  for _ in range(num_layers)
                    ])
        
                    self.norm = nn.LayerNorm(embed_dim)
        
        # 分类头
                    self.classifier = nn.Sequential(
                      nn.Linear(embed_dim, embed_dim // 2),
                                nn.GELU(),
                                nn.Dropout(dropout),
                                nn.Linear(embed_dim // 2, num_classes)
                                )
        
                                self.dropout = nn.Dropout(dropout)
        
                                def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
                                x: 输入图像 (batch, channels, height, width)
            
        Returns:
                                分类 logits (batch, num_classes)
        """
                                batch_size = x.shape[0]
        
        # 应用空间 - 光谱注意力
                                x = self.spatial_spectral_attention(x)
        
        # Patch 嵌入
                                x = self.patch_embed(x)  # (batch, n_patches, embed_dim)
        
                                # 添加 [CLS] token
                                cls_tokens = self.cls_token.expand(batch_size, -1, -1)
                                x = torch.cat([cls_tokens, x], dim=1)  # (batch, n_patches+1, embed_dim)
        
        # 添加位置编码
        x = x + self.pos_embedding
                                x = self.dropout(x)
        
        # 通过 Transformer 编码器
        for block in self.transformer_blocks:
          x = block(x)
        
        # 归一化
          x = self.norm(x)
        
          # 使用 [CLS] token 进行分类
          cls_output = x[:, 0]  # (batch, embed_dim)
        
        # 分类
          logits = self.classifier(cls_output)
        
        return logits


          def create_vit_model(num_classes: int = 10, img_size: int = 64, in_channels: int = 3) -> ViTModel:
    """
    创建 ViT 模型的工厂函数
    
    Args:
        num_classes: 分类类别数
        img_size: 输入图像尺寸
        in_channels: 输入通道数
        
    Returns:
        ViTModel 实例
    """
          model = ViTModel(
        img_size=img_size,
        patch_size=8,
        in_channels=in_channels,
        num_classes=num_classes,
        embed_dim=768,
        num_heads=8,
        num_layers=6,
        mlp_ratio=4.0,
        dropout=0.1
          )
    
    return model


if __name__ == "__main__":
    # 模型测试
  print("=" * 60)
  print("ViT 模型测试")
  print("=" * 60)
    
    # 创建模型
  model = create_vit_model(num_classes=10, img_size=64, in_channels=3)
    
    # 打印模型结构
  print(f"\n模型参数量：{sum(p.numel() for p in model.parameters()):,}")
  print(f"可训练参数量：{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # 创建模拟输入
    batch_size = 4
    img_size = 64
    in_channels = 3
    
  x = torch.randn(batch_size, in_channels, img_size, img_size)
    
    # 前向传播
  model.eval()
  with torch.no_grad():
  output = model(x)
    
  print(f"\n输入形状：{x.shape}")
  print(f"输出形状：{output.shape}")
  print(f"预测类别：{output.argmax(dim=1)}")
    
  print("\nViT 模型测试完成！")














































































































































































































































































































































































































