import torch
import torch.nn as nn
import torch.nn.functional as F


class DFF(nn.Module):
    def __init__(self, hr_dim, lr_dim, compressed_dim=64):
        super().__init__()
        self.hr_dim = hr_dim
        self.lr_dim = lr_dim
        self.hr_compressor = nn.Linear(hr_dim, compressed_dim)
        self.lr_compressor = nn.Linear(lr_dim, compressed_dim)

        # 动态权重生成器
        self.weight_generator = nn.Sequential(
            nn.Linear(compressed_dim * 2, compressed_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(compressed_dim, hr_dim + lr_dim)  # 同时生成HR和LR的权重
        )

    def forward(self, hr_feat, lr_feat):
        # 压缩特征
        hr_compressed = self.hr_compressor(hr_feat)  # [B, 64]
        lr_compressed = self.lr_compressor(lr_feat)  # [B, 64]

        # 生成动态权重
        weights = self.weight_generator(torch.cat([hr_compressed, lr_compressed], dim=1))
        hr_weight = weights[:,:self.hr_dim]
        lr_weight = weights[:, self.hr_dim:]
        # print(hr_weight.shape)
        # 加权融合
        hr_enhanced = hr_feat * hr_weight.sigmoid()  # 高频增强
        lr_enhanced = lr_feat * lr_weight.sigmoid()  # 低频增强


        # 合并结果
        fused_feat = hr_enhanced + lr_enhanced
        return fused_feat


