
import torch
from torch import nn
import torch.nn.functional as F  # 这就是大F的来源！
import math
class MLP(nn.Module):
    def __init__(self, in_features, hidden_features, out_features, act_layer=nn.GELU, drop=0.1):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))



class PositionAwareTextMLP(nn.Module):
    def __init__(self, dim, seg_dim=8, window_size=3):
        super().__init__()
        self.window_size = window_size  # 文本局部窗口大小
        self.mlp_c = nn.Linear(dim, dim)
        self.mlp_local = nn.Linear(dim, dim)

        # (1)使用更小的初始方差，避免大幅震荡
        # self.pos_embed = nn.Parameter(torch.randn(1, window_size, dim) * 0.02)
        # (2)
        # self.pos_embed = self.sinusoidal_init(window_size, dim)
        # (3)
        # self.pos_embed = nn.Parameter(torch.zeros(1, window_size, dim))  # 底层从零开始

        # (4)位置编码增强
        self.pos_embed = nn.Parameter(torch.randn(1, window_size, dim))

        # 动态权重
        self.reweighting = MLP(dim, dim // 4, dim * 2)

    # (2)用Transformer的正弦编码初始化，再可学习
    def sinusoidal_init(self,window_size, dim):
        position = torch.arange(window_size).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        pos_embed = torch.zeros(1, window_size, dim)
        pos_embed[0, :, 0::2] = torch.sin(position * div_term)
        pos_embed[0, :, 1::2] = torch.cos(position * div_term)
        return nn.Parameter(pos_embed)
    def forward(self, x):
        B, L, C = x.shape

        # 通道分支
        c_embed = self.mlp_c(x)

        # 局部窗口分支（类似卷积）
        padded_x = F.pad(x, (0, 0, self.window_size // 2, self.window_size // 2))  # 边缘填充
        local_embed = []
        for i in range(L):
            window = padded_x[:, i:i + self.window_size, :]  # [B, ws, C]
            window = window + self.pos_embed  # 加入位置信息
            local_embed.append(self.mlp_local(window.mean(1)))  # 窗口平均+MLP
        local_embed = torch.stack(local_embed, dim=1)  # [B, L, C]

        # 动态权重融合
        weight = self.reweighting((c_embed + local_embed).mean(1)).reshape(B, C, 2).softmax(dim=-1)
        weight = weight.permute(0 ,2 ,1)
        return c_embed * weight[:, 0:1, :] + local_embed * weight[:, 1:2, :]

