import torch
import torch.nn as nn

class MultimodalModulator(nn.Module):
    def __init__(self, text_dim, visual_dim, hidden_dim):
        super().__init__()
        self.text_norm = nn.LayerNorm(text_dim)  # 文本特征归一化
        self.visual_norm = nn.BatchNorm2d(visual_dim)  # 视觉特征归一化
        # 文本分支（1D处理）
        self.text_CA = ChannelAttention1D(text_dim)  # 文本通道注意力
        self.text_SA = SequenceAttention(text_dim)  # 文本序列注意力

        # 视觉分支（2D处理）
        self.visual_CA = ChannelAttention2D(visual_dim)  # 视觉通道注意力
        self.visual_SA = SpatialAttention(visual_dim)  # 视觉空间注意力

        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.visual_proj = nn.Linear(visual_dim, hidden_dim)

        # 跨模态融合
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads=8)
        self.fusion_conv = nn.Conv1d(text_dim + visual_dim, hidden_dim, kernel_size=1)

    def forward(self, text_feat, visual_feat):
        text_feat = self.text_norm(text_feat)
        visual_feat = self.visual_norm(visual_feat)
        # 文本模态处理 (B, L_text, C_text)
        text_ca = self.text_CA(text_feat.permute(0, 2, 1)).permute(0, 2, 1)
        text_sa = self.text_SA(text_feat)
        text_out = text_ca + text_sa  # 残差连接
        text_out = self.text_proj(text_out)

        # 视觉模态处理 (B, C_visual, H, W)
        visual_ca = self.visual_CA(visual_feat)
        visual_sa = self.visual_SA(visual_feat)
        visual_out = visual_ca + visual_sa

        # 视觉特征展平为序列 (B, H*W, C_visual)
        B, C, H, W = visual_out.shape
        visual_flat = visual_out.view(B, C, -1).permute(0, 2, 1)
        visual_flat = self.visual_proj(visual_flat)
        # 跨模态注意力融合
        cross_out, _ = self.cross_attn(
            query = text_out.permute(1,0,2),
            key = visual_flat.permute(1,0,2),
            value = visual_flat.permute(1,0,2)
        )
        cross_out = cross_out.permute(1,0,2)

        # 拼接文本和视觉特征
        fused = torch.cat([text_out, cross_out], dim=-1)  # (B, L_text, C_text + C_visual)
        fused = self.fusion_conv(fused.permute(0, 2, 1)).permute(0, 2, 1)

        return fused  # (B, L_text, hidden_dim)


class SequenceAttention(nn.Module):
    """文本序列注意力"""
    def __init__(self, text_dim):
        super().__init__()
        self.query = nn.Linear(text_dim, text_dim)
        self.key = nn.Linear(text_dim, text_dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        # x: (B, L_text, C)
        q = self.query(x)  # (B, L, C)
        k = self.key(x)  # (B, L, C)

        # 计算注意力权重
        attn_weights = self.softmax(torch.bmm(q, k.transpose(1, 2)))  # (B, L, L)

        # 加权求和（这里简化处理，实际可扩展为多头）
        return torch.bmm(attn_weights, x)  # (B, L, C)

class ChannelAttention1D(nn.Module):
    """文本通道注意力（1D）"""
    def __init__(self, channel):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // 16),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(channel // 16, channel),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.shape
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y

class SpatialAttention(nn.Module):
    """视觉空间注意力（2D）"""
    def __init__(self, channel):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        feat = torch.cat([avg_out, max_out], dim=1)
        attn = self.sigmoid(self.conv(feat))
        return x * attn

class ChannelAttention2D(nn.Module):
    """视觉通道注意力"""
    def __init__(self, visual_dim):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(visual_dim, visual_dim // 16, 1, bias=False),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Conv2d(visual_dim // 16, visual_dim, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (B, C, H, W)
        avg_out = self.fc(self.avg_pool(x))  # (B, C, 1, 1)
        max_out = self.fc(self.max_pool(x))  # (B, C, 1, 1)
        channel_weights = self.sigmoid(avg_out + max_out)
        return x * channel_weights  # (B, C, H, W)

class DynamicFusion(nn.Module):
    """动态权重融合"""
    def __init__(self, text_dim, visual_dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(text_dim + visual_dim, 64),  # 增加中间层
            nn.ReLU(),
            nn.Dropout(0.1),  # 新增Dropout
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, text_feat, visual_feat):
        # 视觉特征对齐文本序列长度
        visual_feat = visual_feat.expand(-1, text_feat.size(1), -1)

        # 计算门控权重
        combined = torch.cat([text_feat, visual_feat], dim=-1)
        gate = self.gate(combined)

        # 加权融合
        return gate * text_feat + (1 - gate) * visual_feat

class CMSA(nn.Module):
    def __init__(self, text_dim, visual_dim, hidden_dim):
        super().__init__()
        # 文本分支
        self.text_attention = nn.MultiheadAttention(text_dim, num_heads=8, dropout=0.1)

        # 视觉分支
        self.visual_conv = nn.Sequential(nn.Conv2d(visual_dim, hidden_dim, kernel_size=3, padding=1))

        # 多模态调制器
        self.modulator = MultimodalModulator(text_dim, hidden_dim, hidden_dim)

        # 动态融合
        self.fusion = DynamicFusion(hidden_dim, hidden_dim)


    def forward(self, text_feat, visual_feat):
        # 文本自注意力
        text_out, _ = self.text_attention(text_feat, text_feat, text_feat)

        # visual_out = self.visual_conv(visual_feat)

        # 多模态融合
        fused = self.modulator(text_feat, visual_feat)

        # 动态加权输出
        output = self.fusion(text_out, fused)

        return output.mean(dim=1)

