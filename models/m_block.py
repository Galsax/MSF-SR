import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import os

from kornia.geometry.plane import normalized


class MeanShift(nn.Conv2d):
    def __init__(
            self, rgb_range,
            rgb_mean=(0.4488, 0.4371, 0.4040), rgb_std=(1.0, 1.0, 1.0), sign=-1):
        super(MeanShift, self).__init__(3, 3, kernel_size=1)
        std = torch.Tensor(rgb_std)
        self.weight.data = torch.eye(3).view(3, 3, 1, 1) / std.view(3, 1, 1, 1)
        self.bias.data = sign * rgb_range * torch.Tensor(rgb_mean) / std
        for p in self.parameters():
            p.requires_grad = False


class LayerNorm(nn.Module):
    r""" From ConvNeXt (https://arxiv.org/pdf/2201.03545.pdf)
    """

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


class FourierUnit(nn.Module):
    def __init__(self, dim, groups=1, fft_norm='ortho'):
        super().__init__()
        self.groups = groups
        self.fft_norm = fft_norm

        self.conv_layer = nn.Conv2d(in_channels=dim * 2, out_channels=dim * 2, kernel_size=1, stride=1,
                                    padding=0, groups=self.groups, bias=False)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        batch, c, h, w = x.size()
        r_size = (h, w)  # 记录原始空间维度

        # 执行2D FFT (修正：使用正确的2D FFT参数)
        # 输出形状: (batch, c, h, w//2 + 1)，包含实部和虚部信息
        ffted = torch.fft.rfft2(x, norm=self.fft_norm)

        # 将复数分解为实部和虚部，增加一个维度存储
        # 新形状: (batch, c, h, w//2 + 1, 2)
        ffted = torch.stack([ffted.real, ffted.imag], dim=-1)

        # 调整维度顺序并重塑以适应卷积操作
        # 新形状: (batch, c*2, h, w//2 + 1)
        ffted = ffted.permute(0, 1, 4, 2, 3).contiguous()
        ffted = ffted.view(batch, -1, h, w // 2 + 1)

        # 应用卷积和激活函数
        ffted = self.conv_layer(ffted)
        ffted = self.act(ffted)

        # 恢复维度以进行逆FFT
        # 形状变回: (batch, c, 2, h, w//2 + 1)
        ffted = ffted.view(batch, c, 2, h, w // 2 + 1)
        # 重组为复数形式: (batch, c, h, w//2 + 1)
        ffted = torch.complex(ffted[:, :, 0, ...], ffted[:, :, 1, ...])

        # 执行逆FFT并返回实部
        output = torch.fft.irfft2(ffted, s=r_size, norm=self.fft_norm)

        return output


class ChannelAttention(nn.Module):
    """通道自注意力（类似SE模块）"""

    def __init__(self, dim, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(dim, dim // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(dim // reduction, dim, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class RealFFTAttention(nn.Module):
    """RealFFT + 1x1Conv + RealIFFT"""

    def __init__(self, dim):
        super().__init__()
        self.conv1x1 = nn.Conv2d(dim * 2, dim * 2, 1)

    def forward(self, x):
        # RealFFT (沿H和W维度)
        fft_dim = (-2, -1)  # 对H和W做FFT
        xfft = torch.fft.rfftn(x, dim=fft_dim)  # 实数FFT，输出形状 [B, C, H, W//2 + 1]

        # 分离实部和虚部（或直接拼接）
        real = xfft.real  # [B, C, H, W//2 + 1]
        imag = xfft.imag  # [B, C, H, W//2 + 1]
        x_cat = torch.cat([real, imag], dim=1)  # [B, 2C, H, W//2 + 1]

        # 1x1Conv处理频域特征
        x_cat = self.conv1x1(x_cat)

        x_cat = self.conv1x1(x_cat)  # [B, C, H, W//2 + 1]

        # 假设卷积后通道数仍然是 C，我们需要将其拆分为实部和虚部
        channels = x_cat.size(1)
        real_part = x_cat[:, :channels // 2, ...]  # 取一半通道作为实部
        imag_part = x_cat[:, channels // 2:, ...]  # 取另一半作为虚部

        xfft_recon = torch.complex(real_part, imag_part)
        x_out = torch.fft.irfftn(xfft_recon, dim=fft_dim, s=x.shape[-2:])

        return x_out


class StableLightweightMHA(nn.Module):
    """
    稳健的轻量化多头注意力模块 (已修复维度错误)
    主要改进：增加Dropout，使用einsum进行高效且稳定的矩阵运算
    """
    def __init__(self, dim, num_heads=4, dropout=0.1):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} must be divisible by num_heads {num_heads}"
        
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W

        # 1. 生成 Q, K, V 并重塑为多头形式
        qkv = self.qkv(x).reshape(B, 3, self.num_heads, self.head_dim, N)
        q, k, v = qkv.unbind(1)  # 分离出 q, k, v，每个形状为 [B, num_heads, head_dim, N]

        # 2. 使用 einsum 计算注意力分数
        # 'bhqd,bhkd->bhqk' 表示:
        # (B, num_heads, head_dim, N) @ (B, num_heads, head_dim, N).transpose(-2, -1)
        # -> (B, num_heads, N, N)
        attn = torch.einsum('bhqd,bhkd->bhqk', q, k) * self.scale

        # 3. Softmax + Dropout
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        # 4. 使用 einsum 应用注意力权重到 V
        # 'bhqk,bhvd->bhqd' 表示:
        # (B, num_heads, N, N) @ (B, num_heads, head_dim, N).transpose(-2, -1)
        # -> (B, num_heads, head_dim, N)
        out = torch.einsum('bhqk,bhvd->bhqd', attn, v)
        
        # 5. 重组并投影回原维度
        out = out.reshape(B, C, H, W)
        out = self.proj(out)
        out = self.proj_drop(out)

        return out

class ModifiedFConvMod(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads

        self.channel_attn = ChannelAttention(dim)
        self.fft_block = RealFFTAttention(dim)
        self.lightweight_attn = StableLightweightMHA(dim, num_heads)
        self.final_proj = nn.Conv2d(dim, dim, 1)  # 输入为 x_fft + x_lightweight（2C）

    def forward(self, x):
        shortcut = x

        # 1. 通道自注意力
        x_channel = self.channel_attn(x)  # [B, C, H, W]

        # 2. RealFFT + 1x1Conv + RealIFFT
        x_fft = self.fft_block(x_channel)  # [B, C, H, W]

        # 3. 轻量化多头注意力（输入 x_fft）
        x_lightweight = self.lightweight_attn(x_fft)  # [B, C, H, W]

        # 4. 拼接 x_fft 和 x_lightweight
        x_concat = torch.cat([x_fft, x_lightweight], dim=1)  # [B, 2C, H, W]

        # 5. 最终投影 + 残差
        out = self.final_proj(x_fft) + shortcut  # [B, C, H, W]
        return out


class KernelAggregation(nn.Module):
    def __init__(self, dim, kernel_size, groups, num_kernels, bias=True, init_weight=True):
        super().__init__()
        self.groups = groups
        self.bias = bias
        self.num_kernels = num_kernels
        self.kernel_size = kernel_size
        self.dim = dim
        self.weight = nn.Parameter(torch.randn(num_kernels, dim, dim // groups, kernel_size, kernel_size),
                                   requires_grad=True)
        if bias:
            self.bias = nn.Parameter(torch.zeros(num_kernels, dim))
        else:
            self.bias = None

        if init_weight:
            self._initialize_weights()

    def _initialize_weights(self):
        for i in range(self.num_kernels):
            nn.init.kaiming_uniform_(self.weight[i])

    def forward(self, x, attention):
        B, C, H, W = x.shape
        x = x.contiguous().view(1, B * self.dim, H, W)

        weight = self.weight.contiguous().view(self.num_kernels, -1)
        weight = torch.mm(attention, weight).contiguous().view(B * self.dim, self.dim // self.groups,
                                                               self.kernel_size, self.kernel_size)
        if self.bias is not None:
            bias = torch.mm(attention, self.bias).contiguous().view(-1)
            x = F.conv2d(x, weight=weight, bias=bias, stride=1, padding=self.kernel_size // 2,
                         groups=self.groups * B)
        else:
            x = F.conv2d(x, weight=weight, bias=None, stride=1, padding=self.kernel_size // 2,
                         groups=self.groups * B)
        x = x.contiguous().view(B, self.dim, x.shape[-2], x.shape[-1])

        return x


class KernelAttention(nn.Module):
    def __init__(self, dim, reduction=8, num_kernels=8):
        super().__init__()
        if dim != 3:
            mid_channels = dim // reduction
        else:
            mid_channels = num_kernels
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv1 = nn.Conv2d(dim, mid_channels, 1)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(mid_channels, num_kernels, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.avg_pool(x)
        x = self.conv1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = x.view(x.shape[0], -1)
        x = self.sigmoid(x)
        return x


class DynamicKernelAggregation(nn.Module):
    def __init__(self, dim, kernel_size, groups=1, num_kernels=4):
        super().__init__()
        assert dim % groups == 0
        self.attention = KernelAttention(dim, num_kernels=num_kernels)
        self.aggregation = KernelAggregation(dim, kernel_size=kernel_size, groups=groups, num_kernels=num_kernels)

    def forward(self, x):
        attention = x
        attention = self.attention(attention)
        x = self.aggregation(x, attention)
        return x


class DyConv(nn.Module):
    def __init__(self, dim, kernel_size, groups, num_kernels=1):
        super().__init__()
        if num_kernels > 1:
            self.conv = DynamicKernelAggregation(dim, kernel_size=kernel_size, groups=groups,
                                                 num_kernels=num_kernels)
        else:
            self.conv = nn.Conv2d(dim, dim, kernel_size=kernel_size, groups=groups)

    def forward(self, x):
        x = self.conv(x)
        return x


# 使用标准卷积替代 DyConv
class StandardConv(nn.Module):
    def __init__(self, dim, kernel_size):
        super().__init__()
        padding = kernel_size // 2  # 自动计算padding以保持尺寸
        self.conv = nn.Conv2d(dim, dim, kernel_size, padding=padding, groups=dim)

    def forward(self, x):
        return self.conv(x)


class MixFFN(nn.Module):
    def __init__(self, dim, num_kernels):  # num_kernels 参数在此设计中未使用，但保留以兼容接口
        super().__init__()
        # 1x1 卷积，用于升维
        self.proj_in = nn.Conv2d(dim, dim * 3, 1)

        # 三个不同尺度的标准卷积
        self.conv1 = StandardConv(dim, kernel_size=3)
        self.conv2 = StandardConv(dim, kernel_size=5)
        self.conv3 = StandardConv(dim, kernel_size=7)

        # 空间自注意力模块
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(dim * 4, 1, kernel_size=7, padding=3),  # 输入通道是4*dim
            nn.Sigmoid()
        )

        # 用于注意力后的特征融合
        self.proj_att = nn.Conv2d(dim * 4, dim, 1)  # 输入通道是4*dim

        # 最后的输出投影
        self.proj_out = nn.Conv2d(dim * 2, dim, 1)

        self.norm = LayerNorm(dim, eps=1e-6, data_format="channels_first")
        self.act = nn.GELU()

    def forward(self, x):
        shortcut = x

        # 1. 层归一化 -> 1x1卷积升维
        x = self.norm(x)
        x = self.act(self.proj_in(x))  # [B, 3*dim, H, W]

        # 2. 通道分割为三部分
        x1, x2, x3 = torch.chunk(x, 3, dim=1)  # 每个 [B, dim, H, W]

        # 3. 分别进行多尺度卷积
        x1 = self.act(self.conv1(x1))
        x2 = self.act(self.conv2(x2))
        x3 = self.act(self.conv3(x3))

        # 4. 与原始输入shortcut一起，进行重排融合
        fused_features = torch.stack([x1, x2, x3, shortcut], dim=1)  # [B, 4, dim, H, W]
        fused_features = rearrange(fused_features, 'b g c h w -> b (g c) h w')  # [B, 4*dim, H, W]

        # 5. 进行空间自注意力计算
        att_map = self.spatial_attention(fused_features)  # [B, 1, H, W]
        att_features = fused_features * att_map  # [B, 4*dim, H, W]

        # 6. 结果经过1x1卷积
        att_features = self.act(self.proj_att(att_features))  # [B, dim, H, W]

        # 7. 与输入shortcut拼接，再进行一次1x1卷积
        final_features = torch.cat([att_features, shortcut], dim=1)  # [B, 2*dim, H, W]
        output = self.proj_out(final_features)  # [B, dim, H, W]

        return output


class BasicBlock(nn.Module):
    def __init__(self, dim, num_heads, num_kernels):
        super().__init__()
        self.attention = ModifiedFConvMod(dim, num_heads)
        self.ffn = MixFFN(dim, num_kernels)
        # self.attention = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1)
        # self.ffn = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = self.attention(x)
        x = self.ffn(x)

        return x
