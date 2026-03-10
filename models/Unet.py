import torch
import torch.nn as nn
import torch.nn.functional as F


class DynamicWeightedGAM(nn.Module):
    def __init__(self, dim, reduction=16):
        super().__init__()
        self.dim = dim
        self.reduction = reduction

        # 1. 特征提取层（可选，但推荐）
        self.transform_x1 = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(dim),
            nn.GELU()
        )
        self.transform_x2 = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(dim),
            nn.GELU()
        )

        # 2. 权重生成网络
        self.weight_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim * 2, dim * 2 // reduction, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(dim * 2 // reduction, dim * 2, kernel_size=1),
        )

    def forward(self, x1, x2, target_size=None):
        # --- 方案一：在函数开始处强制对齐输入 ---
        # 如果提供了 target_size，就将两个输入都插值到这个尺寸
        if target_size is not None:
            # 使用 F.interpolate 进行双线性插值，这是最常用的方法
            # align_corners=False 是一个更安全的选择，可以避免一些边界伪影
            if x1.shape[2:] != target_size:
                x1 = F.interpolate(x1, size=target_size, mode='bilinear', align_corners=False)
            if x2.shape[2:] != target_size:
                x2 = F.interpolate(x2, size=target_size, mode='bilinear', align_corners=False)
        # --- 对齐逻辑结束 ---

        # 现在可以安全地进行断言，因为 x1 和 x2 的形状已经被强制对齐了
        assert x1.shape == x2.shape, "Inputs to GAM must have the same shape after alignment"

        # 1. 特征变换
        feat_x1 = self.transform_x1(x1)
        feat_x2 = self.transform_x2(x2)

        # 2. 融合特征以生成权重
        fused_feat = torch.cat([feat_x1, feat_x2], dim=1)  # (B, 2*dim, H, W)

        # 3. 生成动态权重
        weights = self.weight_net(fused_feat)  # (B, 2*dim, 1, 1)
        weights = torch.sigmoid(weights)  # 归一化到 [0, 1]

        # 4. 分割权重
        w1, w2 = torch.chunk(weights, 2, dim=1)  # (B, dim, 1, 1) each

        # 5. 加权求和
        # 注意：这里是对原始输入进行加权，也可以对变换后的特征加权
        weighted_sum = w1 * x1 + w2 * x2

        # 6. (可选) 最终尺寸检查
        # 原始代码中的上采样逻辑现在被前置了，所以这里通常不再需要。
        # 但为了绝对安全，可以保留一个最终检查。
        if target_size is not None and weighted_sum.shape[2:] != target_size:
            weighted_sum = F.interpolate(weighted_sum, size=target_size, mode='bilinear', align_corners=False)

        return weighted_sum

import torch
import torch.nn as nn
import torch.nn.functional as F


# --- 基础组件定义 ---

def get_downsample(in_channels, out_channels):
    """下采样模块：卷积 + 步长为2的池化"""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
        nn.MaxPool2d(kernel_size=2, stride=2)
    )


def get_upsample(in_channels, out_channels):
    """上采样模块：插值 + 卷积 (更稳定、更可靠)"""
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode='nearest'), # 或者 'bilinear'
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
    )


class SeparableConv2d(nn.Module):
    """深度可分离卷积: 深度卷积 + 逐点卷积"""
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super(SeparableConv2d, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size,
                                   stride=1, padding=padding, groups=in_channels)  # 深度卷积
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1)  # 逐点卷积

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class ConvBlock(nn.Module):
    """通用卷积块: SeparableConv2d -> LayerNorm -> GELU"""
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.conv = SeparableConv2d(in_channels, out_channels, kernel_size=kernel_size)
        self.norm = nn.LayerNorm(out_channels)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.conv(x)
        # LayerNorm 期望 (N, C, H, W) -> (N, H, W, C)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        # -> (N, C, H, W)
        x = x.permute(0, 3, 1, 2)
        x = self.act(x)
        return x

class ResidualConvBlock(nn.Module):
    """基础块：2个深度可分离卷积 + 残差连接"""
    def __init__(self, dim, kernel_size=3):
        super().__init__()
        # 用深度可分离卷积替代原来的普通卷积
        self.block1 = ConvBlock(dim, dim, kernel_size=kernel_size)
        self.block2 = ConvBlock(dim, dim, kernel_size=kernel_size)

    def forward(self, x):
        return self.block2(self.block1(x)) + x

class EncoderBlock(nn.Module):
    """标准的 Encoder 块：深度可分离卷积 + 残差"""
    def __init__(self, dim):
        super().__init__()
        self.block = ResidualConvBlock(dim, kernel_size=3)

    def forward(self, x):
        return self.block(x)

class DecoderBlock(nn.Module):
    """标准的 Decoder 块：深度可分离卷积 + 残差"""
    def __init__(self, dim):
        super().__init__()
        self.block = ResidualConvBlock(dim, kernel_size=3)

    def forward(self, x):
        return self.block(x)

class UNetFeatureExtractor(nn.Module):
    def __init__(self, in_channels, dim):
        super().__init__()
        self.dim = dim

        # --- 定义所有层 ---
        # Level 0 (Input)
        self.to_feat_0 = ConvBlock(in_channels, dim, kernel_size=3)
        self.encoder_0 = EncoderBlock(dim)
        self.decoder_0 = DecoderBlock(dim)

        # Level 1 (Half)
        self.down_1 = get_downsample(dim, dim)
        self.to_feat_1 = ConvBlock(dim, dim, kernel_size=3)
        self.encoder_1 = EncoderBlock(dim)
        self.decoder_1 = DecoderBlock(dim)

        # Level 2 (Double Half)
        self.down_2 = get_downsample(dim, dim)
        self.to_feat_2 = ConvBlock(dim, dim, kernel_size=3)
        self.encoder_2 = EncoderBlock(dim)
        self.decoder_2 = DecoderBlock(dim)
        self.upsample_2 = get_upsample(dim, dim)

        # 添加从 Level 1 到 Level 0 的上采样层
        self.upsample_1_to_0 = get_upsample(dim, dim)

        # 定义所有 GAM 模块
        self.gam_d2 = DynamicWeightedGAM(dim)
        self.gam_d3 = DynamicWeightedGAM(dim)
        self.gam_l1 = DynamicWeightedGAM(dim)
        self.gam_l3 = DynamicWeightedGAM(dim)

        # 最终融合层
        self.final_conv = ConvBlock(dim * 2, dim, kernel_size=3)

    def forward(self, x):
        # --- Level 0 (Original Size) ---
        x0 = self.to_feat_0(x)
        level_0_size = x0.shape[2:]

        # --- Level 1 (Half Size) ---
        half_x = self.down_1(x0)
        half_x_feat = self.to_feat_1(half_x)
        level_1_size = half_x_feat.shape[2:]  # (H/2, W/2)

        # --- Level 2 (Double Half Size) ---
        double_half_x = self.down_2(half_x_feat)
        double_half_x_feat = self.to_feat_2(double_half_x)

        # --- Deep Stack Processing (at Level 2) ---
        dh_x1 = self.encoder_2(double_half_x_feat)
        dh_x2 = self.encoder_2(self.decoder_2(dh_x1))
        dh_x3 = self.encoder_2(self.decoder_2(dh_x2))
        dh_x4 = self.encoder_2(self.decoder_2(dh_x3))
        dh_x5 = self.upsample_2(self.decoder_2(dh_x4))  # Upsamples to Level 1 size

        gam_d2_out = self.gam_d2(dh_x1, dh_x2, target_size=level_1_size)
        half_x1 = self.encoder_1(half_x_feat) + gam_d2_out

        gam_d3_out = self.gam_d3(dh_x3, dh_x4, target_size=level_1_size)
        half_x2 = self.encoder_1(self.decoder_1(half_x1)) + gam_d3_out

        # 正确的逻辑是：
        decoder_output_l1 = self.decoder_1(half_x2)
        upsampled_decoder_output = self.upsample_1_to_0(decoder_output_l1)  # 从 L1 -> L0
        upsampled_dh_x5 = self.upsample_1_to_0(dh_x5)  # 从 L1 -> L0

        half_x3 = self.gam_l3(upsampled_decoder_output, upsampled_dh_x5, target_size=level_0_size)

        gam_l1_out = self.gam_l1(half_x1, half_x2, target_size=level_0_size)
        x1 = self.encoder_0(x0) + gam_l1_out

        dec_x1 = self.decoder_0(x1)
        final_x = torch.cat([dec_x1, half_x3], dim=1)
        final_x = self.final_conv(final_x)

        return final_x + x0


if __name__ == '__main__':
    import torch
    from models.Unet import UNetFeatureExtractor

    # --- 1. 配置 ---
    in_channels = 3
    dim = 64
    input_h, input_w = 127, 129  # 使用奇数尺寸来暴露问题
    batch_size = 2

    # --- 2. 准备模型和输入 ---
    model = UNetFeatureExtractor(in_channels=in_channels, dim=dim)
    model.eval()  # 确保模型在评估模式

    dummy_input = torch.randn(batch_size, in_channels, input_h, input_w)
    print(f"--- 初始输入 ---")
    print(f"Input Shape: {dummy_input.shape}\n")

    try:
        with torch.no_grad():
            x = dummy_input

            # --- 手动执行 Encoder Path ---
            print("--- Encoder Path ---")
            x0 = model.to_feat_0(x)
            level_0_size = x0.shape[2:]
            print(f"Level 0 size (target for gam_l3): {level_0_size}")

            half_x = model.down_1(x0)
            half_x_feat = model.to_feat_1(half_x)
            level_1_size = half_x_feat.shape[2:]
            print(f"Level 1 size: {level_1_size}")

            double_half_x = model.down_2(half_x_feat)
            double_half_x_feat = model.to_feat_2(double_half_x)

            # --- 模拟 Deep Stack ---
            dh_x1 = model.encoder_2(double_half_x_feat)
            dh_x2 = model.encoder_2(model.decoder_2(dh_x1))
            dh_x3 = model.encoder_2(model.decoder_2(dh_x2))
            dh_x4 = model.encoder_2(model.decoder_2(dh_x3))
            dh_x5 = model.upsample_2(model.decoder_2(dh_x4))
            print(f"dh_x5 (from deep stack) shape: {dh_x5.shape}")

            # --- 模拟 Level 1 的处理 ---
            # 为了简化，我们直接创建 half_x2
            # 在真实模型中，它是由 gam_d2, gam_d3 等计算得出的
            # 我们假设 half_x2 的尺寸是 level_1_size
            half_x2 = torch.randn(batch_size, dim, level_1_size[0], level_1_size[1])
            decoder_output_l1 = model.decoder_1(half_x2)
            print(f"decoder_output_l1 shape: {decoder_output_l1.shape}")

            # --- 关键：模拟 gam_l3 的调用 ---
            print("\n--- 准备进入 gam_l3 (修正版) ---")

            # 1. 上采样两个输入到 level_0_size (模拟 UNetFeatureExtractor 中的新逻辑)
            upsampled_decoder_output = model.upsample_1_to_0(decoder_output_l1)
            upsampled_dh_x5 = model.upsample_1_to_0(dh_x5)
            print(f"upsampled_decoder_output shape: {upsampled_decoder_output.shape}")
            print(f"upsampled_dh_x5 shape: {upsampled_dh_x5.shape}")

            # 2. 调用 gam_l3，并正确传递 target_size
            print("\n-> Calling model.gam_l3 with target_size...")
            output = model.gam_l3(upsampled_decoder_output, upsampled_dh_x5, target_size=level_0_size)
            print(f"gam_l3 output shape: {output.shape}")
            print("\nSuccess! The patch is working.")


    except Exception as e:
        print(f"\n!!! ERROR CAUGHT !!!")
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()




