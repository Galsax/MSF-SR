import torch
import torch.nn as nn
import os
import sys

sys.path.insert(0, os.getcwd())


def calculate_flops_1280x720():
    """
    专门计算1280x720输入下的FLOPs
    """
    print("=" * 80)
    print("1280x720输入FLOPs计算")
    print("=" * 80)

    try:
        # 1. 导入并实例化模型
        from models.m_network import SRNet

        class Args:
            def __init__(self):
                self.scale = 4
                self.num_heads = 8
                self.num_kernels = 16
                self.colors = 3
                self.dim = 64
                self.num_blocks = 8
                self.rgb_range = 255

        args = Args()
        model = SRNet(args)
        model.eval()

        print(f"模型配置:")
        print(f"- 放大倍数: {model.scale}x")
        print(f"- 输入通道: {model.colors}")
        print(f"- 特征维度: {model.dim}")
        print(f"- 残差块数: {model.num_blocks}")

        # 2. 计算参数量
        total_params = sum(p.numel() for p in model.parameters())
        print(f"\n参数量: {total_params:,} ({total_params / 1e6:.2f} M)")

        # 3. 创建1280x720输入
        input_height, input_width = 720, 1280
        input_tensor = torch.randn(1, 3, input_height, input_width)
        print(f"\n输入尺寸: {input_width}x{input_height} (宽x高)")
        print(f"输入像素数: {input_width * input_height:,}")

        # 4. 计算输出尺寸
        output_height = input_height * model.scale
        output_width = input_width * model.scale
        print(f"输出尺寸: {output_width}x{output_height} (宽x高)")
        print(f"输出像素数: {output_width * output_height:,}")
        print(
            f"像素放大倍数: {model.scale * model.scale}x ({output_width * output_height / (input_width * input_height):.1f}倍)")

        # 5. 计算FLOPs（使用thop）
        try:
            from thop import profile

            print(f"\n计算FLOPs...")
            flops, params = profile(model, inputs=(input_tensor,), verbose=False)

            print(f"\n计算结果:")
            print(f"- 总FLOPs: {flops:,}")
            print(f"- FLOPs: {flops / 1e9:.2f} G")
            print(f"- FLOPs: {flops / 1e12:.4f} T")
            print(f"- 每输入像素FLOPs: {flops / (input_width * input_height):,.0f}")
            print(f"- 每输出像素FLOPs: {flops / (output_width * output_height):,.0f}")

            # 6. 与其他常见分辨率比较
            print(f"\n与其他分辨率对比:")
            print("-" * 70)
            print(f"{'分辨率':<12} {'输入像素':<12} {'输出像素':<12} {'FLOPs(G)':<12} {'FLOPS/输入像素':<15}")
            print("-" * 70)

            resolutions = [
                (640, 360),  # 360p
                (854, 480),  # 480p
                (1280, 720),  # 720p (当前)
                (1920, 1080),  # 1080p
                (2560, 1440),  # 1440p
                (3840, 2160),  # 4K
            ]

            results = []
            for width, height in resolutions:
                test_input = torch.randn(1, 3, height, width)
                test_flops, _ = profile(model, inputs=(test_input,), verbose=False)

                test_output_height = height * model.scale
                test_output_width = width * model.scale

                flops_per_input_pixel = test_flops / (width * height)

                print(f"{width}x{height:<8} {width * height:<12,} {test_output_width * test_output_height:<12,} "
                      f"{test_flops / 1e9:<12.2f} {flops_per_input_pixel:<15,.0f}")

                results.append({
                    'resolution': f"{width}x{height}",
                    'input_pixels': width * height,
                    'output_pixels': test_output_width * test_output_height,
                    'flops': test_flops,
                    'flops_g': test_flops / 1e9
                })

            print("-" * 70)

            # 7. 性能分析
            print(f"\n性能分析 (1280x720):")
            print(f"- 实时推理要求 (30FPS): {flops * 30 / 1e12:.3f} TFLOPS")
            print(f"- 实时推理要求 (60FPS): {flops * 60 / 1e12:.3f} TFLOPS")
            print(f"- 1080p推理FLOPs: {results[3]['flops_g']:.2f} G")
            print(f"- 4K推理FLOPs: {results[5]['flops_g']:.2f} G")

            # 8. 详细层分析（针对1280x720）
            print(f"\n详细层分析 (1280x720):")
            print("-" * 70)

            # 自定义hook收集层信息
            layer_info = []

            def conv_hook(module, input, output):
                if isinstance(module, nn.Conv2d):
                    # 计算该卷积层的FLOPs
                    batch_size = output.shape[0]
                    h_out, w_out = output.shape[2], output.shape[3]

                    # 卷积FLOPs公式: 2 * H_out * W_out * C_in * K_h * K_w * C_out
                    flops = 2 * batch_size * h_out * w_out * module.in_channels * module.out_channels * \
                            module.kernel_size[0] * module.kernel_size[1]

                    layer_info.append({
                        'name': str(module)[:50],
                        'type': 'Conv2d',
                        'in_channels': module.in_channels,
                        'out_channels': module.out_channels,
                        'kernel_size': module.kernel_size,
                        'input_shape': input[0].shape if input else None,
                        'output_shape': output.shape,
                        'flops': flops,
                        'flops_g': flops / 1e9,
                        'percentage': flops / flops * 100 if flops > 0 else 0
                    })

            # 注册hook
            hooks = []
            for name, layer in model.named_modules():
                if isinstance(layer, nn.Conv2d):
                    hook = layer.register_forward_hook(conv_hook)
                    hooks.append(hook)

            # 执行前向传播
            with torch.no_grad():
                _ = model(input_tensor)

            # 移除hooks
            for hook in hooks:
                hook.remove()

            # 按FLOPs排序并显示
            layer_info.sort(key=lambda x: x['flops'], reverse=True)

            total_conv_flops = sum(info['flops'] for info in layer_info)

            print(f"{'层类型':<20} {'输入尺寸':<20} {'输出尺寸':<20} {'FLOPs(G)':<12} {'占比':<8}")
            print("-" * 70)

            for i, info in enumerate(layer_info[:10]):  # 显示前10层
                input_shape = f"{info['input_shape'][2]}x{info['input_shape'][3]}" if info['input_shape'] else "N/A"
                output_shape = f"{info['output_shape'][2]}x{info['output_shape'][3]}"
                percentage = (info['flops'] / total_conv_flops * 100) if total_conv_flops > 0 else 0

                print(f"{info['type']:<20} {input_shape:<20} {output_shape:<20} "
                      f"{info['flops_g']:<12.3f} {percentage:<7.1f}%")

            print("-" * 70)
            print(f"卷积层总FLOPs: {total_conv_flops / 1e9:.2f} G")

            # 9. 保存结果
            save_1280x720_report(flops, total_params, input_width, input_height,
                                 output_width, output_height, results)

            return flops, total_params

        except ImportError:
            print(f"\n✗ 未安装thop库")
            print(f"请运行: pip install thop")
            return None, total_params

    except Exception as e:
        print(f"\n✗ 计算过程中出错: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def save_1280x720_report(flops, params, input_w, input_h, output_w, output_h, results, filename='flops_1280x720.txt'):
    """保存1280x720 FLOPs报告"""
    with open(filename, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("1280x720输入FLOPs分析报告\n")
        f.write("=" * 80 + "\n\n")

        f.write(f"输入分辨率: {input_w}x{input_h} (720p)\n")
        f.write(f"输出分辨率: {output_w}x{output_h}\n")
        f.write(f"放大倍数: 2x\n")
        f.write(f"模型参数量: {params:,} ({params / 1e6:.2f} M)\n\n")

        f.write(f"FLOPs计算结果:\n")
        f.write(f"- 总FLOPs: {flops:,}\n")
        f.write(f"- FLOPs: {flops / 1e9:.2f} G\n")
        f.write(f"- FLOPs: {flops / 1e12:.4f} T\n")
        f.write(f"- 每输入像素FLOPs: {flops / (input_w * input_h):,.0f}\n")
        f.write(f"- 每输出像素FLOPs: {flops / (output_w * output_h):,.0f}\n\n")

        f.write(f"实时推理性能要求:\n")
        f.write(f"- 30 FPS: {flops * 30 / 1e12:.3f} TFLOPS\n")
        f.write(f"- 60 FPS: {flops * 60 / 1e12:.3f} TFLOPS\n")
        f.write(f"- 120 FPS: {flops * 120 / 1e12:.3f} TFLOPS\n\n")

        f.write(f"不同分辨率对比:\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'分辨率':<12} {'输入像素':<12} {'FLOPs(G)':<12} {'相对720p':<12}\n")
        f.write("-" * 70 + "\n")

        for result in results:
            if result['resolution'] == '1280x720':
                base_flops = result['flops_g']

        for result in results:
            relative = result['flops_g'] / base_flops if base_flops > 0 else 0
            f.write(
                f"{result['resolution']:<12} {result['input_pixels']:<12,} {result['flops_g']:<12.2f} {relative:<12.2f}x\n")

        f.write("\n" + "=" * 80 + "\n")

        # 硬件参考
        f.write("\n硬件性能参考 (单精度FP32):\n")
        f.write(f"- NVIDIA RTX 4090: ~83 TFLOPS\n")
        f.write(f"- NVIDIA RTX 3080: ~30 TFLOPS\n")
        f.write(f"- NVIDIA RTX 3060: ~13 TFLOPS\n")
        f.write(f"- NVIDIA Jetson AGX Orin: ~5 TFLOPS\n")
        f.write(f"- Apple M2: ~3.6 TFLOPS\n")

        f.write(f"\n理论最大FPS (RTX 4090):\n")
        f.write(f"- 720p: {83e12 / flops:.0f} FPS\n")
        f.write(f"- 1080p: {83e12 / results[3]['flops']:.0f} FPS\n")
        f.write(f"- 4K: {83e12 / results[5]['flops']:.0f} FPS\n")

        f.write("\n" + "=" * 80 + "\n")

    print(f"\n✓ 报告已保存到: {filename}")


def quick_flops_calculation():
    """快速计算多种分辨率"""
    print("\n" + "=" * 80)
    print("快速FLOPs计算 (多种分辨率)")
    print("=" * 80)

    # 直接导入模型
    from models.m_network import SRNet

    class Args:
        def __init__(self):
            self.scale = 4
            self.num_heads = 8
            self.num_kernels = 16
            self.colors = 3
            self.dim = 64
            self.num_blocks = 8
            self.rgb_range = 255

    model = SRNet(Args())
    model.eval()

    # 使用thop计算
    from thop import profile

    # 常见视频分辨率
    resolutions = [
        ("360p", 640, 360),
        ("480p", 854, 480),
        ("720p", 1280, 720),
        ("1080p", 1920, 1080),
        ("2K", 2560, 1440),
        ("4K", 3840, 2160),
        ("8K", 7680, 4320),
    ]

    print(f"\n{'分辨率':<8} {'尺寸':<12} {'FLOPs(G)':<12} {'TFLOPS':<12} {'30FPS需求':<12}")
    print("-" * 70)

    for name, width, height in resolutions:
        x = torch.randn(1, 3, height, width)
        flops, _ = profile(model, inputs=(x,), verbose=False)

        flops_g = flops / 1e9
        tflops = flops / 1e12
        fps30_needed = flops_g * 30 / 1000  # 30FPS需要的TFLOPS

        print(f"{name:<8} {width}x{height:<8} {flops_g:<12.2f} {tflops:<12.4f} {fps30_needed:<12.3f}")


if __name__ == '__main__':
    # 主计算
    print("计算1280x720输入的FLOPs...")
    flops, params = calculate_flops_1280x720()

    if flops:
        print(f"\n" + "=" * 80)
        print(f"✓ 计算完成!")
        print(f"输入: 1280x720 (720p)")
        print(f"输出: {1280 * 2}x{720 * 2} (1440p)")
        print(f"参数量: {params / 1e6:.2f} M")
        print(f"FLOPs: {flops / 1e9:.2f} G ({flops / 1e12:.4f} T)")
        print("=" * 80)

    # 快速比较
    print("\n\n快速分辨率对比:")
    quick_flops_calculation()

    # 额外：计算理论推理时间
    if flops:
        print(f"\n" + "=" * 80)
        print("理论推理时间估算 (基于算力):")
        print("-" * 80)

        # 常见GPU的FP32算力 (TFLOPS)
        gpu_specs = [
            ("RTX 4090", 83),
            ("RTX 4080", 49),
            ("RTX 3080", 30),
            ("RTX 3060", 13),
            ("RTX 3050", 9),
            ("Jetson AGX Orin", 5),
            ("Apple M2", 3.6),
            ("Apple M1", 2.6),
        ]

        print(f"{'GPU':<20} {'算力(TFLOPS)':<15} {'720p推理时间(ms)':<20} {'720p FPS':<15}")
        print("-" * 80)

        for gpu_name, tflops in gpu_specs:
            # 计算推理时间（忽略内存带宽等限制）
            inference_time_ms = (flops / (tflops * 1e12)) * 1000
            fps = 1000 / inference_time_ms if inference_time_ms > 0 else 0

            print(f"{gpu_name:<20} {tflops:<15.1f} {inference_time_ms:<20.2f} {fps:<15.1f}")

        print("=" * 80)
        print("注: 此为理论值，实际性能受内存带宽、优化等因素影响")