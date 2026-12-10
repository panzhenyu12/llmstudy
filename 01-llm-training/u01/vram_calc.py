#!/usr/bin/env python3
"""
U01 实操脚本 1：LLM 训练显存账本估算器（本地 Mac 0 点数运行）

用法：
  python3 01-llm-training/u01/vram_calc.py
  python3 01-llm-training/u01/vram_calc.py --params 8 --seq-len 2048 --batch-size 2 --lora-r 16
"""

import argparse


def estimate_vram(
    params_b: float,
    mode: str,
    batch_size: int = 2,
    seq_len: int = 1024,
    lora_r: int = 16,
    grad_checkpointing: bool = True,
    optim_8bit: bool = True,
) -> dict:
    """估算训练显存（单位：GB），用于直观理解各部分占比与选卡。"""
    # 经验近似：7B 约 32 层、hidden_size=4096；按参数量粗略缩放
    scale = (params_b / 7.0) ** 0.5
    hidden_size = int(4096 * scale)
    num_layers = max(12, int(32 * (params_b / 7.0) ** 0.35))

    if mode == "full_bf16":
        weight_gb = params_b * 2.0
        trainable_b = params_b
    elif mode == "lora_bf16":
        weight_gb = params_b * 2.0
        # 粗略估算 Q/K/V/O + MLP 全部加 LoRA 时可训参数占比
        trainable_b = params_b * (0.006 * (lora_r / 16.0))
    elif mode == "qlora_4bit":
        # 4-bit NF4 + 量化元数据约 0.55 bytes/param
        weight_gb = params_b * 0.55
        trainable_b = params_b * (0.006 * (lora_r / 16.0))
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # 梯度（BF16 = 2 bytes）
    grad_gb = trainable_b * 2.0

    # 优化器状态：标准 AdamW (FP32 master + m + v = 12 bytes) vs 8-bit AdamW (~6 bytes含master或2bytes仅state)
    if mode == "full_bf16":
        optim_bytes = 6.0 if optim_8bit else 12.0
    else:
        optim_bytes = 4.0 if optim_8bit else 12.0
    optim_gb = trainable_b * optim_bytes

    # 激活值估算（粗略量级，开启 gradient checkpointing 约降 65%）
    raw_act_gb = (batch_size * seq_len * hidden_size * num_layers * 10) / (1024**3)
    act_gb = raw_act_gb * (0.30 if grad_checkpointing else 1.0)

    overhead_gb = 1.5  # CUDA context + PyTorch allocator fragmentation
    total_gb = weight_gb + grad_gb + optim_gb + act_gb + overhead_gb

    return {
        "mode": mode,
        "weight_gb": weight_gb,
        "grad_gb": grad_gb,
        "optim_gb": optim_gb,
        "act_gb": act_gb,
        "overhead_gb": overhead_gb,
        "total_gb": total_gb,
    }


def fit_label(total_gb: float) -> str:
    if total_gb <= 14.5:
        return "T4(16G) / L4(24G) / A100 均可"
    if total_gb <= 22.0:
        return "推荐 L4(24G) / A100（T4 会 OOM）"
    if total_gb <= 38.0:
        return "需 A100(40G/80G)"
    if total_gb <= 76.0:
        return "需 A100(80G)"
    return "单卡 OOM（需多卡 DeepSpeed/FSDP）"


def main():
    parser = argparse.ArgumentParser(description="LLM 训练显存账本估算器")
    parser.add_argument("--params", type=float, default=7.0, help="模型参数量（单位 B，默认 7.0）")
    parser.add_argument("--batch-size", type=int, default=2, help="每步 batch size（默认 2）")
    parser.add_argument("--seq-len", type=int, default=1024, help="最大序列长度（默认 1024）")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank r（默认 16）")
    parser.add_argument("--no-gc", action="store_true", help="关闭 gradient checkpointing")
    args = parser.parse_args()

    print(
        f"\n=== {args.params}B 模型显存账本 "
        f"(batch={args.batch_size}, seq_len={args.seq_len}, lora_r={args.lora_r}, "
        f"grad_ckpt={not args.no_gc}) ===\n"
    )
    header = f"{'方案':<14} {'权重':>7} {'梯度':>7} {'优化器':>8} {'激活值':>8} {'总显存':>9}  {'Colab 选卡建议'}"
    print(header)
    print("-" * len(header) + "-" * 18)

    configs = [
        ("full_bf16", False),
        ("lora_bf16", True),
        ("qlora_4bit", True),
    ]
    for mode, optim_8bit in configs:
        r = estimate_vram(
            params_b=args.params,
            mode=mode,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            lora_r=args.lora_r,
            grad_checkpointing=not args.no_gc,
            optim_8bit=optim_8bit,
        )
        print(
            f"{r['mode']:<14} "
            f"{r['weight_gb']:>6.1f}G "
            f"{r['grad_gb']:>6.1f}G "
            f"{r['optim_gb']:>7.1f}G "
            f"{r['act_gb']:>7.1f}G "
            f"{r['total_gb']:>8.1f}G  "
            f"{fit_label(r['total_gb'])}"
        )
    print()


if __name__ == "__main__":
    main()
