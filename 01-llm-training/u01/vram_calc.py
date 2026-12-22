#!/usr/bin/env python3
"""
U01 实操脚本 1：LLM 训练显存账本估算器（本地 Mac 0 点数运行）
支持通用参数量估算，并内置 Muse-Glimmer-1.5-30B-Uncensored 预设对比。

用法：
  python3 01-llm-training/u01/vram_calc.py --params 7 --batch-size 2 --seq-len 1024
  python3 01-llm-training/u01/vram_calc.py --preset muse30b --batch-size 1 --seq-len 2048 --offload-embedding
  python3 01-llm-training/u01/vram_calc.py --preset muse30b --batch-size 1 --seq-len 8192 --offload-embedding
"""

import argparse


PRESETS = {
    "muse30b": {
        "label": "Muse-Glimmer-1.5-30B-Uncensored（冻结视觉塔 · 27.8B LM）",
        "params_b": 27.8,
        "hidden_size": 6656,
        "num_layers": 52,
        "vocab_size": 202048,
    },
}


def estimate_vram(
    params_b: float,
    mode: str,
    batch_size: int = 2,
    seq_len: int = 1024,
    lora_r: int = 16,
    grad_checkpointing: bool = True,
    optim_8bit: bool = True,
    offload_embedding: bool = False,
    hidden_size: int | None = None,
    num_layers: int | None = None,
    vocab_size: int = 128000,
) -> dict:
    """估算训练显存（单位：GB），用于直观理解各部分占比与 Colab 选卡。"""
    if hidden_size is None:
        scale = (params_b / 7.0) ** 0.5
        hidden_size = int(4096 * scale)
    if num_layers is None:
        num_layers = max(12, int(32 * (params_b / 7.0) ** 0.35))

    # 16-bit embed_tokens 约占 vocab_size * hidden_size * 2 bytes（如 Muse 202k*6656*2 ≈ 2.5 GB）
    embed_gb_bf16 = (vocab_size * hidden_size * 2) / (1024**3)

    if mode == "full_bf16":
        weight_gb = params_b * 2.0
        trainable_b = params_b
    elif mode == "lora_bf16":
        weight_gb = params_b * 2.0
        trainable_b = params_b * (0.006 * (lora_r / 16.0))
    elif mode == "qlora_4bit":
        # 4-bit NF4 线性层 (~0.55 B/param) + 未量化 embedding/lm_head 额外开销
        non_embed_b = max(0.0, params_b - (vocab_size * hidden_size) / 1e9)
        weight_gb = non_embed_b * 0.55 + (0.0 if offload_embedding else embed_gb_bf16)
        # lm_head 通常保留在显存（若非 tied 则近似额外占一部分，这里按工程实测补齐少量缓冲）
        if offload_embedding:
            weight_gb += 1.2
        else:
            weight_gb += 1.2
        trainable_b = params_b * (0.006 * (lora_r / 16.0))
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # 梯度（BF16 = 2 bytes）
    grad_gb = trainable_b * 2.0

    # 优化器状态：标准 AdamW (12B) vs 8-bit AdamW
    if mode == "full_bf16":
        optim_bytes = 6.0 if optim_8bit else 12.0
    else:
        optim_bytes = 4.0 if optim_8bit else 12.0
    optim_gb = trainable_b * optim_bytes

    # 激活值估算（开启 gradient checkpointing / Unsloth 检查点约降 70%）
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
        "embed_gb_bf16": embed_gb_bf16,
    }


def fit_label(total_gb: float) -> str:
    if total_gb <= 14.5:
        return "T4(16G) / L4(24G) / A100 均可"
    if total_gb <= 22.5:
        return "L4(24G) 可跑（贴边需控长）/ A100 宽裕"
    if total_gb <= 38.0:
        return "需 A100(40G/80G)（L4 会 OOM）"
    if total_gb <= 76.0:
        return "需 A100(80G)"
    return "单卡 OOM（需多卡 DeepSpeed/FSDP）"


def main():
    parser = argparse.ArgumentParser(description="LLM 训练显存账本估算器（含 Muse-Glimmer-1.5-30B 预设）")
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), help="使用内置架构预设（如 muse30b）")
    parser.add_argument("--params", type=float, default=7.0, help="模型参数量（单位 B，默认 7.0）")
    parser.add_argument("--batch-size", type=int, default=2, help="每步 batch size（默认 2）")
    parser.add_argument("--seq-len", type=int, default=1024, help="最大序列长度（默认 1024）")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank r（默认 16）")
    parser.add_argument("--no-gc", action="store_true", help="关闭 gradient checkpointing")
    parser.add_argument(
        "--offload-embedding",
        action="store_true",
        help="模拟 Unsloth offload_embedding=True（将大词表嵌入卸载至 CPU）",
    )
    args = parser.parse_args()

    if args.preset:
        p = PRESETS[args.preset]
        title = p["label"]
        params_b = p["params_b"]
        hidden_size = p["hidden_size"]
        num_layers = p["num_layers"]
        vocab_size = p["vocab_size"]
    else:
        title = f"{args.params}B 模型"
        params_b = args.params
        hidden_size = None
        num_layers = None
        vocab_size = 128000

    print(
        f"\n=== {title} 显存账本 "
        f"(batch={args.batch_size}, seq_len={args.seq_len}, lora_r={args.lora_r}, "
        f"grad_ckpt={not args.no_gc}, offload_emb={args.offload_embedding}) ===\n"
    )
    header = f"{'方案':<14} {'权重':>7} {'梯度':>7} {'优化器':>8} {'激活值':>8} {'总显存':>9}  {'Colab 选卡建议'}"
    print(header)
    print("-" * len(header) + "-" * 24)

    configs = [
        ("full_bf16", False),
        ("lora_bf16", True),
        ("qlora_4bit", True),
    ]
    for mode, optim_8bit in configs:
        r = estimate_vram(
            params_b=params_b,
            mode=mode,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            lora_r=args.lora_r,
            grad_checkpointing=not args.no_gc,
            optim_8bit=optim_8bit,
            offload_embedding=args.offload_embedding,
            hidden_size=hidden_size,
            num_layers=num_layers,
            vocab_size=vocab_size,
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
