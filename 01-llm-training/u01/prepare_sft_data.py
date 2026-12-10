#!/usr/bin/env python3
"""
U01 实操脚本 2：SFT 数据集初始化、格式校验、去重与 Train/Val 切分

用法：
  1) 先导出 10 条高质量种子样本看看格式：
     python3 01-llm-training/u01/prepare_sft_data.py --init-seed

  2) 当你扩充到 200~500 条（例如手动补充或用大模型批量生成）后，校验并切分：
     python3 01-llm-training/u01/prepare_sft_data.py --input 01-llm-training/u01/data/raw.jsonl
"""

import argparse
import json
import random
from pathlib import Path

SYSTEM_PROMPT = (
    "You are an expert AI video prompt engineer. Rewrite the user's brief Chinese scene idea "
    "into one concise, vivid English video generation prompt (45-85 words). Always include: "
    "shot type, camera movement, subject action, lighting/atmosphere, and visual style. "
    "Output ONLY the English prompt without explanations or bullet points."
)

SEED_SAMPLES = [
    (
        "雨夜赛博朋克街头，一名穿风衣的女孩撑着透明雨伞缓缓回眸",
        "Medium close-up, slow tracking shot moving forward through a rain-soaked cyberpunk alley at night. A young woman in a dark trench coat holds a clear umbrella and slowly turns her head back toward the camera as raindrops glisten on the plastic canopy. Vibrant pink and cyan neon signs reflect off wet asphalt, cinematic moody lighting, shallow depth of field, realistic film grain.",
    ),
    (
        "清晨雾气弥漫的竹林里，一位白衣剑客缓缓拔剑，露水从竹叶滑落",
        "Medium wide shot, slow dolly-in through a misty bamboo forest at dawn. A swordsman in flowing white robes slowly draws a gleaming steel blade from its scabbard as morning dew slides off green bamboo leaves. Soft golden shafts of early sunlight pierce through the dense fog, cinematic wuxia film aesthetic, natural motion, crisp detail.",
    ),
    (
        "一杯热拿铁放在阳光洒进来的木桌上，奶泡表面轻轻冒着热气",
        "Close-up tabletop shot, gentle horizontal slider movement from left to right. A ceramic mug of freshly poured latte rests on a warm rustic wooden cafe table as delicate wisps of steam rise slowly from the intricate rosetta foam. Soft afternoon sunlight streams through a nearby window casting dappled leaf shadows, cozy commercial film look, creamy bokeh.",
    ),
    (
        "无人机从雪山山脊掠过，金色日出照亮连绵冰峰和翻涌云海",
        "Aerial wide shot, sweeping FPV drone glide skimming smoothly over a jagged snow-covered mountain ridge. Golden sunrise light breaks across the horizon, illuminating towering glacial peaks and a vast sea of clouds rolling gently through the valley below. Crisp alpine air, dramatic volumetric sunlight, ultra-detailed documentary cinematography.",
    ),
    (
        "一只橘猫跳上书桌，好奇地伸爪子轻碰正在旋转的地球仪",
        "Medium shot at eye level, steady handheld camera with subtle micro-movement. A fluffy orange tabby cat leaps gracefully onto a cluttered wooden study desk and playfully taps a spinning vintage globe with its paw, watching it rotate with wide curious eyes. Warm desk lamp glow mixed with cool twilight from the window, natural pet documentary style.",
    ),
    (
        "宇航员独自漂浮在空间站舷窗前，窗外是缓缓旋转的蔚蓝地球",
        "Wide interior shot, slow orbital pan behind a lone astronaut floating weightlessly in front of a large circular cupola window inside a dimly lit space station. Outside, the brilliant blue curvature of Earth rotates slowly beneath swirling white cloud bands. Soft blue earthshine reflects across the helmet visor, awe-inspiring sci-fi cinematography, realistic zero-gravity motion.",
    ),
    (
        "东京涉谷十字路口黄昏延时摄影，人群涌动，车流划出光轨",
        "High-angle wide shot from an upper-floor window, smooth timelapse motion looking down over Shibuya Crossing at dusk. Thousands of pedestrians surge smoothly across the zebra stripes while taxis and buses leave glowing streaks of headlights and taillights. Deep twilight sky transitioning to indigo, vibrant billboard glow, sharp urban documentary look.",
    ),
    (
        "铁匠铺里通红的铁块被重锤敲击，橘红色火星向四周飞溅",
        "Tight medium shot in slow motion, slight push-in toward a glowing orange steel bar resting on a weathered iron anvil. A blacksmith brings a heavy hammer down squarely onto the molten metal, sending a dramatic burst of bright amber sparks flying across the dark workshop. High-contrast firelight, gritty texture, realistic heat shimmer.",
    ),
    (
        "海边悬崖灯塔在暴风雨中亮起光束，巨浪拍打黑色礁石",
        "Dramatic wide shot, slow tilt up from churning dark ocean waves crashing violently against jagged black coastal rocks toward a solitary white lighthouse perched on a steep cliff. Its powerful rotating beam cuts through sheets of driving rain and low storm clouds at twilight. High-contrast cinematic atmosphere, intense wind and sea spray.",
    ),
    (
        "微距镜头下，一只蜜蜂停在盛开的向日葵花蕊上采蜜，花粉轻飘",
        "Extreme macro close-up, gentle rack focus as a fuzzy honeybee lands delicately on the golden center of a sunlit sunflower, brushing against vibrant pollen grains that drift lightly in the breeze. Warm summer backlight creates a luminous rim around its translucent wings, ultra-sharp nature documentary style, soft green meadow bokeh.",
    ),
]


def build_chatml_record(user_text: str, assistant_text: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text.strip()},
            {"role": "assistant", "content": assistant_text.strip()},
        ]
    }


def init_seed(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for user_text, assistant_text in SEED_SAMPLES:
            f.write(json.dumps(build_chatml_record(user_text, assistant_text), ensure_ascii=False) + "\n")
    print(f"[OK] 已生成 {len(SEED_SAMPLES)} 条种子样本 -> {output_path}")


def validate_and_split(input_path: Path, out_dir: Path, val_ratio: float, seed: int) -> None:
    if not input_path.exists():
        raise FileNotFoundError(f"找不到输入文件: {input_path}")

    valid_records = []
    seen_users = set()
    skipped = 0

    with input_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                msgs = obj["messages"]
                roles = [m["role"] for m in msgs]
                assert roles == ["system", "user", "assistant"], f"第 {idx} 行角色顺序异常: {roles}"
                user_c = msgs[1]["content"].strip()
                asst_c = msgs[2]["content"].strip()
                assert len(user_c) >= 4 and len(asst_c.split()) >= 15, f"第 {idx} 行内容过短"
                if user_c in seen_users:
                    skipped += 1
                    continue
                seen_users.add(user_c)
                valid_records.append(obj)
            except Exception as e:
                print(f"[WARN] 跳过第 {idx} 行: {e}")
                skipped += 1

    if len(valid_records) < 2:
        raise ValueError(f"有效样本过少（{len(valid_records)} 条），无法切分")

    rng = random.Random(seed)
    rng.shuffle(valid_records)
    val_count = max(1, int(round(len(valid_records) * val_ratio)))
    val_records = valid_records[:val_count]
    train_records = valid_records[val_count:]

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "sft_train.jsonl"
    val_path = out_dir / "sft_val.jsonl"

    for path, rows in [(train_path, train_records), (val_path, val_records)]:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    avg_words = sum(len(r["messages"][2]["content"].split()) for r in valid_records) / len(valid_records)
    print(f"[OK] 校验完成：有效 {len(valid_records)} 条，跳过/去重 {skipped} 条，平均输出词数 {avg_words:.1f}")
    print(f"     -> 训练集 ({len(train_records)} 条): {train_path}")
    print(f"     -> 验证集 ({len(val_records)} 条): {val_path}")


def main():
    parser = argparse.ArgumentParser(description="SFT 数据集种子生成、校验与切分工具")
    parser.add_argument("--init-seed", action="store_true", help="生成 10 条种子样本到 data/raw.jsonl")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("01-llm-training/u01/data/raw.jsonl"),
        help="待校验与切分的 JSONL 文件路径",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("01-llm-training/u01/data"),
        help="切分输出目录",
    )
    parser.add_argument("--val-ratio", type=float, default=0.1, help="验证集比例（默认 0.1）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    if args.init_seed:
        init_seed(args.input)
    else:
        validate_and_split(args.input, args.out_dir, args.val_ratio, args.seed)


if __name__ == "__main__":
    main()
