#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
垃圾分类问答 —— 交互式推理脚本（可用于直观对比微调前后的效果）。

启动后可手动选择使用哪份权重：
  1. 微调前：基座模型 Qwen2.5-3B-Instruct
  2. 微调后：基座模型 + QLoRA adapter（outputs/qwen2.5-3b-qlora/final_adapter）

模型以 4bit 方式加载，8GB 显存可运行；贪心解码，结果可复现。

用法：
  python scripts/chat.py                                   # 启动后按菜单选择权重，进入交互问答
  python scripts/chat.py --mode base                       # 直接用微调前（基座）权重
  python scripts/chat.py --mode finetuned                  # 直接用微调后权重
  python scripts/chat.py --mode finetuned --question "香蕉皮属于什么垃圾？"   # 单次问答

交互模式命令：直接输入问题回车即可；输入 exit / quit / q / 退出 结束。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "Qwen2.5-3B-Instruct"
DEFAULT_ADAPTER = ROOT / "outputs" / "qwen2.5-3b-qlora" / "final_adapter"
MODE_NAMES = {"base": "微调前（基座模型）", "finetuned": "微调后（基座 + LoRA adapter）"}


def parse_args():
    p = argparse.ArgumentParser(description="垃圾分类问答交互式推理（可手动选择微调前/后权重）")
    p.add_argument("--mode", choices=["base", "finetuned"], default=None,
                   help="base=微调前（基座）；finetuned=微调后（QLoRA adapter）；不指定则启动时菜单选择")
    p.add_argument("--model_path", default=str(DEFAULT_MODEL), help="基座模型目录")
    p.add_argument("--adapter", default=str(DEFAULT_ADAPTER), help="微调后的 LoRA adapter 目录")
    p.add_argument("--max_new_tokens", type=int, default=200, help="最大生成 token 数")
    p.add_argument("--question", default="", help="只回答这一个问题后退出（非交互模式）")
    return p.parse_args()


def choose_mode() -> str:
    """启动时手动选择权重：微调前 / 微调后。"""
    print("=" * 56)
    print("垃圾分类问答 —— 请选择要使用的权重：")
    print("  1. 微调前（基座模型 Qwen2.5-3B-Instruct）")
    print("  2. 微调后（基座模型 + QLoRA adapter）")
    print("=" * 56)
    while True:
        try:
            choice = input("输入 1 或 2 后回车：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            sys.exit(0)
        if choice == "1":
            return "base"
        if choice == "2":
            return "finetuned"
        print("无效输入，请输入 1 或 2。")


def load_model_and_tokenizer(model_path: str, adapter: str):
    """以 4bit 方式加载基座模型；adapter 非空时叠加 LoRA 权重。"""
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        use_kernels=False,
    )
    if adapter:
        if not Path(adapter).exists():
            raise FileNotFoundError(f"未找到 LoRA adapter 目录：{adapter}（请先运行 scripts/train_qlora.py）")
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        print(f"[加载] LoRA adapter：{adapter}")
    else:
        print(f"[加载] 基座模型：{model_path}")
    model.eval()
    return model, tokenizer


@torch.no_grad()
def answer(model, tokenizer, question: str, max_new_tokens: int) -> str:
    messages = [{"role": "user", "content": question.strip()}]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = tokenizer([prompt], return_tensors="pt", add_special_tokens=False).to(model.device)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos_ids = [tokenizer.eos_token_id] + ([im_end_id] if im_end_id is not None else [])
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=eos_ids,
        pad_token_id=tokenizer.pad_token_id,
    )
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main():
    args = parse_args()
    mode = args.mode or choose_mode()
    adapter = args.adapter if mode == "finetuned" else ""

    t0 = time.time()
    model, tokenizer = load_model_and_tokenizer(args.model_path, adapter)
    print(f"[就绪] 当前权重：{MODE_NAMES[mode]}（加载耗时 {time.time() - t0:.1f}s，"
          f"显存占用 {torch.cuda.memory_allocated() / 1e9:.2f}GB）")

    # 单次问答模式
    if args.question:
        print(f"\n你问：{args.question}")
        print(f"模型：{answer(model, tokenizer, args.question, args.max_new_tokens)}")
        return

    # 交互问答模式
    print("\n请输入垃圾分类问题（输入 exit / quit / q / 退出 结束）：")
    while True:
        try:
            question = input("\n你问> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q", "退出"}:
            print("再见！")
            break
        t1 = time.time()
        reply = answer(model, tokenizer, question, args.max_new_tokens)
        print(f"模型> {reply}")
        print(f"      （生成耗时 {time.time() - t1:.1f}s）")


if __name__ == "__main__":
    main()
