#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Qwen2.5-3B-Instruct 推理脚本（支持基座模型 / QLoRA 微调后的 adapter）。

- 统一以 4bit QLoRA 方式加载（与训练一致，8GB 显存可跑）
- 贪心解码（do_sample=False），保证可复现
- 读取 questions json（字段: id, type, instruction, input, expected），输出回答 json

用法：
  # 基座模型（微调前基线）
  python scripts/infer.py --adapter "" --questions data/eval_questions.json --output results/baseline_answers.json
  # 微调后（加载 final_adapter）
  python scripts/infer.py --adapter outputs/qwen2.5-3b-qlora/final_adapter --questions data/eval_questions.json --output results/finetuned_answers.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    p = argparse.ArgumentParser(description="Qwen2.5-3B-Instruct 推理（基座 / LoRA）")
    p.add_argument("--model_path", default=str(ROOT / "models" / "Qwen2.5-3B-Instruct"))
    p.add_argument("--adapter", default="", help="LoRA adapter 目录；留空表示基座模型")
    p.add_argument("--questions", default=str(ROOT / "data" / "eval_questions.json"))
    p.add_argument("--output", default=str(ROOT / "results" / "answers.json"))
    p.add_argument("--max_new_tokens", type=int, default=160)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="仅推理前 N 条（调试用）")
    return p.parse_args()


def display_path(p: str) -> str:
    """项目内路径写成相对路径（POSIX 风格），避免把本机绝对路径写入结果文件。"""
    if not p:
        return p
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except Exception:
        return str(p)


def build_user_text(instruction: str, input_: str) -> str:
    instruction = (instruction or "").strip()
    input_ = (input_ or "").strip()
    return f"{instruction}\n{input_}" if input_ else instruction


def load_model_and_tokenizer(model_path: str, adapter: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # 自回归批量生成需要左侧 padding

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
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        print(f"[infer] loaded LoRA adapter from {adapter}")
    else:
        print("[infer] using base model (no adapter)")
    model.eval()
    return model, tokenizer


@torch.no_grad()
def generate_answers(model, tokenizer, questions, max_new_tokens: int, batch_size: int):
    results = []
    for start in range(0, len(questions), batch_size):
        batch = questions[start: start + batch_size]
        prompts = []
        for q in batch:
            messages = [{"role": "user", "content": build_user_text(q["instruction"], q.get("input", ""))}]
            prompts.append(tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False))
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=[tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")],
            pad_token_id=tokenizer.pad_token_id,
        )
        gen = out[:, enc["input_ids"].shape[1]:]
        texts = tokenizer.batch_decode(gen, skip_special_tokens=True)
        for q, text in zip(batch, texts):
            results.append({
                "id": q["id"],
                "type": q["type"],
                "instruction": q["instruction"],
                "input": q.get("input", ""),
                "expected": q.get("expected", ""),
                "answer": text.strip(),
            })
        print(f"[infer] {min(start + batch_size, len(questions))}/{len(questions)}")
    return results


def main():
    args = parse_args()
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    if args.limit > 0:
        questions = questions[: args.limit]
    print(f"[infer] {len(questions)} questions | max_new_tokens={args.max_new_tokens} | batch={args.batch_size}")

    t0 = time.time()
    model, tokenizer = load_model_and_tokenizer(args.model_path, args.adapter)
    results = generate_answers(model, tokenizer, questions, args.max_new_tokens, args.batch_size)
    elapsed = time.time() - t0

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_path": display_path(args.model_path),
        "adapter": display_path(args.adapter) if args.adapter else None,
        "max_new_tokens": args.max_new_tokens,
        "elapsed_sec": round(elapsed, 1),
        "results": results,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[infer] done in {elapsed:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
