#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Qwen2.5-3B-Instruct QLoRA 微调（垃圾分类问答，8GB 显存适配）。

8GB 显存适配要点：
  - bitsandbytes 4bit NF4 量化加载（load_in_4bit=True，双重量化）
  - 开启 gradient_checkpointing 节省激活显存
  - max_length=512，per_device_train_batch_size=2 + gradient_accumulation_steps=8（等效 batch 16）
  - 只对 assistant 回答部分计算 loss（prompt 部分 label 置 -100）
  - LoRA 作用于全部线性层（q/k/v/o + gate/up/down），使用 paged_adamw_8bit
  - 每个 epoch 评估两次，记录 train/eval loss 到 results/training_log.json

用法（先做小规模冒烟测试再正式训练）：
  python scripts/train_qlora.py --smoke_test
  python scripts/train_qlora.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
IGNORE_INDEX = -100
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def parse_args():
    p = argparse.ArgumentParser(description="Qwen2.5-3B-Instruct QLoRA 微调")
    p.add_argument("--model_path", default=str(ROOT / "models" / "Qwen2.5-3B-Instruct"))
    p.add_argument("--train_file", default=str(ROOT / "data" / "train.jsonl"))
    p.add_argument("--val_file", default=str(ROOT / "data" / "val.jsonl"))
    p.add_argument("--output_dir", default=str(ROOT / "outputs" / "qwen2.5-3b-qlora"))
    p.add_argument("--results_dir", default=str(ROOT / "results"))
    # 数据 / 训练超参
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch_size", type=int, default=2, help="per_device_train_batch_size")
    p.add_argument("--grad_accum", type=int, default=8, help="gradient_accumulation_steps")
    p.add_argument("--eval_batch_size", type=int, default=2)
    p.add_argument("--logging_steps", type=int, default=5)
    p.add_argument("--evals_per_epoch", type=int, default=2)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--weight_decay", type=float, default=0.0)
    # LoRA
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    # 调试 / 快速验证
    p.add_argument("--smoke_test", action="store_true", help="仅用少量样本跑几步，验证显存与流程")
    p.add_argument("--max_train_samples", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--gradient_checkpointing", type=int, default=1)
    return p.parse_args()


def display_path(p: str) -> str:
    """项目内路径写成相对路径（POSIX 风格），避免把本机绝对路径写入结果文件。"""
    if not p:
        return p
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except Exception:
        return str(p)


def sanitize_adapter_dir(adapter_dir: Path, model_path: str) -> None:
    """把 peft 写入 adapter_config.json / README.md 的本机绝对路径替换为相对路径。"""
    abs_model = str(Path(model_path).resolve())
    rel_model = display_path(model_path)
    variants = {abs_model, abs_model.replace("\\", "/"), abs_model.replace("\\", "\\\\")}
    for fname in ("adapter_config.json", "README.md"):
        fp = adapter_dir / fname
        if fp.exists():
            txt = fp.read_text(encoding="utf-8")
            for v in variants:
                txt = txt.replace(v, rel_model)
            fp.write_text(txt, encoding="utf-8")


def build_user_text(instruction: str, input_: str) -> str:
    instruction = (instruction or "").strip()
    input_ = (input_ or "").strip()
    return f"{instruction}\n{input_}" if input_ else instruction


def preprocess_dataset(tokenizer, examples, max_length: int, stats: dict):
    """把 {instruction, input, output} 转成带 labels 的 token ids，仅对回答部分计算 loss。"""
    input_ids_list, attention_list, labels_list = [], [], []
    truncated = 0
    for i in range(len(examples["instruction"])):
        user_text = build_user_text(examples["instruction"][i], examples["input"][i])
        answer = (examples["output"][i] or "").strip()
        prompt_msgs = [{"role": "user", "content": user_text}]
        full_msgs = prompt_msgs + [{"role": "assistant", "content": answer}]

        # transformers v5 中 tokenize=True 默认返回 BatchEncoding，需 return_dict=False 拿到 list[int]
        prompt_ids = tokenizer.apply_chat_template(prompt_msgs, add_generation_prompt=True, tokenize=True, return_dict=False)
        full_ids = tokenizer.apply_chat_template(full_msgs, add_generation_prompt=False, tokenize=True, return_dict=False)
        # 模板前缀一致性校验（确保只有回答部分参与 loss）
        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise RuntimeError(f"chat template 前缀不一致: sample index {i}")

        labels = [IGNORE_INDEX] * len(prompt_ids) + full_ids[len(prompt_ids):]
        if len(full_ids) > max_length:
            truncated += 1
            full_ids = full_ids[:max_length]
            labels = labels[:max_length]

        input_ids_list.append(full_ids)
        attention_list.append([1] * len(full_ids))
        labels_list.append(labels)
        stats["total_tokens"].append(len(full_ids))
        stats["answer_tokens"].append(sum(1 for x in labels if x != IGNORE_INDEX))
    stats["truncated"] += truncated
    return {"input_ids": input_ids_list, "attention_mask": attention_list, "labels": labels_list}


def token_stats(stats: dict) -> dict:
    def pct(vals, p):
        if not vals:
            return 0
        vals = sorted(vals)
        return vals[min(len(vals) - 1, int(round((len(vals) - 1) * p)))]

    return {
        "count": len(stats["total_tokens"]),
        "truncated": stats["truncated"],
        "total_tokens_mean": round(sum(stats["total_tokens"]) / max(1, len(stats["total_tokens"])), 1),
        "total_tokens_p50": pct(stats["total_tokens"], 0.5),
        "total_tokens_p95": pct(stats["total_tokens"], 0.95),
        "total_tokens_max": max(stats["total_tokens"]) if stats["total_tokens"] else 0,
        "answer_tokens_mean": round(sum(stats["answer_tokens"]) / max(1, len(stats["answer_tokens"])), 1),
    }


def main():
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    results_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA GPU")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print(f"[env] torch={torch.__version__} gpu={torch.cuda.get_device_name(0)} "
          f"total_mem={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")

    # ---------------- tokenizer ----------------
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    print(f"[tokenizer] pad_token={tokenizer.pad_token!r} ({tokenizer.pad_token_id}) "
          f"eos_token={tokenizer.eos_token!r} ({tokenizer.eos_token_id})")

    # ---------------- 数据 ----------------
    raw = load_dataset("json", data_files={"train": args.train_file, "val": args.val_file})
    train_ds, val_ds = raw["train"], raw["val"]
    if args.smoke_test:
        train_ds = train_ds.select(range(min(32, len(train_ds))))
        val_ds = val_ds.select(range(min(8, len(val_ds))))
    elif args.max_train_samples > 0:
        train_ds = train_ds.select(range(min(args.max_train_samples, len(train_ds))))

    tr_stats = {"total_tokens": [], "answer_tokens": [], "truncated": 0}
    va_stats = {"total_tokens": [], "answer_tokens": [], "truncated": 0}
    train_ds = train_ds.map(
        lambda ex: preprocess_dataset(tokenizer, ex, args.max_length, tr_stats),
        batched=True, remove_columns=train_ds.column_names, desc="tokenize train",
    )
    val_ds = val_ds.map(
        lambda ex: preprocess_dataset(tokenizer, ex, args.max_length, va_stats),
        batched=True, remove_columns=val_ds.column_names, desc="tokenize val",
    )
    tstats = {"train": token_stats(tr_stats), "val": token_stats(va_stats), "max_length": args.max_length}
    print("[data] train token stats:", tstats["train"])
    print("[data] val   token stats:", tstats["val"])

    # ---------------- 4bit 模型 ----------------
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        quantization_config=bnb_config,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        use_kernels=False,
    )
    model.config.use_cache = False
    gc_kwargs = {"use_reentrant": False}
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=bool(args.gradient_checkpointing),
        gradient_checkpointing_kwargs=gc_kwargs,
    )
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"[lora] trainable={trainable:,} ({trainable / total:.2%}) total={total:,}")

    # ---------------- 训练参数 ----------------
    eff_batch = args.batch_size * args.grad_accum
    steps_per_epoch = max(1, math.ceil(len(train_ds) / eff_batch))
    if args.max_steps > 0:
        total_steps = args.max_steps
    elif args.smoke_test:
        total_steps = 4
    else:
        total_steps = max(1, int(math.ceil(steps_per_epoch * args.epochs)))
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    eval_steps = max(1, steps_per_epoch // max(1, args.evals_per_epoch))
    if args.smoke_test:
        eval_steps = 2

    training_args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps > 0 else (4 if args.smoke_test else -1),
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=args.weight_decay,
        optim="paged_adamw_8bit",
        max_grad_norm=1.0,
        bf16=True,
        gradient_checkpointing=bool(args.gradient_checkpointing),
        gradient_checkpointing_kwargs=gc_kwargs,
        logging_steps=args.logging_steps,
        logging_first_step=True,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        dataloader_num_workers=0,
        dataloader_pin_memory=True,
        remove_unused_columns=False,
        label_names=["labels"],
    )
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, padding=True, pad_to_multiple_of=8, label_pad_token_id=IGNORE_INDEX
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        processing_class=tokenizer,
    )

    print(f"[train] samples: train={len(train_ds)} val={len(val_ds)} | eff_batch={eff_batch} "
          f"steps/epoch={steps_per_epoch} total_steps={total_steps} warmup={warmup_steps} eval_steps={eval_steps}")
    t0 = time.time()
    train_result = trainer.train()
    train_time = time.time() - t0

    # ---------------- 保存 ----------------
    final_adapter = out_dir / "final_adapter"
    model.save_pretrained(str(final_adapter))
    tokenizer.save_pretrained(str(final_adapter))
    sanitize_adapter_dir(final_adapter, args.model_path)
    trainer.save_state()

    log_history = trainer.state.log_history
    (results_dir / "training_log.json").write_text(json.dumps(log_history, ensure_ascii=False, indent=2), encoding="utf-8")
    # trainer_state.json 也复制一份，便于绘图脚本使用
    state_path = out_dir / "trainer_state.json"
    if state_path.exists():
        (results_dir / "trainer_state.json").write_text(state_path.read_text(encoding="utf-8"), encoding="utf-8")

    peak_alloc = torch.cuda.max_memory_allocated() / 1e9
    peak_reserved = torch.cuda.max_memory_reserved() / 1e9
    path_keys = {"model_path", "train_file", "val_file", "output_dir", "results_dir"}
    args_display = {k: (display_path(v) if k in path_keys and isinstance(v, str) else v) for k, v in vars(args).items()}
    summary = {
        "model_path": display_path(args.model_path),
        "train_file": display_path(args.train_file),
        "val_file": display_path(args.val_file),
        "output_dir": display_path(str(out_dir)),
        "final_adapter": display_path(str(final_adapter)),
        "args": args_display,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_ratio": round(trainable / total, 6),
        "token_stats": tstats,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "eval_steps": eval_steps,
        "train_runtime_sec": round(train_time, 1),
        "train_result": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in train_result.metrics.items()},
        "peak_gpu_allocated_gb": round(peak_alloc, 3),
        "peak_gpu_reserved_gb": round(peak_reserved, 3),
        "log_history": log_history,
    }
    (results_dir / "training_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] train_time={train_time:.1f}s peak_alloc={peak_alloc:.2f}GB peak_reserved={peak_reserved:.2f}GB")
    print(f"[done] adapter saved to {final_adapter}")
    print(f"[done] logs saved to {results_dir / 'training_log.json'}")


if __name__ == "__main__":
    main()
