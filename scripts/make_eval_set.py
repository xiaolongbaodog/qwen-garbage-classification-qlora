#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从验证集 val.jsonl 中分层抽取小题集，生成 data/eval_questions.json（用于微调前后对比与自动评分）。

小题集构成（固定随机种子）：
  - 物品分类 20 题（四类各 5 题）
  - 判断题 8 题
  - 单选题 4 题
  - 其他知识问答（FAQ / 速查表 / 概念规范）10 题
共 42 题。

用法: python scripts/make_eval_set.py
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
CAT_RE = re.compile(r"(可回收物|有害垃圾|厨余垃圾|其他垃圾)")
TF_PREFIXES = ("判断正误", "请判断下列说法是否正确", "下列关于垃圾分类的说法是否正确")
ALIAS_MAP = {"湿垃圾": "厨余垃圾", "干垃圾": "其他垃圾"}


def classify(ex: dict) -> str:
    ins, out = ex["instruction"], ex["output"]
    if ins.startswith(TF_PREFIXES):
        return "tf"
    if out.startswith("答案："):
        return "single_choice"
    if "应投入" in out and "垃圾桶" in out and CAT_RE.search(out):
        return "item"
    return "knowledge"


def main():
    rng = random.Random(123)
    val = [json.loads(l) for l in (ROOT / "data" / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pools = defaultdict(list)
    for ex in val:
        t = classify(ex)
        if t == "item":
            m = CAT_RE.search(ex["output"])
            pools[f"item-{m.group(1)}"].append((t, ex))
        else:
            pools[t].append((t, ex))

    chosen = []
    for cat in ["可回收物", "有害垃圾", "厨余垃圾", "其他垃圾"]:
        items = pools[f"item-{cat}"]
        chosen.extend(rng.sample(items, min(5, len(items))))
    for t, n in [("tf", 8), ("single_choice", 4), ("knowledge", 10)]:
        items = pools[t]
        chosen.extend(rng.sample(items, min(n, len(items))))
    rng.shuffle(chosen)

    questions = []
    for i, (t, ex) in enumerate(chosen, 1):
        q = {
            "id": f"Q{i:02d}",
            "type": t,
            "instruction": ex["instruction"],
            "input": ex["input"],
            "expected": ex["output"],
        }
        if t == "item":
            q["gold_category"] = CAT_RE.search(ex["output"]).group(1)
        elif t == "tf":
            q["gold_verdict"] = "正确" if ex["output"].startswith("正确") else "错误"
        elif t == "single_choice":
            m = re.match(r"答案：([A-D])（(.+?)）。", ex["output"])
            if m:
                q["gold_option"] = m.group(1)
                q["gold_option_text"] = m.group(2)
        elif t == "knowledge":
            # 仅对“X 属于什么垃圾”类问题标注类别金标；“定义/投放规范/分为哪几类”等不做类别自动评分
            is_item_like = re.search(r"(属于|是)(什么|哪).*垃圾|怎么分类投放", ex["instruction"])
            not_item_like = re.search(r"注意事项|定义|分为哪", ex["instruction"])
            if is_item_like and not not_item_like:
                m = CAT_RE.search(ex["output"])
                if m:
                    q["gold_category"] = m.group(1)
        questions.append(q)

    out = ROOT / "data" / "eval_questions.json"
    out.write_text(json.dumps(questions, ensure_ascii=False, indent=2), encoding="utf-8")
    cnt = defaultdict(int)
    for q in questions:
        cnt[q["type"]] += 1
    print(f"wrote {len(questions)} questions -> {out}")
    print("type counts:", dict(cnt))


if __name__ == "__main__":
    main()
