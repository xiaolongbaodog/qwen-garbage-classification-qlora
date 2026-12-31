#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
评估与可视化：
  1. 读取 results/training_log.json（Trainer log_history），绘制 train / eval loss 曲线 -> results/loss_curves.png
  2. 读取微调前/后回答 json，做简单的关键词/规则自动评分，并生成对比表 -> results/comparison.md
  3. 输出 results/score_summary.json

用法:
  python scripts/evaluate_results.py
  python scripts/evaluate_results.py --baseline results/baseline_answers.json --finetuned results/finetuned_answers.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
CATS = ["可回收物", "有害垃圾", "厨余垃圾", "其他垃圾"]
ALIAS = {"湿垃圾": "厨余垃圾", "干垃圾": "其他垃圾"}
CAT_GROUP = "可回收物|有害垃圾|厨余垃圾|其他垃圾|湿垃圾|干垃圾"
CLAIM_RE = re.compile(r"(?:属于|是|投入|投放到|投进|扔进|放入|丢进|归入|归为|按)[^，。；！？\n]{0,8}?(" + CAT_GROUP + ")")
ANY_CAT_RE = re.compile("(" + CAT_GROUP + ")")


def norm_cat(c: str) -> str:
    return ALIAS.get(c, c)


def predict_category(text: str):
    """从回答中抽取模型断言的垃圾类别（优先取 属于/投入 等动词后的类别）。"""
    m = CLAIM_RE.search(text)
    if m:
        return norm_cat(m.group(1))
    hits = ANY_CAT_RE.findall(text)
    if hits:
        return norm_cat(hits[-1])
    return None


def predict_verdict(text: str):
    head = text.strip()[:12]
    if re.search(r"错误|不正确|不对|×|✗", head):
        return "错误"
    if re.search(r"正确|对|√|✓", head):
        return "正确"
    if re.search(r"错误|不正确|不对", text):
        return "错误"
    if "正确" in text:
        return "正确"
    return None


def score_one(q: dict, ans: str):
    """返回 True/False/None(无法自动判定)。"""
    t = q["type"]
    if not ans or not ans.strip():
        return False
    if t == "item":
        return predict_category(ans) == q.get("gold_category")
    if t == "tf":
        return predict_verdict(ans) == q.get("gold_verdict")
    if t == "single_choice":
        gold_opt = q.get("gold_option_text", "")
        if gold_opt in CATS or gold_opt in ALIAS:
            pred = predict_category(ans)
            if pred is not None:
                return pred == norm_cat(gold_opt)
        letter = q.get("gold_option") or ""
        if letter and re.search(r"(答案|选|选项)\s*[：:为是]?\s*" + letter, ans):
            return True
        return bool(gold_opt) and gold_opt in ans
    if t == "knowledge":
        gold = q.get("gold_category")
        if gold:
            return predict_category(ans) == gold
        return None
    return None


def plot_loss(log_path: Path, out_png: Path, out_data: Path):
    if not log_path.exists():
        print(f"[warn] {log_path} not found, skip loss curve")
        return None
    log = json.loads(log_path.read_text(encoding="utf-8"))
    train_steps, train_loss = [], []
    eval_steps, eval_loss = [], []
    for rec in log:
        if "loss" in rec and "step" in rec and "eval_loss" not in rec:
            train_steps.append(rec["step"])
            train_loss.append(rec["loss"])
        if "eval_loss" in rec:
            eval_steps.append(rec["step"])
            eval_loss.append(rec["eval_loss"])

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    ax.plot(train_steps, train_loss, label="Train loss (logged)", color="#2563eb", linewidth=1.8, marker="o", markersize=2.5)
    if eval_steps:
        ax.plot(eval_steps, eval_loss, label="Validation loss", color="#dc2626", linewidth=1.8, marker="s", markersize=5)
        for x, y in zip(eval_steps, eval_loss):
            ax.annotate(f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#dc2626")
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("Loss")
    ax.set_title("QLoRA Fine-tuning Loss Curve (Qwen2.5-3B-Instruct, Garbage Classification)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    data = {"train": {"steps": train_steps, "loss": train_loss}, "eval": {"steps": eval_steps, "eval_loss": eval_loss}}
    out_data.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[plot] loss curve -> {out_png} (train points={len(train_steps)}, eval points={len(eval_steps)})")
    return data


def md_escape(s: str) -> str:
    return (s or "").replace("|", "\\|").replace("\n", " ").strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", default=str(ROOT / "results" / "training_log.json"))
    p.add_argument("--baseline", default=str(ROOT / "results" / "baseline_answers.json"))
    p.add_argument("--finetuned", default=str(ROOT / "results" / "finetuned_answers.json"))
    p.add_argument("--questions", default=str(ROOT / "data" / "eval_questions.json"),
                   help="小题集 json（含 gold_* 标注）")
    p.add_argument("--out_dir", default=str(ROOT / "results"))
    args = p.parse_args()
    qbank = {q["id"]: q for q in json.loads(Path(args.questions).read_text(encoding="utf-8"))}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_loss(Path(args.log), out_dir / "loss_curves.png", out_dir / "loss_curve_data.json")

    base_p, fine_p = Path(args.baseline), Path(args.finetuned)
    if not base_p.exists() or not fine_p.exists():
        print(f"[warn] answers missing (baseline={base_p.exists()}, finetuned={fine_p.exists()}), skip scoring")
        return
    base = json.loads(base_p.read_text(encoding="utf-8"))["results"]
    fine = json.loads(fine_p.read_text(encoding="utf-8"))["results"]
    fine_by_id = {r["id"]: r for r in fine}

    type_names = {"item": "物品分类", "tf": "判断正误", "single_choice": "单选题", "knowledge": "知识问答"}
    rows, score = [], {"baseline": defaultdict(lambda: [0, 0]), "finetuned": defaultdict(lambda: [0, 0])}
    per_type = {"baseline": defaultdict(lambda: [0, 0]), "finetuned": defaultdict(lambda: [0, 0])}
    for b in base:
        f = fine_by_id.get(b["id"], {"answer": ""})
        q = qbank.get(b["id"], b)
        sb = score_one(q, b["answer"])
        sf = score_one(q, f.get("answer", ""))
        for name, s in (("baseline", sb), ("finetuned", sf)):
            if s is None:
                continue
            score[name]["all"][0] += int(s)
            score[name]["all"][1] += 1
            per_type[name][b["type"]][0] += int(s)
            per_type[name][b["type"]][1] += 1
        rows.append((b, f, sb, sf))

    def fmt(v):
        return "—" if not v[1] else f"{v[0]}/{v[1]} ({v[0] / v[1]:.1%})"

    summary = {"auto_scoring_note": "基于规则的关键词自动粗评分（物品/知识题看回答断言的类别，判断题看正误词，选择题看选项），仅供量化参考，定性分析见对比表。",
               "baseline": {"overall": fmt(score["baseline"]["all"]),
                            "by_type": {type_names[t]: fmt(v) for t, v in per_type["baseline"].items()}},
               "finetuned": {"overall": fmt(score["finetuned"]["all"]),
                             "by_type": {type_names[t]: fmt(v) for t, v in per_type["finetuned"].items()}},
               "per_type_raw": {name: {t: v for t, v in d.items()} for name, d in per_type.items()}}
    (out_dir / "score_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    L = []
    L.append("# 微调前后效果对比（自动评分 + 回答对照）\n")
    L.append("> 评分说明：自动评分采用规则/关键词粗判（物品与知识题看回答中断言的类别，判断题看正误词，单选题看选项），"
             "仅作量化参考；最终结论需结合下方回答对照进行定性分析。\n")
    L.append("## 自动评分汇总\n")
    L.append("| 模型 | 总体 | 物品分类 | 判断题 | 单选题 | 知识问答 |\n|---|---|---|---|---|---|")
    for name, label in (("baseline", "微调前（基座）"), ("finetuned", "微调后（QLoRA）")):
        bt = summary[name]["by_type"]
        L.append(f"| {label} | {summary[name]['overall']} | {bt.get('物品分类', '—')} | {bt.get('判断正误', '—')} | "
                 f"{bt.get('单选题', '—')} | {bt.get('知识问答', '—')} |")
    L.append("")
    L.append("## 逐题对比\n")
    L.append("| # | 类型 | 问题 | 标准答案 | 微调前回答 | 微调后回答 | 基线 | 微调 |\n|---|---|---|---|---|---|---|---|")
    mark = {True: "✅", False: "❌", None: "—"}
    for b, f, sb, sf in rows:
        q = b["instruction"] + ((" " + b["input"]) if b["input"] else "")
        L.append(f"| {b['id']} | {type_names.get(b['type'], b['type'])} | {md_escape(q)} | {md_escape(b['expected'])} | "
                 f"{md_escape(b['answer'])} | {md_escape(f.get('answer', ''))} | {mark[sb]} | {mark[sf]} |")
    L.append("")
    (out_dir / "comparison.md").write_text("\n".join(L), encoding="utf-8")
    print("[score] baseline:", summary["baseline"]["overall"], "| finetuned:", summary["finetuned"]["overall"])
    for t in type_names:
        print(f"   {type_names[t]}: base={summary['baseline']['by_type'].get(type_names[t], '—')} "
              f"-> tuned={summary['finetuned']['by_type'].get(type_names[t], '—')}")
    print(f"[score] comparison table -> {out_dir / 'comparison.md'}")


if __name__ == "__main__":
    main()
