#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
构建 Qwen2.5 垃圾分类指令微调数据集（清洗 -> 构造 QA -> 划分 train/val）。

数据来源（全部为公开网络来源，原始文件保存在 data/raw/ 下）：
  1. GitHub  alexayan/garbage-classification-data
       - garbage.json: 3986 条 {name, category}，category 为上海口径位掩码
         (1 可回收 / 2 有害 / 4 湿垃圾(厨余) / 8 干垃圾(其他) / 16 大件垃圾)
       - datasource/github_jihongboo/data.json: 2546 条 {n 名称, c 类别, a 别名}
         (c: 1 厨余 / 2 其他 / 3 可回收 / 4 有害)
  2. GitHub  bochensu0-web/garbage-classification-assistant
       - llm_service/data/raw/00_national_standard.md  依据 GB/T 19095-2019 整理的分类标准/投放规范/易混淆速查
       - llm_service/data/raw/05_faq.md                口语化易混物品 FAQ
  3. 漳州市人民政府公开的《垃圾分类知识判断题》题库 PDF（275 题，含答案与解析）
       - 已用 `pdftotext -enc UTF-8 -raw` 抽取为 zhangzhou_true_false_raw.txt
  4. 防城港市人民政府公开的《生活垃圾分类知识问答题目》docx（30 道单选题，含答案与解析）

输出：
  data/train.jsonl / data/val.jsonl   字段: instruction, input, output
  data/dataset_stats.json             数据统计
  data/cleaning_report.md             清洗与构建报告

用法:  python scripts/build_dataset.py
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
import unicodedata
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data"

SEED = 42
VAL_RATIO = 0.10
ITEM_QA_TARGET = 1400          # 物品分类 QA 目标条数（其余为知识类 QA）
MAX_TOTAL = 2000               # 数据集总量上限
MIN_TOTAL = 500

CATEGORIES = ["可回收物", "有害垃圾", "厨余垃圾", "其他垃圾"]
BIG_ITEM = "大件垃圾"
ALEX_CAT = {1: "可回收物", 2: "有害垃圾", 4: "厨余垃圾", 8: "其他垃圾", 16: BIG_ITEM}
JHB_CAT = {"1": "厨余垃圾", "2": "其他垃圾", "3": "可回收物", "4": "有害垃圾"}

# 类别展示信息（颜色/别称依据 GB/T 19095-2019 与北京市目录）
CATEGORY_META = {
    "可回收物": {
        "alias": "",
        "bin": "蓝色可回收物垃圾桶",
        "tip": "投放前请保持清洁干燥，立体包装物请清空并压扁。",
    },
    "有害垃圾": {
        "alias": "",
        "bin": "红色有害垃圾桶",
        "tip": "请注意保持完整、密封投放，避免二次污染。",
    },
    "厨余垃圾": {
        "alias": "湿垃圾",
        "bin": "绿色厨余垃圾桶",
        "tip": "投放前请沥干水分，并去除包装袋。",
    },
    "其他垃圾": {
        "alias": "干垃圾",
        "bin": "灰色或黑色其他垃圾桶",
        "tip": "请装袋后投放。",
    },
}


# --------------------------------------------------------------------------
# 通用文本工具
# --------------------------------------------------------------------------
def tidy(s: str) -> str:
    """清理多余空白与标点前的空格，保证句末有标点。"""
    s = s.replace("\u3000", " ").replace("\xa0", " ")
    s = re.sub(r"[\u200b-\u200f\u202a-\u202e\ufeff]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([，。、；：！？）》】])", r"\1", s)
    s = re.sub(r"([（《【])\s+", r"\1", s)
    if s and s[-1] not in "。！？":
        s += "。"
    return s


def normalize_name(s: str) -> str:
    """归一化物品名称：NFC、去零宽字符、统一括号/空白。"""
    s = unicodedata.normalize("NFC", s or "")
    s = re.sub(r"[\u200b-\u200f\u202a-\u202e\ufeff]", "", s)
    s = s.replace("\u3000", " ").replace("\xa0", " ")
    s = s.replace("(", "（").replace(")", "）")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([，。、；：！？）》】])", r"\1", s)
    return s


def name_key(name: str) -> str:
    """用于去重/比对的 key：小写并去掉全部空白（'LED 灯' 与 'LED灯' 等价）。"""
    return re.sub(r"\s+", "", name.lower())


def join_fragments(parts: list[str]) -> str:
    """拼接 PDF 换行碎片：中文直接相连；两侧均为英文/数字时补一个空格。"""
    out = ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if out and re.search(r"[A-Za-z0-9]$", out) and re.match(r"[A-Za-z0-9]", p):
            out += " "
        out += p
    return out


# --------------------------------------------------------------------------
# 一、物品分类字典（两个 GitHub 数据源合并、清洗）
# --------------------------------------------------------------------------
# 部分网络数据把问句尾巴混进了物品名，做定向修复
REPAIR_SUFFIX_RE = re.compile(r"(属于什么垃圾|属于哪类垃圾|是什么垃圾|是那种垃圾|属于)$")
# 类别名称本身不是“物品”，不能用来出题
CATEGORY_WORDS = {
    "可回收物", "有害垃圾", "厨余垃圾", "其他垃圾", "湿垃圾", "干垃圾",
    "大件垃圾", "餐厨垃圾", "厨房垃圾", "易腐垃圾", "生活垃圾",
}
# 含繁体/异体字且与简体条目重复的噪声条目（如“電池”）
TRAD_CHARS = set("電機體燈舊紙張書鐘錶為與這個們來時說點兒膠")
VALID_NAME_RE = re.compile(r"^[\w\u4e00-\u9fff\s（）()/·\-.、：，]+$")


def load_raw_item_rows() -> list[dict]:
    """读取两个物品分类来源，展开 jihongboo 的别名，返回原始行列表。"""
    rows: list[dict] = []

    alex = json.loads((RAW / "alexayan_garbage" / "garbage.json").read_text(encoding="utf-8"))
    for x in alex:
        rows.append({
            "raw": x["name"],
            "cat": ALEX_CAT[int(x["category"])],
            "src": "alexayan/garbage.json",
            "is_alias": False,
        })

    jhb = json.loads(
        (RAW / "alexayan_garbage" / "datasource_github_jihongboo_data.json").read_text(encoding="utf-8")
    )["data"]
    for code, arr in jhb.items():
        cat = JHB_CAT[str(code)]
        for x in arr:
            rows.append({"raw": x["n"], "cat": cat, "src": "jihongboo/data.json", "is_alias": False})
            for al in re.split(r"[,，、;；]", x.get("a") or ""):
                if al.strip():
                    rows.append({"raw": al, "cat": cat, "src": "jihongboo/data.json(别名)", "is_alias": True})
    return rows


def clean_item_name(raw: str) -> tuple[str | None, str | None, str | None]:
    """
    清洗单个物品名。
    返回 (清洗后名称, 修复说明, 丢弃原因)；三者中名称与丢弃原因互斥。
    """
    name = normalize_name(raw)
    repaired_note = None
    if not name:
        return None, None, "empty_name"

    m = REPAIR_SUFFIX_RE.search(name)
    if m:
        fixed = name[: m.start()].strip()
        if not fixed:
            return None, None, "question_like_name"
        repaired_note = f"{name!r} -> {fixed!r}"
        name = fixed

    if re.search(r"[?？]", name) or "什么垃圾" in name or "哪种垃圾" in name:
        return None, repaired_note, "question_like_name"
    if name in CATEGORY_WORDS:
        return None, repaired_note, "category_word_not_item"
    if any(ch in TRAD_CHARS for ch in name):
        return None, repaired_note, "traditional_chinese_variant"
    if len(name) > 24:
        return None, repaired_note, "too_long"
    if not re.search(r"[\u4e00-\u9fffA-Za-z]", name):
        return None, repaired_note, "no_valid_chars"
    if not VALID_NAME_RE.match(name):
        return None, repaired_note, "invalid_chars"
    return name, repaired_note, None


def build_item_dictionary():
    """合并两个物品来源 -> 统一字典；返回 (字典, 统计信息)。"""
    rows = load_raw_item_rows()
    stats = Counter()
    repaired: list[str] = []
    dropped: dict[str, list[str]] = defaultdict(list)

    entries: dict[str, dict] = {}
    for row in rows:
        stats["raw_rows"] += 1
        name, note, reason = clean_item_name(row["raw"])
        if note:
            repaired.append(note)
        if reason:
            stats[f"drop::{reason}"] += 1
            dropped[reason].append(row["raw"])
            continue
        k = name_key(name)
        e = entries.setdefault(
            k, {"key": k, "names": Counter(), "cats": set(), "sources": set(), "is_alias": False}
        )
        e["names"][name] += 1
        e["cats"].add(row["cat"])
        e["sources"].add(row["src"])
        e["is_alias"] = e["is_alias"] or row["is_alias"]

    # 选定展示名：出现次数最多者优先，其次更短者
    for e in entries.values():
        e["name"] = sorted(e["names"].items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))[0][0]

    stats["unique_terms"] = len(entries)
    stats["repaired_names"] = len(repaired)
    stats["unique_keys_collapsed"] = stats["raw_rows"] - sum(stats["drop::" + r] for r in dropped) - len(entries)

    # 处理冲突与大件垃圾
    conflicts = []
    big_items = []
    pool: dict[str, list[dict]] = defaultdict(list)
    for e in entries.values():
        cats = e["cats"]
        if BIG_ITEM in cats:
            # 大件垃圾不属于生活垃圾四分类体系（见国标说明与漳州题库第273题），不用于四分类出题
            big_items.append(e["name"])
            continue
        if len(cats) > 1:
            conflicts.append({"name": e["name"], "cats": sorted(cats), "sources": sorted(e["sources"])})
            continue
        cat = next(iter(cats))
        if cat not in CATEGORIES:
            continue
        pool[cat].append({"name": e["name"], "key": e["key"], "sources": sorted(e["sources"])})

    for cat in pool:
        pool[cat].sort(key=lambda x: x["key"])

    meta = {
        "stats": stats,
        "repaired": repaired,
        "dropped": {k: v for k, v in dropped.items()},
        "conflicts_between_item_sources": sorted(conflicts, key=lambda x: x["name"]),
        "big_items_excluded": sorted(big_items),
        "duplicate_display_names": [
            {"name": e["name"], "variants": sorted(e["names"])}
            for e in entries.values()
            if len(e["names"]) > 1
        ],
    }
    return pool, meta


# --------------------------------------------------------------------------
# 二、知识类 QA 构造（FAQ / 国标速查表 / 概念 / 判断题 / 单选题）
# --------------------------------------------------------------------------
def make_example(task: str, instruction: str, output: str, input_: str = "", category: str = "") -> dict:
    return {
        "task": task,
        "group": task,
        "category": category,
        "instruction": tidy_question(instruction),
        "input": input_.strip(),
        "output": tidy(output),
    }


def tidy_question(q: str) -> str:
    q = q.replace("\u3000", " ")
    q = re.sub(r"[\u200b-\u200f\ufeff]", "", q)
    q = re.sub(r"\s+", " ", q).strip()
    q = re.sub(r"\s+([，。、；：！？）])", r"\1", q)
    return q


FAQ_CATEGORY_KEYWORDS = ["可回收物", "有害垃圾", "厨余垃圾", "其他垃圾", "下水道"]
CAT_VERB_RE = re.compile(r"(属于|投入|归入|投|为|是)(可回收物|有害垃圾|厨余垃圾|其他垃圾|湿垃圾|干垃圾)")


def infer_category_from_text(text: str) -> str:
    """
    从说明文字里推断主类别：取第一个未被否定的“属于/投入/归入 + 类别”。
    例如“不属于有害垃圾，属于其他垃圾” -> 其他垃圾；“属于其他垃圾，不是厨余垃圾” -> 其他垃圾。
    """
    for m in CAT_VERB_RE.finditer(text):
        prefix = text[max(0, m.start() - 3): m.start()]
        if "不" in prefix or "非" in prefix:
            continue
        cat = m.group(2)
        return {"湿垃圾": "厨余垃圾", "干垃圾": "其他垃圾"}.get(cat, cat)
    return ""

# FAQ 中部分条目的口语化写法不适合直接作问句，这里做展示名改写
FAQ_DISPLAY_OVERRIDES = {
    "塑料袋干净的": ["干净的塑料袋"],
    "塑料袋脏的": ["脏的塑料袋", "沾了油污的塑料袋"],
    "沾了油的": [],  # 合并进上一条
    "外卖餐盒洗干净了": ["清洗干净的外卖餐盒"],
    "快递塑料袋带胶带的": ["带胶带的快递塑料袋"],
    "旧衣服干净的": ["干净的旧衣服"],
    "旧衣服脏的": ["脏的旧衣服"],
    "被油污油漆污染的": [],  # 合并进上一条
}
# 解析里没有明确写出类别的条目，按原文语义补全
FAQ_ANSWER_OVERRIDES = {
    "电动车电池、铅酸电池": "含大量铅和硫酸，属于有害垃圾，必须交由有资质企业回收，以旧换新时商家会回收。",
}


def parse_faq(rng: random.Random) -> list[dict]:
    text = (RAW / "bochensu_assistant" / "05_faq.md").read_text(encoding="utf-8")
    templates = [
        "{item}属于什么垃圾？",
        "{item}属于哪一类垃圾？",
        "{item}是什么垃圾？",
        "{item}应该怎么分类投放？",
        "{item}属于哪类生活垃圾？",
    ]
    examples = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("- ") or "：" not in line:
            continue
        raw_items, expl = line[2:].split("：", 1)
        expl = expl.strip()
        if raw_items in FAQ_ANSWER_OVERRIDES:
            expl = FAQ_ANSWER_OVERRIDES[raw_items]
        raw_list = [x.strip() for x in re.split(r"[、,，;；]", raw_items) if x.strip()]

        display: list[str] = []
        question_form = None
        for it in raw_list:
            if it in FAQ_DISPLAY_OVERRIDES:
                display.extend(FAQ_DISPLAY_OVERRIDES[it])
            elif re.search(r"(属于什么垃圾|是什么垃圾|哪类垃圾)$", it):
                question_form = it + "？"
            else:
                display.append(it)

        if not any(k in expl for k in FAQ_CATEGORY_KEYWORDS):
            # 兜底：没有出现类别关键词的条目需要人工关注
            print(f"[WARN] FAQ explanation lacks category keyword: {raw_items} -> {expl}")

        single_expl = expl
        if single_expl.startswith("都属于"):
            single_expl = "属于" + single_expl[len("都属于"):]

        if question_form:
            examples.append(make_example("faq", question_form, expl))
            continue
        inferred_cat = infer_category_from_text(expl)
        if not inferred_cat:
            print(f"[WARN] 无法从 FAQ 解析推断类别: {raw_items} -> {expl}")
        for item in display:
            q = rng.choice(templates).format(item=item)
            ex = make_example("faq", q, single_expl, category=inferred_cat)
            ex["claims"] = [(item, inferred_cat, True)] if inferred_cat else []
            examples.append(ex)
    return examples


def parse_standard_table(rng: random.Random) -> list[dict]:
    """解析 00_national_standard.md 中的『易混淆物品速查』表格。"""
    text = (RAW / "bochensu_assistant" / "00_national_standard.md").read_text(encoding="utf-8")
    in_table = False
    templates = ["{item}属于什么垃圾？", "{item}属于哪一类垃圾？", "{item}是什么垃圾？"]
    examples = []
    for line in text.splitlines():
        if line.startswith("## ") and "易混淆物品速查" in line:
            in_table = True
            continue
        if not in_table or not line.strip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3 or set(cells[0]) <= set("-: ") or cells[0] == "物品":
            continue
        items, cat, note = cells[0], cells[1], cells[2]
        note = tidy(note)
        for item in split_top_level(items):
            if cat in CATEGORIES:
                answer = f"{item}属于{cat}。{note}"
            elif "下水道" in cat:
                answer = f"{item}不属于生活垃圾四分类，应{cat}，{note.rstrip('。')}。"
                cat = ""
            else:
                print(f"[WARN] unknown table category: {cat}")
                continue
            q = rng.choice(templates).format(item=item)
            ex = make_example("table", q, answer, category=cat)
            ex["claims"] = [(item, cat, True)] if cat else []  # 用于和物品字典做一致性校验
            examples.append(ex)
    return examples


def split_top_level(s: str) -> list[str]:
    """按顿号切分，但忽略括号内的顿号（如 '大骨头（猪骨、牛骨）'）。"""
    out, cur, depth = [], "", 0
    for ch in s:
        if ch in "（(":
            depth += 1
        elif ch in "）)":
            depth = max(0, depth - 1)
        if ch == "、" and depth == 0:
            if cur.strip():
                out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def parse_standard_concepts() -> list[dict]:
    """从国标文档中抽取：四分类体系、每类定义、每类投放规范。"""
    text = (RAW / "bochensu_assistant" / "00_national_standard.md").read_text(encoding="utf-8")
    examples = [
        make_example(
            "concept",
            "生活垃圾分为哪几类？分别投入什么颜色的垃圾桶？",
            "生活垃圾实行四分类：可回收物（蓝色桶）、有害垃圾（红色桶）、厨余垃圾/湿垃圾（绿色桶）、"
            "其他垃圾/干垃圾（灰色或黑色桶）。",
        )
    ]
    head_re = re.compile(r"^##\s+[一二三四]、\s*(\S+?)（(.+?)）\s*$")
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        m = head_re.match(lines[i])
        if not m:
            i += 1
            continue
        label = m.group(1).strip()
        i += 1
        block = []
        while i < len(lines) and not lines[i].startswith("## "):
            block.append(lines[i])
            i += 1
        # 定义
        for ln in block:
            if ln.strip().startswith("定义："):
                defn = tidy(ln.strip()[len("定义："):].strip())
                examples.append(make_example("concept", f"{label}的定义是什么？", f"{label}是指{defn}"))
                break
        # 投放规范
        bullets = []
        in_spec = False
        for ln in block:
            s = ln.strip()
            if s.startswith("### "):
                in_spec = "投放规范" in s
                continue
            if in_spec and s.startswith("- "):
                bullets.append(s[2:].strip().rstrip("。；;"))
        if bullets:
            answer = "；".join(bullets) + "。"
            examples.append(make_example("concept", f"投放{label}时有哪些注意事项？", answer))
    return examples


def extract_tf_claim(stmt: str, is_correct: bool):
    """
    从单句判断题中抽取类别断言，用于与物品字典做一致性校验。
    返回 (物品, 类别, 是否属于该类) 或 None。
    仅处理形如“X是/属于/为Y垃圾”或“X不是/不属于Y垃圾”的完整单句，避免复合句误判。
    """
    m = re.match(r"^(.+?)(不属于|不是|属于|是|为)(可回收物|有害垃圾|厨余垃圾|其他垃圾|湿垃圾|干垃圾)。?$", stmt)
    if not m:
        return None
    subj, verb, cat = m.group(1).strip(), m.group(2), m.group(3)
    cat = {"湿垃圾": "厨余垃圾", "干垃圾": "其他垃圾"}.get(cat, cat)
    positive = verb in ("属于", "是", "为")
    belongs = positive == is_correct
    return (subj, cat, belongs)


def parse_zhangzhou_tf(rng: random.Random) -> list[dict]:
    """解析漳州市政府《垃圾分类知识判断题》题库（pdftotext -raw 输出）。"""
    path = RAW / "gov_questionbanks" / "zhangzhou_true_false_raw.txt"
    text = path.read_text(encoding="utf-8").replace("\f", "\n")
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    rec_no = re.compile(r"^(\d{1,3})(?:\s+(.*))?$")
    ans_re = re.compile(r"(?:^|\s)(正确|错误)(?:\s+(.*))?$")

    recs, cur, expected = [], None, 1

    def feed(rec, s):
        s = s.strip()
        if not s:
            return
        if rec["answer"] is None:
            am = ans_re.search(s)
            if am:
                if s[: am.start()].strip():
                    rec["stmt"].append(s[: am.start()].strip())
                rec["answer"] = am.group(1)
                if am.group(2):
                    rec["expl"].append(am.group(2).strip())
            else:
                rec["stmt"].append(s)
        else:
            rec["expl"].append(s)

    for ln in lines:
        m = rec_no.match(ln)
        if m and int(m.group(1)) == expected and (cur is None or cur["answer"] is not None):
            if cur is not None:
                recs.append(cur)
            cur = {"no": expected, "stmt": [], "answer": None, "expl": []}
            expected += 1
            feed(cur, m.group(2) or "")
            continue
        if cur is not None:
            feed(cur, ln)
    if cur is not None:
        recs.append(cur)

    if [r["no"] for r in recs] != list(range(1, len(recs) + 1)):
        raise RuntimeError("判断题题号不连续，解析失败")
    bad = [r["no"] for r in recs if not r["answer"] or not r["stmt"] or not r["expl"]]

    templates = [
        "判断正误并说明理由：{stmt}",
        "请判断下列说法是否正确，并说明理由：{stmt}",
        "下列关于垃圾分类的说法是否正确？请说明理由：{stmt}",
    ]
    examples = []
    seen_stmts: set[str] = set()
    dup_stmts: list[str] = []
    for r in recs:
        if r["no"] in bad:
            print(f"[WARN] TF record #{r['no']} incomplete, skipped")
            continue
        stmt = tidy(join_fragments(r["stmt"]))
        expl = tidy(join_fragments(r["expl"]))
        expl = expl.replace("属于是", "属于")  # 题库原文笔误
        # 原题库存在 9 条题干完全重复的题目（解析略有不同），按题干去重保留首次出现的
        stmt_key = re.sub(r"[。！？]$", "", stmt)
        if stmt_key in seen_stmts:
            dup_stmts.append(stmt_key)
            continue
        seen_stmts.add(stmt_key)
        q = rng.choice(templates).format(stmt=stmt_key)
        out = f"{r['answer']}。{expl}"
        ex = make_example("tf", q, out)
        ex["claims"] = [extract_tf_claim(stmt_key, r["answer"] == "正确")]
        ex["claims"] = [c for c in ex["claims"] if c]
        examples.append(ex)
    examples[0]["_meta"] = {
        "total_parsed": len(recs),
        "bad": bad,
        "duplicate_statements_removed": len(dup_stmts),
        "duplicate_statements": dup_stmts,
    }
    return examples


def parse_gxfc_single_choice(rng: random.Random) -> list[dict]:
    """解析防城港市政府《生活垃圾分类知识问答题目》docx 中的 30 道单选题。"""
    W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    z = zipfile.ZipFile(RAW / "gov_questionbanks" / "gxfc_knowledge_qa.docx")
    root = ET.fromstring(z.read("word/document.xml"))
    paras = []
    for p in root.iter(W + "p"):
        t = "".join(n.text or "" for n in p.iter(W + "t")).strip()
        if t:
            paras.append(t)

    head_re = re.compile(r"^(\d+)、(.+?)\s*[（(]([A-D])[）)]\s*$")
    # 个别选项的表述整理
    option_text_override = {"20": "将残余食物和外卖盒分别投放"}

    recs = []
    i = 0
    while i < len(paras):
        m = head_re.match(paras[i])
        if not m:
            i += 1
            continue
        no, q, ans = m.group(1), m.group(2), m.group(3)
        j = i + 1
        opt_lines = []
        while j < len(paras) and not paras[j].startswith("【解析】"):
            opt_lines.append(paras[j])
            j += 1
        expl = ""
        if j < len(paras):
            expl = re.sub(r"^【解析】[：:]\s*", "", paras[j])
            j += 1
        recs.append((no, q, ans, opt_lines, expl))
        i = j

    def parse_options(text: str) -> dict[str, str]:
        pos, marks = 0, []
        for L in "ABCD":
            mm = re.search(r"(?:^|\s)" + L + r"(?=\s|[^\x00-\x7f])", text[pos:])
            if not mm:
                return {}
            start = pos + mm.start()
            end = pos + mm.end()
            marks.append((L, start, end))
            pos = end
        opts = {}
        for k, (L, s, e) in enumerate(marks):
            end = marks[k + 1][1] if k + 1 < len(marks) else len(text)
            opts[L] = text[e:end].strip().strip(";；,，")
        return opts

    examples = []
    for no, q, ans, opt_lines, expl in recs:
        q = re.sub(r"\s+", " ", q).strip()
        if not q.endswith(("？", "?")):
            q += "？"
        expl = tidy(expl)
        opts = parse_options(" ".join(opt_lines))
        if opts and ans in opts:
            opt_text = option_text_override.get(no, opts[ans])
            out = f"答案：{ans}（{opt_text}）。{expl}"
        else:
            # 原文档该题未列出选项（如第10、14、15题），只给解析
            out = expl
        ex = make_example("single_choice", q, out)
        ex["claims"] = []
        m2 = re.match(r"^(.+?)(?:属于|是)(?:哪|什么)", q)
        if m2 and opts and ans in opts and opts[ans] in CATEGORIES:
            ex["claims"].append((m2.group(1).strip(), opts[ans], True))
        examples.append(ex)
    examples[0]["_meta"] = {"total_parsed": len(recs)}
    return examples


# --------------------------------------------------------------------------
# 三、物品分类 QA 生成
# --------------------------------------------------------------------------
ITEM_QTEMPLATES = [
    "{name}属于什么垃圾？",
    "{name}属于哪一类垃圾？",
    "{name}是什么垃圾？",
    "{name}属于可回收物、有害垃圾、厨余垃圾还是其他垃圾？",
    "按照生活垃圾分类标准，{name}属于哪一类？",
    "{name}应该投放到哪个垃圾桶？",
    "{name}应该扔进哪个颜色的垃圾桶？",
    "扔{name}时，应该投入哪种颜色的垃圾桶？",
    "{name}应该如何分类投放？",
    "{name}属于哪类生活垃圾？",
]
ITEM_INPUT_TEMPLATES = [
    ("请判断以下物品属于哪一类生活垃圾：", "{name}"),
    ("请根据生活垃圾分类标准，判断下列物品属于哪一类垃圾：", "{name}"),
    ("下列物品应该投入哪种颜色的垃圾桶？", "{name}"),
    ("请对以下物品进行垃圾分类：", "{name}"),
]


def item_answer(name: str, cat: str) -> str:
    meta = CATEGORY_META[cat]
    alias = f"（{meta['alias']}）" if meta["alias"] else ""
    return f"{name}属于{cat}{alias}，应投入{meta['bin']}。{meta['tip']}"


def sample_items(pool: dict[str, list[dict]], target: int, rng: random.Random) -> list[dict]:
    """分层抽样：有害垃圾条目较少，全部保留；其余三类按池子大小等比例分配。"""
    selected: list[dict] = []
    hazard = list(pool["有害垃圾"])
    rng.shuffle(hazard)
    if len(hazard) > target:
        hazard = hazard[:target]
    for e in hazard:
        selected.append({"name": e["name"], "key": e["key"], "cat": "有害垃圾", "sources": e["sources"]})

    others = [c for c in CATEGORIES if c != "有害垃圾"]
    remaining = target - len(hazard)
    total_other = sum(len(pool[c]) for c in others)
    alloc = {c: int(remaining * len(pool[c]) / total_other) for c in others}
    # 余数补给可回收物
    short = remaining - sum(alloc.values())
    if short:
        alloc["可回收物"] += short

    for c in others:
        cand = list(pool[c])
        rng.shuffle(cand)
        for e in sorted(cand[: alloc[c]], key=lambda x: x["key"]):
            selected.append({"name": e["name"], "key": e["key"], "cat": c, "sources": e["sources"]})
    return selected


def build_item_examples(selected: list[dict], rng: random.Random, used_questions: set) -> list[dict]:
    examples = []
    for e in selected:
        name, cat = e["name"], e["cat"]
        answer = item_answer(name, cat)
        # 30% 左右的样本使用 input 字段承载物品名，其余直接提问
        if rng.random() < 0.30:
            inst_t, inp_t = rng.choice(ITEM_INPUT_TEMPLATES)
            inst, inp = inst_t, inp_t.format(name=name)
            key = (inst, inp)
            if key in used_questions:
                inst, inp = "请判断以下物品属于哪一类生活垃圾：", name
        else:
            inst, inp = None, ""
            # 依次尝试不同问法，避免与已有问题（如 FAQ）重复
            choices = list(ITEM_QTEMPLATES)
            rng.shuffle(choices)
            for t in choices:
                q = t.format(name=name)
                if (q, "") not in used_questions:
                    inst = q
                    break
            if inst is None:
                inst = "请判断以下物品属于哪一类生活垃圾："
                inp = name
            key = (inst, inp)
        used_questions.add((inst, inp))
        examples.append(
            make_example(f"item-{cat}", inst, answer, input_=inp, category=cat)
        )
        examples[-1]["group"] = f"物品分类-{cat}"
        examples[-1]["_item_key"] = e["key"]
    return examples


# --------------------------------------------------------------------------
# 四、一致性校验 & 划分 & 输出
# --------------------------------------------------------------------------
def knowledge_conflict_filter(pool: dict[str, list[dict]], examples: list[dict], meta: dict):
    """知识条目与物品字典类别不一致时，以知识条目（有原文依据）为准，从物品池剔除该词。"""
    claims: dict[str, list[tuple[str, str, bool, str]]] = defaultdict(list)
    for ex in examples:
        for item, cat, belongs in ex.get("claims", []):
            claims[name_key(item)].append((item, cat, belongs, f"{ex['task']}: {ex['instruction']}"))

    removed = []
    for cat in CATEGORIES:
        keep = []
        for e in pool[cat]:
            hit = None
            for item, c_cat, belongs, c_src in claims.get(e["key"], []):
                if (belongs and c_cat != cat) or ((not belongs) and c_cat == cat):
                    hit = (item, c_cat, belongs, c_src)
                    break
            if hit:
                item, c_cat, belongs, c_src = hit
                removed.append({
                    "name": e["name"],
                    "dict_cat": cat,
                    "doc_cat": c_cat if belongs else f"非{c_cat}",
                    "doc_evidence": c_src,
                })
                continue
            keep.append(e)
        pool[cat] = keep
    return removed


def stratified_split(examples: list[dict], val_ratio: float, rng: random.Random):
    by_group = defaultdict(list)
    for ex in examples:
        by_group[ex["group"]].append(ex)
    train, val = [], []
    for g in sorted(by_group):
        items = by_group[g]
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_ratio))) if len(items) > 1 else 0
        val.extend(items[:n_val])
        train.extend(items[n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def public_record(ex: dict) -> dict:
    """输出到 JSONL 时只保留 instruction / input / output 三个字段。"""
    return {"instruction": ex["instruction"], "input": ex["input"], "output": ex["output"]}


def write_jsonl(path: Path, rows: list[dict]):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(public_record(r), ensure_ascii=False) + "\n")


def main():
    rng = random.Random(SEED)
    print("== 1. 合并/清洗物品分类字典 ==")
    pool, meta = build_item_dictionary()
    for c in CATEGORIES:
        print(f"  {c}: {len(pool[c])} 条")
    print(f"  大件垃圾(排除): {len(meta['big_items_excluded'])} 条; 来源间冲突(排除): {len(meta['conflicts_between_item_sources'])} 条")

    print("== 2. 构造知识类 QA ==")
    faq = parse_faq(rng)
    table = parse_standard_table(rng)
    concepts = parse_standard_concepts()
    tf = parse_zhangzhou_tf(rng)
    meta_tf = tf[0].pop("_meta", {})
    sc = parse_gxfc_single_choice(rng)
    meta_sc = sc[0].pop("_meta", {})
    print(f"  FAQ: {len(faq)}, 速查表: {len(table)}, 概念/规范: {len(concepts)}, 判断题: {len(tf)}, 单选题: {len(sc)}")

    # 文档类知识与物品字典一致性校验
    removed_by_docs = knowledge_conflict_filter(pool, table + faq + tf + sc, meta)
    if removed_by_docs:
        print(f"  按文档口径剔除的物品字典冲突条目: {len(removed_by_docs)}")
        for r in removed_by_docs:
            print("   -", r["name"], r["dict_cat"], "->", r["doc_cat"])

    print("== 3. 生成物品分类 QA ==")
    knowledge = faq + table + concepts + tf + sc
    item_target = min(ITEM_QA_TARGET, MAX_TOTAL - len(knowledge))
    selected = sample_items(pool, item_target, rng)
    used_questions = {(ex["instruction"], ex["input"]) for ex in knowledge}
    item_examples = build_item_examples(selected, rng, used_questions)

    # 最终去重（按 instruction+input 精确文本）
    all_examples = knowledge + item_examples
    seen, deduped, dropped_dup = set(), [], []
    for ex in all_examples:
        k = (ex["instruction"], ex["input"])
        if k in seen:
            dropped_dup.append(ex["instruction"])
            continue
        seen.add(k)
        deduped.append(ex)

    print("== 4. 划分 train/val ==")
    train, val = stratified_split(deduped, VAL_RATIO, rng)
    total = len(deduped)
    assert MIN_TOTAL <= total <= MAX_TOTAL, f"数据总量 {total} 不在 {MIN_TOTAL}~{MAX_TOTAL} 范围"

    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT / "train.jsonl", train)
    write_jsonl(OUT / "val.jsonl", val)

    # ---- 统计 ----
    group_counts = Counter(ex["group"] for ex in deduped)
    split_group = {
        "train": dict(sorted(Counter(ex["group"] for ex in train).items())),
        "val": dict(sorted(Counter(ex["group"] for ex in val).items())),
    }
    item_sel = Counter(ex["category"] for ex in item_examples)
    status = Counter()
    for ex in deduped:
        status[ex["task"]] += 1

    stats = {
        "build_date": date.today().isoformat(),
        "seed": SEED,
        "val_ratio": VAL_RATIO,
        "total": total,
        "train": len(train),
        "val": len(val),
        "by_group": dict(sorted(group_counts.items())),
        "by_split_group": split_group,
        "item_pool_after_cleaning": {c: len(pool[c]) for c in CATEGORIES},
        "item_selected": dict(item_sel),
        "task_counts": dict(status),
        "dropped_duplicate_questions": len(dropped_dup),
        "item_dictionary": {
            "raw_rows": meta["stats"]["raw_rows"],
            "unique_terms": meta["stats"]["unique_terms"],
            "repaired_names": meta["stats"]["repaired_names"],
            "drop_by_reason": {k.replace("drop::", ""): len(v) for k, v in sorted(meta["dropped"].items())},
            "conflicts_between_item_sources": len(meta["conflicts_between_item_sources"]),
            "big_items_excluded": len(meta["big_items_excluded"]),
            "conflicts_removed_by_docs": len(removed_by_docs),
        },
        "parsers": {"zhangzhou_tf": meta_tf, "gxfc_single_choice": meta_sc},
    }
    (OUT / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 报告 ----
    lines = []
    lines.append("# 垃圾分类指令微调数据集构建报告\n")
    lines.append(f"构建日期：{stats['build_date']} ｜ 随机种子：{SEED} ｜ 验证集比例：{VAL_RATIO:.0%}\n")
    lines.append("## 数据源\n")
    lines.append("| 来源 | 原始文件 | 用途 |\n|---|---|---|")
    lines.append("| [alexayan/garbage-classification-data](https://github.com/alexayan/garbage-classification-data) | `garbage.json`（3986 条物品-类别） | 物品分类 QA |")
    lines.append("| 同上（聚合的 jihongboo 数据） | `datasource_github_jihongboo/data.json`（2546 条+别名） | 物品分类 QA（含别名） |")
    lines.append("| [bochensu0-web/garbage-classification-assistant](https://github.com/bochensu0-web/garbage-classification-assistant) | `llm_service/data/raw/05_faq.md` | FAQ 知识问答 |")
    lines.append("| 同上 | `llm_service/data/raw/00_national_standard.md`（依据 GB/T 19095-2019） | 易混淆速查表 + 四分类定义/投放规范问答 |")
    lines.append("| 漳州市人民政府公开题库 | `zhangzhou_true_false.pdf`（275 题，pdftotext 抽取为 `zhangzhou_true_false_raw.txt`） | 判断正误 QA |")
    lines.append("| 防城港市人民政府公开题库 | `gxfc_knowledge_qa.docx`（30 题） | 单选题 QA |")
    lines.append("")
    lines.append("## 清洗与构造规则\n")
    lines.append("- 名称归一化：NFC、去零宽字符、统一中英文括号、合并多余空白；去重 key 为小写且去空白（`LED 灯`=`LED灯`）。")
    lines.append("- 修复混入问句尾巴的名称（如“泡沫箱属于什么垃圾”→“泡沫箱”），共 {r} 条。".format(r=meta["stats"]["repaired_names"]))
    lines.append("- 丢弃类别词本身（如“有害垃圾”“干垃圾”）、含繁体字重复项（如“電池”）、乱码/无有效字符等噪声，明细见下表。")
    lines.append("- 两个物品来源类别冲突（如“开心果壳”一源为厨余、一源为其他）时不做猜测，直接从物品池剔除并记录。")
    lines.append("- 大件垃圾（沙发、床垫等 {n} 条）不属于四分类体系，不用于物品分类出题。".format(n=len(meta["big_items_excluded"])))
    lines.append("- 漳州判断题原题库共 275 题，其中 {n} 条题干完全重复，按题干去重保留首次出现。".format(n=meta_tf.get("duplicate_statements_removed", 0)))
    lines.append("- 文档口径（FAQ / 国标速查表）与物品字典冲突时以文档为准，并从物品池剔除冲突词。")
    lines.append("- 知识类问题与物品问题按 `instruction+input` 精确去重（剔除 {n} 条重复问题）。".format(n=len(dropped_dup)))
    lines.append("- 分层抽样：有害垃圾全部保留，其余三类按池子大小等比例抽样；按任务分组分层划分训练/验证集。")
    lines.append("")
    lines.append("## 数据量统计\n")
    lines.append(f"- 总计 **{total}** 条：训练集 {len(train)} 条，验证集 {len(val)} 条。\n")
    lines.append("| 任务分组 | 训练集 | 验证集 | 合计 |\n|---|---:|---:|---:|")
    for g, n in sorted(group_counts.items()):
        lines.append(f"| {g} | {split_group['train'].get(g, 0)} | {split_group['val'].get(g, 0)} | {n} |")
    lines.append("")
    lines.append("### 物品分类抽样（按类别）\n")
    lines.append("| 类别 | 清洗后物品池 | 抽样入集 |\n|---|---:|---:|")
    for c in CATEGORIES:
        lines.append(f"| {c} | {len(pool[c])} | {item_sel.get(c, 0)} |")
    lines.append("")
    dd = stats["item_dictionary"]["drop_by_reason"]
    lines.append("### 物品名清洗丢弃统计\n")
    lines.append("| 原因 | 条数 |\n|---|---:|")
    for k, v in dd.items():
        lines.append(f"| {k} | {v} |")
    lines.append("")
    for reason, names in sorted(meta["dropped"].items()):
        if names:
            lines.append(f"- 丢弃（{reason}）：" + "、".join(str(x) for x in names))
    lines.append("")
    if meta["repaired"]:
        lines.append("修复的名称：" + "；".join(meta["repaired"]) + "\n")
    lines.append(f"### 来源间类别冲突（已剔除，共 {len(meta['conflicts_between_item_sources'])} 条）\n")
    lines.append(", ".join(f"{c['name']}({'/'.join(c['cats'])})" for c in meta["conflicts_between_item_sources"]) + "\n")
    if removed_by_docs:
        lines.append(f"### 文档口径剔除（共 {len(removed_by_docs)} 条）\n")
        for r in removed_by_docs:
            lines.append(f"- {r['name']}：字典={r['dict_cat']}，文档={r['doc_cat']}（{r['doc_evidence']}）")
        lines.append("")
    if dropped_dup:
        lines.append(f"### 重复问题（已去重 {len(dropped_dup)} 条）\n")
        lines.append("；".join(dropped_dup[:50]) + ("……" if len(dropped_dup) > 50 else "") + "\n")
    (OUT / "cleaning_report.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"== 完成: total={total} (train={len(train)}, val={len(val)}) ==")
    print("分组统计:", dict(sorted(group_counts.items())))
    print("物品抽样:", dict(item_sel))
    print("输出: data/train.jsonl, data/val.jsonl, data/dataset_stats.json, data/cleaning_report.md")


if __name__ == "__main__":
    main()
