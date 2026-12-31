# Qwen2.5-3B-Instruct 垃圾分类问答 QLoRA 微调


项目在 **RTX 4060 Ti 8GB** 消费级显卡上，使用 **QLoRA（4bit NF4）** 对 `Qwen2.5-3B-Instruct` 做中文**垃圾分类问答**指令微调，并完成微调前后对比评估。

> 本项目由 Claude Code 协助完成。

## 一、目录结构

```
Qwen fine-tuning/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                              # 网上下载的原始数据（未改动）
│   │   ├── alexayan_garbage/             # garbage.json / jihongboo data.json 等
│   │   ├── bochensu_assistant/           # 05_faq.md / 00_national_standard.md
│   │   └── gov_questionbanks/            # 漳州判断题 PDF(+raw txt)、防城港单选题 docx
│   ├── train.jsonl                       # 1649 条训练数据
│   ├── val.jsonl                         # 185 条验证数据
│   ├── eval_questions.json               # 41 题评估小题集（含 gold 标注）
│   ├── dataset_stats.json                # 数据集统计
│   └── cleaning_report.md                # 数据源与清洗报告
├── scripts/
│   ├── build_dataset.py                  # 数据清洗 + 构造 QA + 划分
│   ├── make_eval_set.py                  # 生成评估小题集
│   ├── train_qlora.py                    # QLoRA 微调
│   ├── infer.py                          # 基座 / 微调模型推理
│   ├── chat.py                           # 交互式问答演示（可手动选择微调前/后权重）
│   └── evaluate_results.py               # loss 曲线 + 自动评分 + 对比表
├── models/Qwen2.5-3B-Instruct/           # 基座模型（ModelScope 下载，~6.2GB，不入库）
├── outputs/qwen2.5-3b-qlora/             # 训练产物（本地生成，不入库）
│   ├── final_adapter/                    # 最终 LoRA adapter（~120MB）
│   ├── checkpoint-260/ checkpoint-312/   # 训练过程 checkpoint
│   └── trainer_state.json
├── results/
│   ├── loss_curves.png                   # 训练/验证 loss 曲线
│   ├── loss_curve_data.json
│   ├── training_log.json / training_summary.json / trainer_state.json
│   ├── baseline_answers.json             # 微调前（基座）41 题回答
│   ├── finetuned_answers.json            # 微调后 41 题回答
│   ├── comparison.md                     # 逐题前后对比 + 自动评分汇总
│   ├── score_summary.json
│   └── analysis.md                       # 定性分析
└── .venv/                                # 虚拟环境（Python 3.12，不入库）
```

> 基座模型、LoRA adapter 与训练 checkpoint 体积较大，不纳入版本库；按下文命令即可重新下载模型并训练复现（8GB 显存约 21 分钟）。

## 二、环境

- Windows 11，Python 3.12.4，NVIDIA RTX 4060 Ti 8GB（驱动 CUDA 13.4，支持 bf16）
- 关键版本（见 `requirements.txt`）：`torch 2.9.1+cu128`、`transformers 5.27.1`、`peft 0.22.0`、`accelerate 1.16.0`、`datasets 5.2.0`、`bitsandbytes 0.51.0`、`modelscope 1.40.3`

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip
# torch：官方源较慢，使用南京大学镜像（cu128）
.venv/Scripts/python.exe -m pip install "torch==2.9.1+cu128" \
  --index-url https://mirror.nju.edu.cn/pytorch/whl/cu128 --extra-index-url https://pypi.org/simple
.venv/Scripts/python.exe -m pip install transformers==5.27.1 peft==0.22.0 accelerate==1.16.0 \
  datasets==5.2.0 bitsandbytes==0.51.0 matplotlib==3.11.2 modelscope==1.40.3
```

> 说明：`huggingface.co` 不可直连，模型从 **ModelScope** 下载；`transformers 5.x` 下加载模型需 `use_kernels=False`（否则会尝试加载 liger-kernels 并因缺少 triton 报错），聊天模板 `tokenize=True` 需 `return_dict=False`。

## 三、数据构建

```bash
python scripts/build_dataset.py
```

数据来源（全部公开网络来源，详见 `data/cleaning_report.md`）：

| 来源 | 原始文件 | 用途 |
|---|---|---|
| GitHub [alexayan/garbage-classification-data](https://github.com/alexayan/garbage-classification-data) | `garbage.json`（3986 条） + jihongboo `data.json`（2546 条+别名） | 物品分类 QA |
| GitHub [bochensu0-web/garbage-classification-assistant](https://github.com/bochensu0-web/garbage-classification-assistant) | `05_faq.md`、`00_national_standard.md`（依据 GB/T 19095-2019） | FAQ、易混淆速查表、定义/投放规范 |
| 漳州市人民政府公开题库 | `zhangzhou_true_false.pdf`（275 题，pdftotext 转 txt） | 判断正误 QA |
| 防城港市人民政府公开题库 | `gxfc_knowledge_qa.docx`（30 题） | 单选题 QA |

清洗要点：名称归一化/去重（`LED 灯`=`LED灯`）、修复混入的问句尾巴（3 条）、丢弃类别词/繁体重复项等噪声、
剔除两个物品源类别冲突的 32 条和大件垃圾 33 条、文档口径与字典冲突的 16 条以文档为准、
漳州题库 9 条重复题干去重、按 `instruction+input` 精确去重 10 条、分层抽样并分层划分。

输出（共 **1834** 条）：

| 分组 | 训练集 | 验证集 | 合计 |
|---|---:|---:|---:|
| 物品分类-其他垃圾 | 405 | 45 | 450 |
| 物品分类-可回收物 | 356 | 40 | 396 |
| 物品分类-厨余垃圾 | 293 | 33 | 326 |
| 物品分类-有害垃圾 | 205 | 23 | 228 |
| 判断正误 | 239 | 27 | 266 |
| FAQ | 93 | 10 | 103 |
| 单选题 | 26 | 3 | 29 |
| 易混淆速查表 | 24 | 3 | 27 |
| 概念/规范 | 8 | 1 | 9 |
| **合计** | **1649** | **185** | **1834** |

字段严格为 `{"instruction", "input", "output"}`：
```json
{"instruction": "请判断以下物品属于哪一类生活垃圾：", "input": "包裹着鸡蛋壳的餐巾纸", "output": "包裹着鸡蛋壳的餐巾纸属于其他垃圾（干垃圾），应投入灰色或黑色其他垃圾桶。请装袋后投放。"}
```

## 四、模型下载

```bash
python -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen2.5-3B-Instruct', local_dir='models/Qwen2.5-3B-Instruct')"
```

## 五、QLoRA 微调

```bash
python scripts/train_qlora.py --smoke_test   # 可选：32 样本 4 步冒烟测试
python scripts/train_qlora.py                # 正式训练
```

8GB 显存适配与超参：

| 项目 | 设置 |
|---|---|
| 量化 | bitsandbytes 4bit NF4 + 双重量化，compute dtype bf16，`load_in_4bit=True` |
| LoRA | r=16, alpha=32, dropout=0.05, target_modules=q/k/v/o/gate/up/down_proj（可训练 29.93M，占 0.96%） |
| 显存优化 | `gradient_checkpointing=True`（`use_reentrant=False`）、`max_length=512`、batch=2 + 梯度累积 8（等效 16） |
| 优化器/调度 | `paged_adamw_8bit`，lr=2e-4，cosine，warmup=15 步，3 epochs，共 312 步 |
| 评估/保存 | 每 52 步评估一次，save_total_limit=2 |
| loss 计算 | 仅对 assistant 回答部分计算 loss（prompt 标签置 -100） |
| 实际占用 | 峰值显存 allocated 4.34GB / reserved 4.78GB；训练耗时 1254.6s（约 21 分钟） |

token 长度：样本平均 69 tokens，最大 171，`max_length=512` 下无截断。

## 六、评估

```bash
python scripts/make_eval_set.py          # 生成 41 题评估小题集
python scripts/infer.py --adapter "" --questions data/eval_questions.json --output results/baseline_answers.json
python scripts/infer.py --adapter outputs/qwen2.5-3b-qlora/final_adapter --questions data/eval_questions.json --output results/finetuned_answers.json
python scripts/evaluate_results.py       # loss 曲线 + 自动评分 + comparison.md
```

结果：

| 模型 | 总体 | 物品分类 | 判断正误 | 单选题 | 知识问答 |
|---|---|---|---|---|---|
| 微调前（基座，4bit） | 20/39 (51.3%) | 9/20 (45.0%) | 5/8 (62.5%) | 2/3 (66.7%) | 4/8 (50.0%) |
| 微调后（QLoRA） | 30/39 (76.9%) | 18/20 (90.0%) | 5/8 (62.5%) | 2/3 (66.7%) | 5/8 (62.5%) |

- 验证 loss：step 52/104/156/208/260/312 = 0.2525 / 0.1950 / 0.1712 / **0.1589** / 0.1931 / 0.1877
- 详细对比：`results/comparison.md`；定性分析：`results/analysis.md`；曲线：`results/loss_curves.png`
- 自动评分为关键词/规则粗判，仅供量化参考；定性结论以 `results/analysis.md` 为准。

## 七、交互式问答演示

```bash
python scripts/chat.py                     # 启动后按菜单选择权重：1=微调前（基座） 2=微调后（LoRA adapter）
python scripts/chat.py --mode base         # 直接使用微调前权重
python scripts/chat.py --mode finetuned    # 直接使用微调后权重
python scripts/chat.py --mode finetuned --question "香蕉皮属于什么垃圾？"   # 单次问答
```

交互模式下直接输入垃圾分类问题回车即可（输入 `exit` / `quit` / `q` / `退出` 结束）。
每次启动可选择微调前或微调后的权重，方便直观对比两者的回答差异。

## 许可证

本项目基于 [MIT License](LICENSE) 开源。


