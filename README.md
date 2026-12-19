# 基于特征化网络流量和机器学习的电信网络威胁检测

本仓库为浙江大学《计算机网络》课程期末项目仓库，选题为“基于特征化网络流量和机器学习的电信网络威胁检测”。

项目使用课程提供的电信网络告警数据，根据通信记录判断告警是否对应真实攻击。实验比较了不同流量特征和分类模型在同日、相邻日及跨采集期场景下的检测性能与计算开销，并研究了人工复核名额有限时的告警排序方法。

[项目报告（PDF）](report/report.pdf) · [报告正文（Markdown）](report/report.md) · [科研配图](report/figures.pdf) · [实验结果](experiments/results/) · [课程要求](references/实验要求-网络威胁检测方法.docx)

## 仓库结构

```text
telecom-threat-detection/
├── README.md                  项目说明与复现方法
├── AGENTS.md                  Agent 协作指南
├── report/
│   ├── report.md              报告正文、图表及参考文献的编辑源文件
│   ├── report.pdf             完整报告
│   ├── figures.pdf            科研配图合集（矢量格式）
│   ├── figures/               研究流程图及图 1 至图 11 的 PNG 文件
│   └── latex/                 LaTeX 模板、制图脚本与构建工具
├── experiments/
│   ├── src/                   数据处理、模型训练、评估与告警排序代码
│   ├── results/               实验结果汇总表及文件校验清单
│   ├── reproduce.py           结果校验、数据准备与实验复现入口
│   └── requirements.txt       实验环境的 Python 依赖及版本
├── references/
│   ├── project大纲.docx                项目提交与课堂展示要求
│   ├── 实验要求-网络威胁检测方法.docx  本选题的实验任务及评估要求
│   └── 课程评分与选题.pdf              课程评分说明与选题列表
└── presentation/              汇报幻灯片与口播稿工作目录
```

## 主要工作

- **数据处理与特征工程**　清洗后保留 57,932 条有明确人工研判结论的告警，其中 990 条为攻击。以人工研判结论为标签，依次提取基础通信统计、HTTP 结构和掩码文本特征。
- **分类与评估**　按关联告警分组划分数据，降低训练集与测试集之间的信息泄漏风险。在七个测试场景下比较七类模型的分类性能、误报率和计算开销。
- **告警排序**　利用已有研判记录模拟人工反馈，评估首日复核结果对次日告警排序的影响，并比较不同复核名额分配方案的攻击检出量。

## 实验结果

下表列出两种方案的[测试集平均 F1 分数](experiments/results/period.csv)。基础方案仅使用基础通信特征。联合方案根据验证集表现，从 HTTP 结构和文本联合两组候选模型中择优。两种方案均要求所选阈值在验证集上的误报率不超过 1%。

| 测试场景 | 基础方案 | 联合方案 |
| --- | ---: | ---: |
| 同日 | 0.4784 | 0.6871 |
| 相邻日 | 0.1831 | 0.3737 |
| 跨采集期（四月训练、五月测试） | 0.0059 | 0.0226 |

联合方案在四个同日场景下均有提升，相邻日的增益主要来自五月。跨采集期测试中，两种方案的 F1 分数均较低。各场景的分类指标见[分场景结果表](experiments/results/scenario.csv)，性能差异及局限性分析见报告第 5 章。

在两日合计复核 100 条告警的条件下，与全部名额用于次日相比，首日复核 65 条、次日复核 35 条的方案在五月检出了更多攻击，在四月则检出更少。具体结果见[报告图 11](report/figures/11-budget.png)。

## 项目进度与分工

实验、结果分析及报告撰写已完成。后续工作安排如下。

| 分工 | 工作内容 | 主要文件 |
| --- | --- | --- |
| PPT 制作与录制 | 设计展示内容、制作幻灯片、准备 Demo 并录制 | `presentation/slides.pptx` |
| 报告审校与口播稿 | 全文人工审校、修改报告、按幻灯片页序撰写口播稿 | `report/report.md`、`presentation/narration.md` |
| 技术复核与合并 | 核对实验数据、合并修改、检查各项材料的一致性 | `experiments/results/`、`report/report.pdf` |

根据[课程大纲](references/project大纲.docx)，每组课堂展示共 15 分钟，含 Demo。采用预录 Demo 时，须提前向助教展示实验过程或运行结果并通过验收。

## 环境配置与实验复现

以下命令默认在仓库根目录执行。阅读报告和使用配图无需配置实验环境。

### 结果校验

使用 Python 标准库即可校验已有结果文件、分类指标与排序统计，无需原始数据。

```sh
python3 experiments/reproduce.py check
```

### 课程数据实验

仓库未包含原始告警数据。持有授权数据的成员可使用 Python 3.13 创建实验环境，并将下列命令中的 `/path/to/data.zip` 替换为本地数据包路径。

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r experiments/requirements.txt
python experiments/reproduce.py train --data /path/to/data.zip --work experiments/work/train
```

`train` 包含数据准备、分类、排序及对照实验。仅需清洗数据和生成划分时，将 `train` 子命令改为 `prepare`。每次运行须为 `--work` 指定尚未创建的目录，输出与仓库中的汇总表分开保存。

<details>
<summary>附录 B 的公开数据实验</summary>

1. 在 `experiments/work/public/` 下创建 `private/` 和 `results/` 两个子目录。
2. 将 [NAD-CD](https://github.com/ristov/nad-cd/tree/a2b83daf10b463d13d3ccc7cb095ef250a1ff122) 的 `drift-script.py` 和数据文件 `nad-cd.csv.bz2` 放入 `private/`。
3. 将 [public.py](experiments/src/feedback/public.py) 和 [audit_public.py](experiments/src/feedback/audit_public.py) 复制到 `experiments/work/public/`，在该目录下依次运行 `python public.py prepare`、`python public.py run` 和 `python audit_public.py`。

复核表 B2 的两组结果时，分别使用独立工作目录和安装了 scikit-learn 1.6.1、1.9.1 的环境。

</details>

## 报告编译

构建依赖包括 TeX Live 或 MacTeX（含 XeLaTeX）、Python 3.10 及以上版本和 PyMuPDF。修改 [report/report.md](report/report.md) 后执行以下命令。

```sh
python3 -m pip install PyMuPDF==1.25.4
make -C report/latex
```

构建脚本校验实验结果，生成报告 PDF、矢量图集和单张 PNG，并检查图文一致性。页面预览保存在 `report/latex/build/review/`。
