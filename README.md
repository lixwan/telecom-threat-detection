# 基于特征化网络流量和机器学习的电信网络威胁检测

[阅读报告](report/report.pdf) · [编辑正文](report/report.md) · [科研配图](report/figures.pdf) · [课程要求](references/) · [展示与口播工作区](presentation/)

一条网络告警产生后，能否用通信行为和 HTTP 内容判断它是否属于攻击？在另一天的数据上，模型还可靠吗？我们用两次采集的电信网络告警比较特征与分类器，再考察有限人工复核能带来多少帮助。

## 第一次接手

先读摘要和第 7 章，再顺着下图读第 2–5 章。第 6 章讨论固定复核名额下的排序。附录 A 可查具体模型的指标和开销，附录 B 解释前沿研究方法如何适配课程任务，附录 C 提供补充实验。

![研究流程](report/figures/00-workflow.png)

使用 Agent 的同学可以在仓库根目录打开项目，复制自己对应的一句话。

> 我负责 PPT 和录制。请先读 AGENTS.md，带我用真实例子理解实验，等我能讲清之后，再和我一起安排展示与演示。

> 我负责报告人工审校和口播稿。请先读 AGENTS.md，带我理解研究结论和容易说错的数字，再陪我逐节核对，保留我的修改决定。

## 从哪张图讲起

| 要解释的问题 | 报告中的证据 | 读图要点 |
|---|---|---|
| 为什么不能只看准确率？ | [图 1](report/figures/01-windows.png)、表 1 | 清洗后 57,932 条告警中有 990 条攻击。五月 10,011 条中仅 45 条攻击，全部判为非攻击也有 99.55% 准确率。 |
| 分类器实际做了什么？ | [图 2](report/figures/02-classification.png)、§3.3–4.1 | 5 月 8 日训练、9 日测试的一个随机森林实例中，模型报出 22 条，12 条为攻击，另有 22 条攻击漏检。可用它演示查准率与召回率。 |
| 哪些特征有用？换一天怎样？ | [图 3](report/figures/03-generalization.png)、[图 4](report/figures/04-models.png)、表 5–9 | 从基础通信特征到在 HTTP 结构与文本联合两层中选优，同日平均 F1 从 0.4784 提升到 0.6871，相邻日从 0.1831 提升到 0.3737。选型还要看输入处理和推理开销。 |
| 跨采集期为何退化？ | [图 6](report/figures/06-importance.png)、[图 7](report/figures/07-shift.png)、[图 8](report/figures/08-source.png) | 四月训练、五月测试时联合选优的 F1 为 0.0226。来源构成、HTTP 字段可见性和告警模式都发生了变化。 |
| 人工反馈的收益有多大？ | [图 9](report/figures/09-feedback.png)至[图 11](report/figures/11-budget.png)、表 11–12 | 五月首日额外查询 65 条，次日前 65 席平均命中从 2.00 增至 12.70。30 次运行净增的 321 次命中中，316 次集中在同一告警名称。两天共享 100 席时，五月总命中增加，四月反而减少。 |

## 怎样协作

| 负责事项 | 交付位置 | 交接时点 |
|---|---|---|
| PPT 制作与录制 | `presentation/slides.pptx`，录制文件单独提交 | 先把页序、每页要回答的问题和引用图号交给撰稿人。试讲后核对实际时长并录制。 |
| 报告人工审校与口播 | [报告正文](report/report.md)、`presentation/narration.md` | 逐节审读全文，按共同页序写口播，标出每页用时、指图位置和转场。改动结论表述时同步告知制作者。 |
| 技术复核与最终合并 | [实验结果](experiments/results/)、[报告 PDF](report/report.pdf) | 核对数字和实验口径，确认封面、报告、PPT 和口播内容一致。 |

建议各自使用 `slides`、`editorial` 分支，通过 Pull Request 交叉核对。页序或图号改变时，在同一轮审阅中同步口播。录制前用同一提交试讲一遍。

[项目大纲](references/project大纲.docx)要求报告至少 1,000 字，每组展示 **15 分钟，含 Demo**。提前录制时须先向助教展示实验过程或运行结果并验收。具体指标见[选题细则](references/实验要求-网络威胁检测方法.docx)与[首讲节选](references/课程评分与选题.pdf)。提交前在 [cover.tex](report/latex/cover.tex) 填妥封面占位信息。

## 复核与编辑

在仓库根目录运行。阅读和制作幻灯片可直接使用 PDF 和 [PNG](report/figures/)，无需安装实验环境。下列第一条命令仅用 Python 标准库。

```sh
python3 experiments/reproduce.py check
make -C report/latex
```

第二条命令需要完整的 MacTeX 或 TeX Live、XeLaTeX、Python 3.10+ 和 PyMuPDF（已验证 1.25.4）。它从 Markdown 和实验结果重建报告、矢量图集和 PNG，并核对正文、图表、文献与链接。预览在 `report/latex/build/review/`。修改正文时保留标题层级、图表题注与空行格式，生成的 TeX 和 PDF 不直接编辑。

<details>
<summary>实验数据、代码和复算方式</summary>

[实验结果目录](experiments/results/)中的 period、scenario 和 chosen 分别给出按时间场景汇总、分场景汇总和各次划分的模型选择。baseline 和 extended 保存分类结果，selection 和 importance 对应特征筛选与重要性，queues 和 queue_runs 对应复核均值与逐次记录。原始表中的 F0、F1、F2 分别指基础通信、HTTP 结构、文本联合，upgrade 表示在后两层联合选优。小写 f1 列为分类指标。

[实验入口](experiments/reproduce.py)将运行文件隔离在 `experiments/work/`，不会改写报告依据。获得课程数据授权后，可用 Python 3.13 在单独环境选择执行数据准备或训练。两者都从原始压缩包开始，各自需要一个尚未创建的工作目录。

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r experiments/requirements.txt
python experiments/reproduce.py prepare --data /path/to/data.zip --work experiments/work/prepare
python experiments/reproduce.py train --data /path/to/data.zip --work experiments/work/train
```

prepare 进行清洗、分组划分与时间窗口构建。train 还运行分类、换源、排序和对照实验，耗时较长。新结果分别位于工作目录中的 classification/results、models、ranking/results 和 feedback/results。各模型耗时随机器变化。原始数据、逐条分数和中间缓存仅供获授权成员本地使用。

附录 B 的公开数据实验可独立进行。使用 [NAD-CD 作者仓库](https://github.com/ristov/nad-cd/tree/a2b83daf10b463d13d3ccc7cb095ef250a1ff122) 中的 drift-script.py 和实际数据文件 nad-cd.csv.bz2，放入 `experiments/work/public/private/`。复制 [public.py](experiments/src/feedback/public.py) 和 [audit_public.py](experiments/src/feedback/audit_public.py) 到 `experiments/work/public/`，在该目录创建 results，依次执行 `python public.py prepare`、`python public.py run`、`python audit_public.py`。表 B2 的两个环境分别使用 scikit-learn 1.6.1 和 1.9.1，各在独立目录中运行。常规核对可直接使用 check。

</details>

<details>
<summary>报告引用的文献与实现入口</summary>

沿用报告文献编号，完整题录在[参考文献](report/report.md#参考文献)。

- [1] [HTTP 语义](https://www.rfc-editor.org/rfc/rfc9110) 与 [2] [随机森林](https://doi.org/10.1023/A:1010933404324) 对应网络特征与基础模型。
- [3] 数值特征的分段线性编码与 [4] [TabM](https://github.com/yandex-research/tabm) 对应[数值编码和集成网络](experiments/src/models/tabmini.py)。
- [5] [NAD-CD](https://doi.org/10.1016/j.jisa.2026.104663) 对应离群抽样与公开数据复现。
- [6] [TypiClust](https://proceedings.mlr.press/v162/hacohen22a.html)、[7] [MaxHerding](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/11051.pdf) 和 [8] [CyC-BM](https://www.usenix.org/system/files/usenixsecurity24-thirumuruganathan_1.pdf) 对应附录 C 的基线比较。

</details>
