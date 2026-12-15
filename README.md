# deepseek-factor-replication

课程《案例实务分析》期末报告附件：代码与结果。

复刻对象：信达证券《深度学习揭秘系列之三：用 DeepSeek 优化价量因子》（2025-03-21）
核心因子：std20_opti_2、corr20、qtld20

小组分工为三人各复刻一支因子，最后合并为多因子模型，因此代码按“共用库 + 三个单因子脚本 + 一个多因子脚本”组织。

## 目录结构

```
deepseek-factor-replication/
├─ code/                    分析代码
│  ├─ common.py             公共函数：数据读取、截面处理、绩效计算、绘图
│  ├─ operators.py          因子算子与研报 29 支因子表达式
│  ├─ pipeline.py           流程底座：数据口径、预处理、检验与绩效函数（三人共用）
│  ├─ factor_std20.py       第一支因子：std20 改写族与 std20_opti_2
│  ├─ factor_corr20.py      第二支因子：corr20（对照 cord20）
│  ├─ factor_qtld20.py      第三支因子：qtld20（对照 qtlu20）
│  └─ run_multifactor.py    多因子模型：三因子合成、基准、研究模型、扩展检验
├─ results/
│  ├─ figures/              21 张多因子结果图（PNG，300 dpi）
│  ├─ tables/               14 张多因子结果表（CSV）
│  ├─ single/               三人各自的单因子结果：9 张图、12 份 CSV
│  └─ stats.json            回测绩效与超额收益等汇总数值
└─ README.md
```

## 运行方法

环境：Python 3.13，numpy、pandas、matplotlib。

1. 把本文件夹放在项目根目录下，与 `dataset/` 同级：

   ```
   项目根目录/
   ├─ dataset/               行情与财务数据（未随附）
   └─ 期末提交材料/
   ```

2. 在 `code/` 目录下依次运行三个单因子脚本（各约 1 分钟，互不依赖，可以分别跑）：

   ```
   python factor_std20.py
   python factor_corr20.py
   python factor_qtld20.py
   ```

   结果写入 `results/replicate3/single/`。

3. 再运行多因子脚本：

   ```
   python run_multifactor.py
   ```

   约 3.5 分钟后结束，结果写入 `results/replicate3/`（`figures/`、`tables/`），汇总数值写入 `_build/v4_stats.json`。

4. 可选：`python run_multifactor.py --fidelity` 会额外重建 29 支原始因子的复现保真度图，另需约 3 分钟。

`results/` 文件夹中保存的是一次完整运行得到的输出副本。

## 代码结构

三层结构：`common.py` 与 `operators.py` 是与研究无关的通用库；`pipeline.py` 把三人共用的口径固定下来；
四个脚本在此之上只写各自因子的表达式核对、检验调用与绘图。

三个单因子脚本的执行流程一致：

| 部分 | 内容 |
|---|---|
| 第 1 部分 | 读取沪深两市行情，筛选股票池（剔除 ST、上市不满 365 日等），计算周频前向收益 |
| 第 2 部分 | 构造本支因子及其对照因子，打印入池覆盖率 |
| 第 3 部分 | 截面缩尾、标准化，对 ln 市值、BP 与行业哑变量联合回归取残差 |
| 第 4 部分 | 单因子检验：RankIC、IC 衰减、秩自相关、五分组、多空组合，与研报披露值并列 |
| 第 5 部分 | 同族对照（std20 改写链 / corr20 与 cord20 / qtld20 与 qtlu20） |
| 第 6 部分 | 输出本因子的指标表与图 |

`run_multifactor.py` 的顺序：

| 部分 | 内容 |
|---|---|
| 第 1—3 部分 | 同一套数据口径与预处理，构造三支核心因子、std20 改写族与生成族 gen1—gen5 |
| 第 4 部分 | 三支因子的单因子结果汇总（IC、衰减、自相关、Fama-MacBeth、五分组、多空） |
| 第 5 部分 | 多因子回测：Size+BP 基准模型、Size+BP 加三因子的研究模型、沪深 300 |
| 第 6 部分 | 三项扩展：因子增益的样本外可迁移性、合成权重与信号平滑、市场状态分组 |
| 第 7 部分 | 输出 21 张图、14 张表与 stats.json |

样本区间、训练期与验证期分界、缩尾分位点、交易成本、持仓比例、因子窗口等参数集中在 `pipeline.py` 开头的“全局设定”一段。
