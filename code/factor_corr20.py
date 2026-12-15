# -*- coding: utf-8 -*-
"""
第二支核心因子：corr20（价量相关性）
================================================================================
复刻对象：信达证券《深度学习揭秘系列之三：用 DeepSeek 优化价量因子》（2025-03-21）
研报位置：表 1（原始 29 支因子）、表 6 / 图 3（研报与复刻的 IC 对比）

因子定义（研报正文式，窗口 20 个交易日，周频计算）：
    corr20 = Corr(Close, ln(Volume + 1), 20)
原始数据：日频收盘价、成交量（复权后），频率周频、窗口 20 日。
经济含义：价格水平与成交量水平的 20 日同步性。价涨量增的股票后续偏弱，属负向因子，
故先按训练期 IC 符号判定方向，再把数值翻正。
对照因子：cord20 = Corr(Close / Ref(Close,1), ln(Volume / Ref(Volume,1) + 1), 20)，
用收益率替价格水平，用来检查“水平相关”与“变化相关”的差别是否被复刻出来。

运行：python factor_corr20.py（在 code/ 目录下，约 1.5 分钟）
输出：<项目根目录>/results/replicate3/single/corr20_*.csv/png、corr_vs_cord.*
================================================================================
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pipeline as P
from common import banner, kv, save_figure, save_table, setup_plot_style

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "replicate3" / "single"
OUT.mkdir(parents=True, exist_ok=True)

NAME = "corr20"
PEER = "cord20"             # 同族对照：把价格水平换成收益率
FAMILY = [NAME, PEER]


def main() -> None:
    t0 = time.time()

    # ------------------------------------------------------------ 1. 数据
    banner("第 1 部分：数据与股票池")
    mkt = P.load_market()
    kv("交易日", f"{len(mkt['dates']):,}")
    kv("股票数", f"{len(mkt['codes']):,}")
    kv("调仓日", f"{len(mkt['reb']):,}")
    kv("周均入池股票", f"{mkt['n_all'] / len(mkt['reb']):,.0f}")

    # ------------------------------------------------------------ 2. 因子构造
    banner("第 2 部分：构造 corr20 与对照因子 cord20")
    raw = P.build_raw(mkt, FAMILY)
    for n, c in P.coverage(mkt, raw).items():
        kv(f"覆盖率 {n}", f"{c:.2%}")

    # ------------------------------------------------------------ 3. 预处理
    banner("第 3 部分：缩尾 → 标准化 → 联合中性化")
    neutral = P.preprocess(mkt, raw, FAMILY)
    print(f"  完成，用时 {time.time() - t0:.0f}s")

    # ------------------------------------------------------------ 4. 单因子检验
    banner("第 4 部分：单因子检验")
    ic_raw = {n: P.ic_series(raw[n].where(mkt["mask"]), mkt["fwd"]) for n in FAMILY}
    direction = P.factor_direction(ic_raw)
    res = P.single_report(NAME, mkt, raw, neutral, direction[NAME])
    P.print_single(res)

    save_table(pd.DataFrame([res["row"]]).set_index("因子"), OUT / f"{NAME}_metrics.csv")
    save_table(pd.DataFrame([{"因子": NAME, **res["decay"]}]).set_index("因子"), OUT / f"{NAME}_decay.csv")
    save_table(pd.DataFrame([{"因子": NAME, **res["autocorr"]}]).set_index("因子"), OUT / f"{NAME}_autocorr.csv")

    # ------------------------------------------------------------ 5. 与对照因子比较
    banner("第 5 部分：corr20 与 cord20 的差别")
    pair = pd.DataFrame({
        "研报RankIC": [P.REPORT_IC[n] for n in FAMILY],
        "研报ICIR": [P.REPORT_STATS.get(n, (np.nan, np.nan))[1] for n in FAMILY],
        "复刻RankIC": [P.ic_stats(P.ic_series(neutral[n], mkt["fwd"]))["ic"] * direction[n] for n in FAMILY],
        "复刻ICIR": [P.ic_stats(P.ic_series(neutral[n], mkt["fwd"]))["icir"] * direction[n] for n in FAMILY],
    }, index=FAMILY)
    save_table(pair, OUT / "corr_vs_cord.csv")
    print(pair.round(4).to_string())

    # ------------------------------------------------------------ 6. 作图
    setup_plot_style()
    d = direction[NAME]
    s = res["ic"] * d

    # 图 S4：RankIC 序列与累计曲线
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.4))
    cols = [P.C_RES if v > 0 else P.C_LIGHT for v in s.to_numpy()]
    axes[0].bar(s.index, s.to_numpy() * 100, width=7, color=cols, linewidth=0)
    axes[0].axhline(0, c="black", lw=0.7)
    axes[0].set_ylabel("周度 RankIC（%）", fontsize=9)
    axes[0].set_title(f"{NAME}：均值 {s.mean():.2%}，IC 为正比例 {(s > 0).mean():.1%}", fontsize=10)
    axes[1].plot(s.index, s.cumsum().to_numpy(), c=P.C_RES, lw=1.6)
    axes[1].axvline(P.TEST_START, ls="--", c="black", lw=1)
    axes[1].axhline(0, c="black", lw=0.7)
    axes[1].set_title(f"{NAME}：累计 RankIC", fontsize=10)
    for ax in axes:
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    save_figure(fig, OUT / f"{NAME}_ic")

    # 图 S5：五分组年化收益与多空净值
    gm, ls = res["group_mean"], res["ls"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.4))
    shade = ["#d9d9d9", "#c9d6e5", "#9fb6cd", "#5b8dbf", P.C_RES]
    vals = [((1 + gm[i + 1]) ** 52 - 1) * 100 for i in range(P.N_GROUP)]
    axes[0].bar(range(1, P.N_GROUP + 1), vals, color=shade, width=0.62)
    axes[0].axhline(0, c="black", lw=0.7)
    axes[0].set_xlabel("分组（G1 低 → G5 高）"); axes[0].set_ylabel("年化收益（%）", fontsize=9)
    axes[0].set_title(f"{NAME}：五分组年化收益", fontsize=10)
    nav = (1 + ls["series"]).cumprod()
    axes[1].plot(nav.index, nav.to_numpy(), c=P.C_RES, lw=1.5)
    axes[1].set_title(f"G5−G1 多空净值（年化 {ls['annual_return']:.1%}）", fontsize=10)
    for ax in axes:
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    save_figure(fig, OUT / f"{NAME}_groups")

    # 图 S6：与对照因子的对比
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    xx = np.arange(len(FAMILY))
    ic_peer = {n: P.ic_stats(P.ic_series(neutral[n], mkt["fwd"]))["ic"] * direction[n] for n in FAMILY}
    ax.bar(xx - 0.2, [P.REPORT_IC[n] * 100 for n in FAMILY], width=0.38,
           color=P.C_LIGHT, label="研报披露")
    ax.bar(xx + 0.2, [ic_peer[n] * 100 for n in FAMILY], width=0.38, color=P.C_RES, label="本样本复刻")
    for i, n in enumerate(FAMILY):
        ax.text(i + 0.2, ic_peer[n] * 100 + 0.08, f"{ic_peer[n]:.2%}", ha="center", fontsize=7.5)
    ax.set_xticks(xx); ax.set_xticklabels(["corr20（价格水平）", "cord20（价格变化）"])
    ax.set_ylabel("RankIC 均值（%）"); ax.legend(fontsize=8)
    ax.set_title("价量相关性：水平相关与变化相关的对比")
    save_figure(fig, OUT / "corr_vs_cord")

    banner("完成")
    kv("耗时（分钟）", f"{(time.time() - t0) / 60:.1f}")
    kv("输出目录", str(OUT))


if __name__ == "__main__":
    main()