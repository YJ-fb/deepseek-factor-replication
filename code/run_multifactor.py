# -*- coding: utf-8 -*-
"""
多因子模型：三支核心因子的合成、Size+BP 基准与研究模型（run_multifactor）
================================================================================
复刻对象：信达证券《深度学习揭秘系列之三：用 DeepSeek 优化价量因子》（2025-03-21）

三人分别完成 factor_std20.py / factor_corr20.py / factor_qtld20.py 之后，本脚本做
小组共同的部分：
  第 1 部分  数据与股票池（与单因子脚本同一口径，见 pipeline.load_market）
  第 2 部分  三支核心因子 + 改写族 + 生成族的构造
  第 3 部分  预处理：缩尾 → 标准化 → 对 ln 市值 + BP + 行业联合回归取残差
  第 4 部分  单因子结果汇总（IC、衰减、自相关、Fama-MacBeth、五分组、多空）
  第 5 部分  多因子模型：Size+BP 基准、Size+BP+α 研究模型、纯多前 20% 周频回测
  第 6 部分  扩展与改进：
             (a) LLM 因子增益的样本外可迁移性（改写族 vs 生成族）
             (b) 合成权重（等权 / 训练期 ICIR / 滚动 ICIR / IC 协方差最优）与信号平滑
             (c) 市场状态分组下的因子有效性（涨跌 × 波动、大小盘风格）

运行：python run_multifactor.py（在 code/ 目录下，约 4 分钟）
      python run_multifactor.py --fidelity   同时重建 29 支原始因子的复现保真度图
输出：项目根目录/results/replicate3/{tables,figures,cache}，_build/v4_stats.json
================================================================================
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pipeline as P
from common import banner, kv, save_figure, save_table, setup_plot_style

# 代码位于 <项目根目录>/期末提交材料/code/，数据集在项目根目录的 dataset/ 下
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "replicate3"
FIG_DIR, TAB_DIR, CACHE_DIR = OUT / "figures", OUT / "tables", OUT / "cache"
for p in (FIG_DIR, TAB_DIR, CACHE_DIR):
    p.mkdir(parents=True, exist_ok=True)
STATS_JSON = ROOT / "_build" / "v4_stats.json"

# 从 pipeline 引入共用设定，保持单因子脚本与本脚本口径一致
START, END = P.START, P.END
TRAIN_END, TEST_START = P.TRAIN_END, P.TEST_START
MIN_STOCKS, WINSOR, COST_BPS = P.MIN_STOCKS, P.WINSOR, P.COST_BPS
TOP_Q, N_GROUP = P.TOP_Q, P.N_GROUP
CORE, REWRITE, GENERATED, FACTORS = P.CORE, P.REWRITE, P.GENERATED, P.FACTORS
REPORT_STATS = P.REPORT_STATS
C_RES, C_BASE, C_HS, C_LIGHT, C_GOLD = P.C_RES, P.C_BASE, P.C_HS, P.C_LIGHT, P.C_GOLD

ic_stats, ic_series, nw_t = P.ic_stats, P.ic_series, P.nw_t
fm_regression, long_only, long_short = P.fm_regression, P.long_only, P.long_short
combine, yearly, drawdown, excess, smooth = P.combine, P.yearly, P.drawdown, P.excess, P.smooth


def fidelity_figure(reb_train: pd.DatetimeIndex) -> None:
    """复现保真度：29 支原始因子的研报 |RankIC| 与本样本复现值的散点。"""
    banner("附：29 支原始因子的复现保真度")
    mkt = P.load_market()
    import operators

    fns = operators.build_all(mkt["base"])
    xs, ys, got = {}, {}, []
    for i, name in enumerate(P.ORIGINAL29):
        panel = fns[name]().replace([np.inf, -np.inf], np.nan).reindex(mkt["reb"]).astype("float32")
        neutral = P.preprocess(mkt, {name: panel}, [name], reb=reb_train)
        ic = ic_series(neutral[name], mkt["fwd"])
        d = P.factor_direction({name: ic})[name]
        xs[name] = abs(P.REPORT_IC[name])
        ys[name] = abs(ic_stats(ic)["ic"] * d)
        got.append(name)
        print(f"  {i + 1:2d}/{len(P.ORIGINAL29)}  {name:<10} 研报 {xs[name]:6.2%}  复刻 {ys[name]:6.2%}")

    xv = np.array([xs[n] * 100 for n in got])
    yv = np.array([ys[n] * 100 for n in got])
    r = float(np.corrcoef(xv, yv)[0, 1])
    k, b = np.polyfit(xv, yv, 1)

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.scatter(xv, yv, s=28, c="#6f9fce", alpha=0.9)
    xx = np.linspace(0, xv.max() * 1.05, 20)
    ax.plot(xx, k * xx + b, c="#333333", lw=1, ls="--")
    ax.text(0.04, 0.94, f"n={len(got)}，相关系数 r={r:.3f}", transform=ax.transAxes, fontsize=8)
    for n in CORE:
        if n in got:
            ax.annotate(n, (xs[n] * 100, ys[n] * 100), textcoords="offset points",
                        xytext=(4, 3), fontsize=7, color=C_RES)
    ax.set_xlabel("研报披露的 |RankIC|（%）"); ax.set_ylabel("本样本复现的 |RankIC|（%）")
    ax.set_title("29 支原始因子的复现保真度")
    save_figure(fig, FIG_DIR / "r00_fidelity")
    kv("保真度相关系数", f"{r:.3f}")


def main():
    t0 = time.time()

    # ------------------------------------------------------------ 1. 数据
    banner("第 1 部分：数据与股票池")
    mkt = P.load_market()
    dates, codes, reb = mkt["dates"], mkt["codes"], mkt["reb"]
    mask, fwd, fwd_k, base_fields = mkt["mask"], mkt["fwd"], mkt["fwd_k"], mkt["base"]
    log_mv, bp, dummies, mv, n_all = mkt["log_mv"], mkt["bp"], mkt["dummies"], mkt["mv"], mkt["n_all"]
    idx_ret = P.index_returns(ROOT / "dataset" / "hs300.csv", reb)

    kv("交易日", f"{len(dates):,}")
    kv("股票数", f"{len(codes):,}")
    kv("调仓日", f"{len(reb):,}")
    kv("周频样本（股票 × 周）", f"{n_all:,}")
    kv("周均入池股票", f"{n_all / len(reb):,.0f}")

    # ------------------------------------------------------------ 2. 因子构造
    banner("第 2 部分：因子构造（窗口 20 日）")
    raw = P.build_raw(mkt, FACTORS)
    for name, c in P.coverage(mkt, raw).items():
        print(f"  {name:<14} 入池覆盖率 {c:6.2%}")

    # ------------------------------------------------------------ 3. 预处理
    banner("第 3 部分：缩尾 → 标准化 → 联合中性化")
    neutral = P.preprocess(mkt, raw, FACTORS)
    print(f"  完成，用时 {time.time() - t0:.0f}s")

    # 因子方向：以训练期 RankIC 均值的符号为准，再把数值翻正（越大越好）
    ic_raw = {n: ic_series(raw[n].where(mask), fwd) for n in FACTORS}
    ic = {n: ic_series(neutral[n], fwd) for n in FACTORS}
    direction = P.factor_direction(ic_raw)
    fac = {n: neutral[n].mul(direction[n]) for n in FACTORS}

    # ------------------------------------------------------------ 4. 单因子汇总
    banner("第 4 部分：三支因子的单因子结果汇总")
    summary_rows = []
    for n in CORE:
        tr, te = ic[n].loc[ic[n].index <= TRAIN_END], ic[n].loc[ic[n].index >= TEST_START]
        a, b = ic_stats(tr), ic_stats(te)
        summary_rows.append({
            "因子": n, "方向": "负向" if direction[n] < 0 else "正向",
            "原始RankIC": ic_stats(ic_raw[n])["ic"] * direction[n],
            "中性化RankIC": ic_stats(ic[n])["ic"] * direction[n],
            "RankIC标准差": ic_stats(ic[n])["std"], "ICIR": ic_stats(ic[n])["icir"] * direction[n],
            "IC为正比例": (ic[n] * direction[n] > 0).mean(),
            "训练期RankIC": a["ic"] * direction[n], "训练期ICIR": a["icir"] * direction[n],
            "验证期RankIC": b["ic"] * direction[n], "验证期ICIR": b["icir"] * direction[n],
            "t值_NW3": nw_t(ic[n] * direction[n]),
        })
    summary = pd.DataFrame(summary_rows).set_index("因子")
    save_table(summary, TAB_DIR / "01_factor_ic_summary.csv")
    print(summary.round(4).to_string())

    # IC 衰减：因子与未来 k 周累计收益的秩相关
    decay = pd.DataFrame({n: {k: ic_series(neutral[n], fwd_k[k]).mean() * direction[n] for k in fwd_k}
                          for n in CORE}).T
    decay.columns = [f"{k}周" for k in fwd_k]
    save_table(decay, TAB_DIR / "02_ic_decay.csv")

    # 因子秩自相关：相邻 k 期截面秩相关，衡量信号稳定性
    autocorr = pd.DataFrame({n: P.autocorr_row(neutral[n]) for n in CORE}).T
    save_table(autocorr, TAB_DIR / "15_rank_autocorr.csv")

    # Fama-MacBeth：一元与三元联合
    fm_rows = []
    for n in CORE:
        coef, r2 = fm_regression(fac, [n], fwd)
        fm_rows.append({"模型": "一元", "因子": n, "回归系数(%)": coef[n].mean(), "t值": nw_t(coef[n]),
                        "R2(%)": r2.mean()})
    coef3, r23 = fm_regression(fac, CORE, fwd)
    for n in CORE:
        fm_rows.append({"模型": "三元联合", "因子": n, "回归系数(%)": coef3[n].mean(),
                        "t值": nw_t(coef3[n]), "R2(%)": r23.mean()})
    fm = pd.DataFrame(fm_rows)
    save_table(fm, TAB_DIR / "03_fama_macbeth.csv")
    print(fm.round(4).to_string(index=False))

    # 五分组与多空
    group_rows, ls_perf, ls_series, group_mean = [], {}, {}, {}
    for n in CORE:
        mg = P.group_means(fac[n], fwd, reb)
        group_mean[n] = mg
        group_rows.append({"因子": n, **{f"G{i+1}周均(%)": mg[i + 1] * 100 for i in range(N_GROUP)},
                           **{f"G{i+1}年化(%)": ((1 + mg[i + 1]) ** 52 - 1) * 100 for i in range(N_GROUP)}})
        ls = long_short(fac[n], fwd)
        ls_perf[n], ls_series[n] = ls, ls["series"]
    groups = pd.DataFrame(group_rows).set_index("因子")
    save_table(groups, TAB_DIR / "04_quintile.csv")
    ls_tab = pd.DataFrame([{"因子": n, "多空年化": ls_perf[n]["annual_return"], "夏普": ls_perf[n]["sharpe"],
                            "最大回撤": ls_perf[n]["max_drawdown"]} for n in CORE]).set_index("因子")
    save_table(ls_tab, TAB_DIR / "05_long_short.csv")

    # ------------------------------------------------------------ 5. 多因子模型
    banner("第 5 部分：多因子模型与回测")
    # 基准模型打分：Size 取 ln 市值的相反数（小市值优先），BP 为账面市值比，两者等权
    size_score = np.log(mv.where(mv > 0).replace([np.inf, -np.inf], np.nan)).reindex(reb)
    bp_score = bp.reindex(reb)
    base_raw = size_score.mul(-1).add(bp_score).div(2)
    rows = {}
    for date in reb:
        values = base_raw.loc[date][mask.loc[date]].dropna()
        if len(values) < MIN_STOCKS:
            rows[date] = pd.Series(np.nan, index=codes)
        else:
            rows[date] = P.zscore_row(P.winsorize_row(values, WINSOR)).reindex(codes)
    base_score = pd.DataFrame(rows).T.astype("float32")

    w_eq = {n: 1.0 / len(CORE) for n in CORE}
    alpha = combine(fac, CORE, w_eq)
    research = base_score.add(alpha)
    res, base = long_only(research, fwd), long_only(base_score, fwd)
    res_te = long_only(research.loc[research.index >= TEST_START], fwd)
    base_te = long_only(base_score.loc[base_score.index >= TEST_START], fwd)
    alpha_lo = long_only(alpha, fwd)
    ic_alpha = ic_series(alpha, fwd)

    hs_nav = (1 + idx_ret).cumprod()
    hs = {"annual_return": hs_nav.iloc[-1] ** (52 / len(idx_ret)) - 1,
          "annual_vol": idx_ret.std(ddof=1) * np.sqrt(52),
          "max_drawdown": drawdown(idx_ret).min()}
    hs["sharpe"] = hs["annual_return"] / hs["annual_vol"]
    hs_te = P.performance(idx_ret[idx_ret.index >= TEST_START], periods=52, sharpe_mode="geom")

    ex_base, ex_hs = excess(res["series"], base["series"]), excess(res["series"], idx_ret)
    ir_base = ex_base.mean() / ex_base.std(ddof=1) * np.sqrt(52)
    ir_hs = ex_hs.mean() / ex_hs.std(ddof=1) * np.sqrt(52)

    # 成本敏感性
    cost_rows = []
    for c in (0, 10, 20, 30):
        r, b = long_only(research, fwd, cost_bps=c), long_only(base_score, fwd, cost_bps=c)
        cost_rows.append({"单边成本(bps)": c, "研究年化": r["annual_return"], "研究夏普": r["sharpe"],
                          "基准年化": b["annual_return"], "基准夏普": b["sharpe"]})
    pd.DataFrame(cost_rows).to_csv(TAB_DIR / "11_cost.csv", index=False, encoding="utf-8-sig")

    # 基准 + 单支因子：判断每支因子在 Size+BP 之上的边际贡献
    single_rows = []
    for n in FACTORS:
        r = long_only(base_score.add(fac[n]), fwd)
        rt = long_only(base_score.add(fac[n].loc[fac[n].index >= TEST_START]), fwd)
        single_rows.append({"因子": n, "年化": r["annual_return"], "夏普": r["sharpe"],
                            "验证夏普": rt["sharpe"], "换手": r["turnover"]})
    pd.DataFrame(single_rows).to_csv(TAB_DIR / "12_single_add.csv", index=False, encoding="utf-8-sig")

    # 消融：逐个剔除
    loo_rows = []
    for drop in CORE:
        keep = [n for n in CORE if n != drop]
        a = combine(fac, keep, {n: 1.0 / len(keep) for n in keep})
        r = long_only(base_score.add(a), fwd)
        rt = long_only(base_score.add(a).loc[a.index >= TEST_START], fwd)
        loo_rows.append({"剔除": drop, "年化": r["annual_return"], "夏普": r["sharpe"], "验证夏普": rt["sharpe"]})
    loo_rows.append({"剔除": "无", "年化": res["annual_return"], "夏普": res["sharpe"],
                     "验证夏普": res_te["sharpe"]})
    loo = pd.DataFrame(loo_rows)
    loo.to_csv(TAB_DIR / "13_ablation.csv", index=False, encoding="utf-8-sig")

    # 分年度
    y_res, y_base, y_idx = yearly(res["series"]), yearly(base["series"]), yearly(idx_ret)
    pd.DataFrame({"年份": y_res.index, "研究": y_res.to_numpy(), "基准": y_base.to_numpy(),
                  "沪深300": y_idx.to_numpy()}).to_csv(TAB_DIR / "14_yearly.csv", index=False, encoding="utf-8-sig")
    ic_year = pd.DataFrame({n: ic[n].groupby(ic[n].index.year).mean() * direction[n] for n in CORE})

    print(f"  研究模型：年化 {res['annual_return']:.2%}、夏普 {res['sharpe']:.3f}、换手 {res['turnover']:.3f}")
    print(f"  基准模型：年化 {base['annual_return']:.2%}、夏普 {base['sharpe']:.3f}")
    print(f"  沪深300 ：年化 {hs['annual_return']:.2%}、夏普 {hs['sharpe']:.3f}")

    # ------------------------------------------------------------ 6. 扩展与改进
    banner("第 6 部分：扩展与改进")

    # (a) LLM 因子增益：改写族与生成族的样本外可迁移性
    fam_rows = []
    for n in REWRITE + GENERATED:
        tr, te = ic_stats(ic[n].loc[ic[n].index <= TRAIN_END]), ic_stats(ic[n].loc[ic[n].index >= TEST_START])
        fam_rows.append({
            "因子": n, "类别": "改写族" if n in REWRITE else "生成族",
            "研报RankIC": REPORT_STATS[n][0], "研报ICIR": REPORT_STATS[n][1],
            "训练RankIC": tr["ic"] * direction[n], "训练ICIR": tr["icir"] * direction[n],
            "验证RankIC": te["ic"] * direction[n], "验证ICIR": te["icir"] * direction[n],
            "ICIR留存率": abs(te["icir"] / tr["icir"]) if tr["icir"] != 0 else np.nan,
        })
    family = pd.DataFrame(fam_rows).set_index("因子")
    save_table(family, TAB_DIR / "06_llm_family.csv")
    print(family.round(3).to_string())
    ic_gain = {n: float(ic_stats(ic[n])["ic"] * direction[n]) for n in REWRITE}
    print("  std20 改写链复现 RankIC：", {k: round(v, 4) for k, v in ic_gain.items()})

    # (b) 合成权重：等权 / 训练期 ICIR / 滚动 ICIR / IC 协方差最优
    tr_ic = pd.DataFrame({n: ic[n].loc[ic[n].index <= TRAIN_END] * direction[n] for n in CORE})
    mu, cov = tr_ic.mean(), tr_ic.cov()
    w_icir = tr_ic.mean() / tr_ic.std(ddof=1)
    w_icir = (w_icir / w_icir.sum()).to_dict()
    w_opt = pd.Series(np.linalg.solve(cov.to_numpy(), mu.to_numpy()), index=CORE)
    w_opt = (w_opt / w_opt.sum()).to_dict()
    print("  协方差最优权重：", {k: round(v, 3) for k, v in w_opt.items()})

    # 滚动 ICIR 加权：t 期只用 t 期之前已实现的 IC，避免前视
    w_roll = {}
    for date in reb:
        past = pd.DataFrame({n: ic[n].loc[ic[n].index < date] * direction[n] for n in CORE})
        if len(past) < 52:
            w_roll[date] = dict(w_eq)
        else:
            w = (past.mean() / past.std(ddof=1)).clip(lower=0)
            w_roll[date] = (w / w.sum()).to_dict()
    alpha_roll = None
    for n in CORE:
        part = pd.DataFrame([fac[n].loc[date].mul(w_roll[date][n]) for date in reb], index=reb)
        alpha_roll = part if alpha_roll is None else alpha_roll.add(part, fill_value=0)

    schemes = [("等权", alpha), ("训练期 ICIR 加权", combine(fac, CORE, w_icir)),
               ("滚动 ICIR 加权", alpha_roll), ("IC 协方差最优", combine(fac, CORE, w_opt))]
    weight_rows, scheme_nav = [], {}
    for label, a in schemes:
        r = long_only(base_score.add(a), fwd)
        rt = long_only(base_score.add(a).loc[a.index >= TEST_START], fwd)
        weight_rows.append({"方案": label, "年化": r["annual_return"], "夏普": r["sharpe"],
                            "回撤": r["max_drawdown"], "换手": r["turnover"], "验证夏普": rt["sharpe"]})
        scheme_nav[label] = r["series"]
    weight_tab = pd.DataFrame(weight_rows)
    save_table(weight_tab, TAB_DIR / "07_weighting.csv")
    print(weight_tab.round(3).to_string(index=False))

    # 信号平滑：s'_t = λ s_t + (1−λ) s'_{t−1}
    smooth_rows, smooth_series = [], {}
    for lam in (1.0, 0.8, 0.6, 0.4, 0.3):
        sm = smooth(research, lam)
        r = long_only(sm, fwd)
        rt = long_only(sm.loc[sm.index >= TEST_START], fwd)
        r20 = long_only(sm, fwd, cost_bps=20)
        smooth_rows.append({"λ": lam, "年化": r["annual_return"], "夏普": r["sharpe"], "换手": r["turnover"],
                            "回撤": r["max_drawdown"], "验证夏普": rt["sharpe"], "夏普_20bps": r20["sharpe"]})
        smooth_series[lam] = r["series"]
    smooth_tab = pd.DataFrame(smooth_rows)
    save_table(smooth_tab, TAB_DIR / "08_smoothing.csv")
    print(smooth_tab.round(3).to_string(index=False))

    # (c) 市场状态：涨跌（沪深 300 当周及此前 12 周累计）、波动（26 周滚动波动率是否高于中位数）、
    #     大小盘（市值最小 30% 与最大 30% 股票当周平均收益之差是否高于中位数）
    hs13 = hs_nav.pct_change(13).reindex(ic_alpha.index)
    vol26 = idx_ret.rolling(26).std()
    vol_state = vol26.reindex(ic_alpha.index) > vol26.median()
    size_spread = {}
    for date in ic_alpha.index:
        r, m = fwd.loc[date].dropna(), mv.loc[date]
        common = r.index.intersection(m.dropna().index)
        if len(common) < 100:
            continue
        rk = m[common].rank(pct=True)
        size_spread[date] = r[common][rk <= 0.3].mean() - r[common][rk >= 0.7].mean()
    size_spread = pd.Series(size_spread)
    small_win = size_spread > size_spread.median()
    states = {"市场上涨": hs13 > 0, "市场下跌": hs13 <= 0, "高波动": vol_state, "低波动": ~vol_state,
              "小盘占优": small_win, "大盘占优": ~small_win}
    regime_rows = []
    for label, cond in states.items():
        sel = cond.reindex(ic_alpha.index).fillna(False).astype(bool)
        regime_rows.append({"状态": label, "周数": int(sel.sum()),
                            **{n: ic[n][sel].mean() * direction[n] for n in CORE},
                            "合成Alpha": ic_alpha[sel].mean(),
                            "研究超额(年化%)": ((1 + ex_base[sel]).prod() ** (52 / max(sel.sum(), 1)) - 1) * 100})
    regime = pd.DataFrame(regime_rows).set_index("状态")
    save_table(regime, TAB_DIR / "09_regime_ic.csv")
    print(regime.round(4).to_string())

    # ------------------------------------------------------------ 统计量汇总
    numbers = {
        "sample": {"days": int(len(dates)), "stocks": int(len(codes)), "rebalances": int(len(reb)),
                   "obs": n_all, "avg": n_all / len(reb),
                   "n_train": int((reb <= TRAIN_END).sum()), "n_test": int((reb >= TEST_START).sum())},
        "direction": direction,
        "factors": {n: {"raw_ic": float(ic_stats(ic_raw[n])["ic"] * direction[n]),
                        "ic": float(ic_stats(ic[n])["ic"] * direction[n]),
                        "std": float(ic_stats(ic[n])["std"]),
                        "icir": float(ic_stats(ic[n])["icir"] * direction[n]),
                        "t": float(nw_t(ic[n] * direction[n])),
                        "pos": float((ic[n] * direction[n] > 0).mean()),
                        "train_ic": float(ic_stats(ic[n].loc[ic[n].index <= TRAIN_END])["ic"] * direction[n]),
                        "train_icir": float(ic_stats(ic[n].loc[ic[n].index <= TRAIN_END])["icir"] * direction[n]),
                        "test_ic": float(ic_stats(ic[n].loc[ic[n].index >= TEST_START])["ic"] * direction[n]),
                        "test_icir": float(ic_stats(ic[n].loc[ic[n].index >= TEST_START])["icir"] * direction[n]),
                        "ls": {k: float(ls_perf[n][k]) for k in ("annual_return", "sharpe", "max_drawdown")}}
                  for n in CORE},
        "decay": {n: {k: float(v) for k, v in decay.loc[n].items()} for n in CORE},
        "autocorr": {n: {k: float(v) for k, v in autocorr.loc[n].items()} for n in CORE},
        "fm": fm.to_dict(orient="records"),
        "groups": groups.round(4).to_dict(orient="index"),
        "research": {k: float(res[k]) for k in ("annual_return", "annual_vol", "sharpe", "max_drawdown", "turnover")},
        "base": {k: float(base[k]) for k in ("annual_return", "annual_vol", "sharpe", "max_drawdown", "turnover")},
        "research_test": {k: float(res_te[k]) for k in ("annual_return", "annual_vol", "sharpe", "max_drawdown", "turnover")},
        "base_test": {k: float(base_te[k]) for k in ("annual_return", "annual_vol", "sharpe", "max_drawdown", "turnover")},
        "hs300": {k: float(v) for k, v in hs.items()},
        "hs300_test": {k: float(hs_te[k]) for k in ("annual_return", "annual_vol", "sharpe", "max_drawdown")},
        "alpha": {k: float(alpha_lo[k]) for k in ("annual_return", "annual_vol", "sharpe", "max_drawdown", "turnover")},
        "excess": {"base": float(res["annual_return"] - base["annual_return"]),
                   "hs": float(res["annual_return"] - hs["annual_return"]),
                   "test_base": float(res_te["annual_return"] - base_te["annual_return"]),
                   "test_hs": float(res_te["annual_return"] - hs_te["annual_return"]),
                   "week_base_mean": float(ex_base.mean()), "week_hs_mean": float(ex_hs.mean()),
                   "week_ann_base": float((1 + ex_base.mean()) ** 52 - 1),
                   "week_ann_hs": float((1 + ex_hs.mean()) ** 52 - 1)},
        "ir": {"base": float(ir_base), "hs": float(ir_hs)},
        "ic_alpha": {"train": float(ic_alpha[ic_alpha.index <= TRAIN_END].mean()),
                     "train_ir": float(ic_alpha[ic_alpha.index <= TRAIN_END].mean() / ic_alpha[ic_alpha.index <= TRAIN_END].std(ddof=1)),
                     "test": float(ic_alpha[ic_alpha.index >= TEST_START].mean()),
                     "test_ir": float(ic_alpha[ic_alpha.index >= TEST_START].mean() / ic_alpha[ic_alpha.index >= TEST_START].std(ddof=1)),
                     "pos": float((ic_alpha > 0).mean())},
        "yearly": {str(y): {"res": float(y_res[y]), "base": float(y_base[y]), "hs": float(y_idx.get(y, np.nan))}
                   for y in y_res.index},
        "cost": cost_rows, "single": single_rows, "loo": loo.to_dict(orient="records"),
        "ic_year": {n: {str(y): float(v) for y, v in s.items()} for n, s in ic_year.items()},
        "family": family.round(4).to_dict(orient="index"),
        "weights": {"icir": {k: float(v) for k, v in w_icir.items()}, "opt": {k: float(v) for k, v in w_opt.items()}},
        "weight_tab": weight_tab.to_dict(orient="records"),
        "smooth": smooth_tab.to_dict(orient="records"),
        "regime": regime.round(5).to_dict(orient="index"),
    }
    STATS_JSON.parent.mkdir(parents=True, exist_ok=True)
    STATS_JSON.write_text(json.dumps(numbers, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    pd.to_pickle({"neutral": neutral, "fac": fac, "fwd": fwd, "idx_ret": idx_ret, "base_score": base_score,
                  "direction": direction, "ic": ic, "ic_raw": ic_raw, "mask_sum": n_all},
                 CACHE_DIR / "replicate3.pkl")

    # ------------------------------------------------------------ 7. 作图
    banner("第 7 部分：作图")
    setup_plot_style()

    if "--fidelity" in sys.argv:
        fidelity_figure(reb[reb <= TRAIN_END])

    # r01 三支因子的 RankIC 序列与累计曲线
    fig, axes = plt.subplots(3, 2, figsize=(10.2, 7.4))
    for i, n in enumerate(CORE):
        s = ic[n] * direction[n]
        ax = axes[i, 0]
        cols = [C_RES if v > 0 else C_LIGHT for v in s.to_numpy()]
        ax.bar(s.index, s.to_numpy() * 100, width=7, color=cols, linewidth=0)
        ax.axhline(0, c="black", lw=0.7)
        ax.set_ylabel("周度 RankIC（%）", fontsize=9)
        ax.set_title(f"{n}：均值 {s.mean():.2%}，IC 为正比例 {(s > 0).mean():.1%}", fontsize=10)
        ax.tick_params(labelsize=8)
        ax = axes[i, 1]
        ax.plot(s.index, s.cumsum().to_numpy(), c=C_RES, lw=1.6)
        ax.axvline(TEST_START, ls="--", c="black", lw=1)
        ax.axhline(0, c="black", lw=0.7)
        ax.set_title(f"{n}：累计 RankIC", fontsize=10)
        ax.tick_params(labelsize=8)
    axes[0, 1].text(TEST_START, axes[0, 1].get_ylim()[1] * 0.9, " 验证期", fontsize=8)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "r01_ic_series")

    # r02 RankIC 分布
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2))
    for ax, n in zip(axes, CORE):
        s = (ic[n] * direction[n]) * 100
        ax.hist(s, bins=30, color=C_LIGHT, edgecolor="white")
        ax.axvline(s.mean(), c=C_RES, lw=1.6, label=f"均值 {s.mean():.2f}%")
        ax.axvline(0, c="black", lw=0.8)
        ax.set_title(n, fontsize=10)
        ax.set_xlabel("周度 RankIC（%）", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "r02_ic_hist")

    # r03 IC 衰减与秩自相关
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.5))
    xx = np.arange(1, 7)
    for n, c in zip(CORE, [C_RES, C_BASE, C_GOLD]):
        axes[0].plot(xx, decay.loc[n].to_numpy() * 100, "o-", c=c, label=n)
        axes[1].plot([1, 2, 3, 4], autocorr.loc[n].to_numpy(), "o-", c=c, label=n)
    axes[0].set_xticks(xx); axes[0].set_xlabel("持有期（周）"); axes[0].set_ylabel("平均 RankIC（%）")
    axes[0].set_title("因子 IC 衰减", fontsize=10)
    axes[1].set_xticks([1, 2, 3, 4]); axes[1].set_xlabel("间隔周数"); axes[1].set_ylabel("截面秩自相关")
    axes[1].set_title("因子取值的截面稳定性", fontsize=10)
    for ax in axes:
        ax.legend(fontsize=8); ax.tick_params(labelsize=8)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "r03_decay_stability")

    # r04 五分组与多空净值
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.0))
    shade = ["#d9d9d9", "#c9d6e5", "#9fb6cd", "#5b8dbf", C_RES]
    for j, n in enumerate(CORE):
        ax = axes[0, j]
        vals = [((1 + group_mean[n][i + 1]) ** 52 - 1) * 100 for i in range(N_GROUP)]
        ax.bar(range(1, N_GROUP + 1), vals, color=shade, width=0.62)
        ax.axhline(0, c="black", lw=0.7)
        ax.set_title(n, fontsize=10); ax.set_xlabel("分组（G1 低 → G5 高）")
        ax.tick_params(labelsize=8)
        if j == 0:
            ax.set_ylabel("年化收益（%）", fontsize=9)
        ax = axes[1, j]
        nav = (1 + ls_series[n]).cumprod()
        ax.plot(nav.index, nav.to_numpy(), c=C_RES, lw=1.5)
        ax.set_title(f"G5−G1 多空净值（年化 {ls_perf[n]['annual_return']:.1%}）", fontsize=10)
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "r04_groups")

    # r05 预处理前后：中性化前后的 IC 与截面分布变化
    fig = plt.figure(figsize=(10.2, 3.3))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.25, 1, 1, 1])
    ax = fig.add_subplot(gs[0])
    x = np.arange(len(CORE)); w = 0.38
    ax.bar(x - w / 2, [ic_stats(ic_raw[n])["ic"] * direction[n] * 100 for n in CORE], width=w,
           color=C_LIGHT, label="原始因子")
    ax.bar(x + w / 2, [ic_stats(ic[n])["ic"] * direction[n] * 100 for n in CORE], width=w,
           color=C_RES, label="中性化后")
    ax.set_xticks(x); ax.set_xticklabels(CORE, fontsize=8, rotation=12)
    ax.set_ylabel("平均 RankIC（%）"); ax.legend(fontsize=8)
    ax.set_ylim(3.0, None)
    ax.set_title("中性化前后的 IC", fontsize=10)
    sample = reb[reb <= pd.Timestamp("2023-06-30")][-1]
    vals = raw["std20_opti_2"].loc[sample][mask.loc[sample]].dropna()
    z = P.zscore_row(P.winsorize_row(vals, WINSOR))
    stages = [("原始因子值", vals, vals.quantile(0.005), vals.quantile(0.995)),
              ("缩尾 + 标准化", z, z.quantile(0.005), z.quantile(0.995)),
              ("中性化残差", fac["std20_opti_2"].loc[sample].dropna(), -4, 4)]
    for k, (title, series, lo, hi) in enumerate(stages):
        a = fig.add_subplot(gs[k + 1])
        a.hist(series.clip(lo, hi), bins=40, color=[C_LIGHT, C_BASE, C_RES][k], edgecolor="white")
        a.set_title(title, fontsize=10); a.set_yticks([]); a.tick_params(labelsize=8)
        a.set_xlabel("取值", fontsize=9)
    fig.suptitle(f"std20_opti_2 在 {pd.Timestamp(sample).date()} 截面上的处理过程", fontsize=10)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "r05_preprocess")

    # r06 Fama-MacBeth 系数
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.4))
    xx = np.arange(len(CORE)); w = 0.38
    uni = fm[fm["模型"] == "一元"].set_index("因子").loc[CORE]
    mul = fm[fm["模型"] == "三元联合"].set_index("因子").loc[CORE]
    axes[0].bar(xx - w / 2, uni["回归系数(%)"], width=w, color=C_LIGHT, label="一元回归")
    axes[0].bar(xx + w / 2, mul["回归系数(%)"], width=w, color=C_RES, label="三元联合")
    axes[0].set_xticks(xx); axes[0].set_xticklabels(CORE, fontsize=8, rotation=12)
    axes[0].set_ylabel("平均回归系数（% / 1σ）"); axes[0].legend(fontsize=8)
    axes[0].set_title("Fama-MacBeth 回归系数", fontsize=10)
    for n, c in zip(CORE, [C_RES, C_BASE, C_GOLD]):
        axes[1].plot(coef3.index, coef3[n].rolling(26).mean(), c=c, lw=1.5, label=n)
    axes[1].axhline(0, c="black", lw=0.8); axes[1].axvline(TEST_START, ls="--", c="black", lw=1)
    axes[1].set_title("三元联合回归系数（26 周移动平均）", fontsize=10)
    axes[1].set_ylabel("系数（% / 1σ）"); axes[1].legend(fontsize=8)
    for ax in axes:
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "r06_fama_macbeth")

    # r07 三条净值曲线（全样本）
    navs = [("研究模型（Size+BP+三因子）", res["series"], C_RES, "-"),
            ("基准模型（Size+BP）", base["series"], C_BASE, "-"),
            ("沪深 300", idx_ret, C_HS, "--")]
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    for label, s, c, ls in navs:
        nav = (1 + s).cumprod()
        ax.plot(nav.index, nav.to_numpy(), c=c, ls=ls, lw=1.7, label=label)
    ax.axvline(TEST_START, ls=":", c="black", lw=1)
    ax.text(TEST_START, ax.get_ylim()[1] * 0.97, " 验证期", fontsize=8, va="top")
    ax.set_ylabel("净值（期初 = 1）"); ax.legend(fontsize=8.5, loc="upper left")
    ax.set_title("周频调仓、纯多头前 20%、单边成本 10bps")
    save_figure(fig, FIG_DIR / "r07_nav_full")

    # r08 验证期净值
    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    for label, s, c, ls in navs:
        s = s[s.index >= TEST_START]
        nav = (1 + s).cumprod()
        ax.plot(nav.index, nav.to_numpy(), c=c, ls=ls, lw=1.7, label=label)
    ax.set_ylabel("净值（期初 = 1）"); ax.legend(fontsize=8.5)
    ax.set_title("验证期（2024-01 — 2025-12）净值")
    save_figure(fig, FIG_DIR / "r08_nav_test")

    # r09 回撤
    fig, ax = plt.subplots(figsize=(9.4, 3.6))
    for label, s, c, ls in navs:
        d = drawdown(s) * 100
        ax.plot(d.index, d.to_numpy(), c=c, ls=ls, lw=1.3, label=label)
    dr = drawdown(res["series"])
    ax.fill_between(dr.index, dr.to_numpy() * 100, 0, color=C_RES, alpha=0.15)
    ax.set_ylabel("回撤（%）"); ax.legend(fontsize=8.5, loc="lower left")
    ax.set_title("回撤曲线")
    save_figure(fig, FIG_DIR / "r09_drawdown")

    # r10 超额净值
    fig, ax = plt.subplots(figsize=(9.0, 3.6))
    ax.plot(ex_base.index, (1 + ex_base).cumprod().to_numpy(), c=C_RES, lw=1.6,
            label=f"相对基准模型（IR = {ir_base:.2f}）")
    ax.plot(ex_hs.index, (1 + ex_hs).cumprod().to_numpy(), c=C_GOLD, lw=1.6,
            label=f"相对沪深 300（IR = {ir_hs:.2f}）")
    ax.axhline(1, c="black", lw=0.8)
    ax.set_ylabel("累计超额净值"); ax.legend(fontsize=8.5)
    ax.set_title("研究模型的累计超额净值")
    save_figure(fig, FIG_DIR / "r10_excess")

    # r11 分年度收益与分年度 IC
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))
    yrs = list(y_res.index); xx = np.arange(len(yrs))
    axes[0].bar(xx - 0.26, [y_res[y] * 100 for y in yrs], width=0.25, color=C_RES, label="研究模型")
    axes[0].bar(xx, [y_base[y] * 100 for y in yrs], width=0.25, color=C_BASE, label="基准模型")
    axes[0].bar(xx + 0.26, [y_idx.get(y, np.nan) * 100 for y in yrs], width=0.25, color=C_HS, label="沪深300")
    axes[0].axhline(0, c="black", lw=0.7)
    axes[0].set_xticks(xx); axes[0].set_xticklabels([str(y) for y in yrs])
    axes[0].set_ylabel("年度收益（%）"); axes[0].legend(fontsize=8)
    axes[0].set_title("分年度收益", fontsize=10)
    mat = ic_year[CORE].to_numpy().T
    im = axes[1].imshow(mat, cmap="RdBu_r", vmin=-0.12, vmax=0.12, aspect="auto")
    axes[1].set_xticks(range(len(yrs))); axes[1].set_xticklabels([str(y) for y in yrs])
    axes[1].set_yticks(range(len(CORE))); axes[1].set_yticklabels(CORE, fontsize=8)
    for i in range(len(CORE)):
        for j in range(len(yrs)):
            axes[1].text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=7,
                         color="white" if abs(mat[i, j]) > 0.075 else "black")
    axes[1].set_title("分年度平均 RankIC", fontsize=10)
    fig.colorbar(im, ax=axes[1], fraction=0.04, pad=0.02)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "r11_yearly")

    # r12 成本敏感性
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    cs = [r["单边成本(bps)"] for r in cost_rows]
    ax.plot(cs, [r["研究年化"] * 100 for r in cost_rows], "o-", c=C_RES, lw=1.7, label="研究模型")
    ax.plot(cs, [r["基准年化"] * 100 for r in cost_rows], "s--", c=C_BASE, lw=1.4, label="基准模型")
    ax.set_xticks(cs); ax.set_xlabel("单边交易成本（bps）"); ax.set_ylabel("年化收益（%）")
    ax.legend(fontsize=8); ax.set_title("交易成本敏感性")
    save_figure(fig, FIG_DIR / "r12_cost")

    # r13 单因子叠加与消融
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    order = sorted(single_rows, key=lambda r: r["夏普"])
    yy = np.arange(len(order))
    axes[0].barh(yy, [r["夏普"] for r in order],
                 color=[C_RES if r["因子"] in CORE else C_LIGHT for r in order], height=0.6)
    axes[0].axvline(base["sharpe"], ls="--", c="black", lw=1)
    axes[0].set_yticks(yy); axes[0].set_yticklabels([r["因子"] for r in order], fontsize=8)
    axes[0].set_xlim(1.0, None); axes[0].set_xlabel("全期夏普"); axes[0].set_title("Size+BP 叠加单支因子", fontsize=10)
    order2 = sorted(loo_rows, key=lambda r: r["夏普"])
    yy = np.arange(len(order2))
    axes[1].barh(yy, [r["夏普"] for r in order2],
                 color=[C_RES if r["剔除"] == "无" else C_LIGHT for r in order2], height=0.6)
    axes[1].axvline(base["sharpe"], ls="--", c="black", lw=1)
    axes[1].set_yticks(yy)
    axes[1].set_yticklabels(["完整模型" if r["剔除"] == "无" else "去掉 " + r["剔除"] for r in order2], fontsize=8)
    axes[1].set_xlim(1.0, None); axes[1].set_xlabel("全期夏普"); axes[1].set_title("消融检验", fontsize=10)
    for ax in axes:
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "r13_single_ablation")

    # r14 合成 Alpha 的累计 RankIC
    fig, ax = plt.subplots(figsize=(9.0, 3.5))
    ax.plot(ic_alpha.index, ic_alpha.cumsum().to_numpy(), c=C_RES, lw=1.7, label="三因子等权合成")
    for n, c in zip(CORE, [C_BASE, "#2ca02c", C_GOLD]):
        s = ic[n] * direction[n]
        ax.plot(s.index, s.cumsum().to_numpy(), c=c, lw=1.1, ls="--", label=n)
    ax.axvline(TEST_START, ls=":", c="black", lw=1); ax.axhline(0, c="black", lw=0.8)
    ax.set_ylabel("累计 RankIC"); ax.legend(fontsize=8, ncol=2)
    ax.set_title("合成 Alpha 与单因子的累计 RankIC")
    save_figure(fig, FIG_DIR / "r14_cum_ic")

    # h01 改写族与生成族：研报 / 训练 / 验证 ICIR
    fam = REWRITE + GENERATED
    fig = plt.figure(figsize=(10.2, 3.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1])
    ax = fig.add_subplot(gs[0])
    xx = np.arange(len(fam)); w = 0.27
    ax.bar(xx - w, [family.loc[n, "研报ICIR"] for n in fam], width=w, color=C_LIGHT, label="研报披露")
    ax.bar(xx, [family.loc[n, "训练ICIR"] for n in fam], width=w, color=C_BASE, label="复刻·训练期")
    ax.bar(xx + w, [family.loc[n, "验证ICIR"] for n in fam], width=w, color=C_RES, label="复刻·验证期")
    ax.set_xticks(xx)
    ax.set_xticklabels([n.replace("_opti_", "→opti") for n in fam], fontsize=7.5, rotation=20)
    ax.axvline(3.5, c="black", lw=0.9)
    ax.set_ylim(0, 1.32)
    ax.text(1.5, 1.13, "改写族", ha="center", fontsize=9)
    ax.text(6.5, 1.13, "生成族", ha="center", fontsize=9)
    ax.set_ylabel("ICIR"); ax.legend(fontsize=8, ncol=3, loc="upper left")
    ax.set_title("改写族与生成族的 ICIR：研报 vs 复刻", fontsize=10)
    ax = fig.add_subplot(gs[1])
    for n in fam:
        c = C_BASE if n in REWRITE else C_RES
        ax.scatter(family.loc[n, "训练ICIR"], family.loc[n, "验证ICIR"], s=48, c=c)
        off = {"gen4": (-30, 8), "gen5": (6, 8), "std20_opti_3": (-38, -12), "std20_opti_2": (8, -12),
               "gen2": (8, -4), "gen3": (7, -3), "gen1": (7, -3), "std20_opti_1": (7, -3), "std20": (7, -3)}[n]
        ax.annotate(n.replace("std20_opti_", "opti").replace("std20", "std"),
                    (family.loc[n, "训练ICIR"], family.loc[n, "验证ICIR"]),
                    textcoords="offset points", xytext=off, fontsize=7.5)
    lim = float(family[["训练ICIR", "验证ICIR"]].max().max()) * 1.1
    ax.plot([0, lim], [0, lim], ls="--", c="#888888", lw=1)
    ax.set_xlabel("训练期 ICIR"); ax.set_ylabel("验证期 ICIR")
    ax.set_title("样本外衰减（虚线为无衰减）", fontsize=10)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "h01_llm_family")

    # h02 std20 改写链
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    xx = np.arange(len(REWRITE)); w = 0.38
    ax.bar(xx - w / 2, [REPORT_STATS[n][0] * 100 for n in REWRITE], width=w, color=C_LIGHT, label="研报披露")
    ax.bar(xx + w / 2, [ic_gain[n] * 100 for n in REWRITE], width=w, color=C_RES, label="本样本复刻")
    for i, n in enumerate(REWRITE):
        ax.text(i + w / 2, ic_gain[n] * 100 + 0.1, f"{ic_gain[n]:.2%}", ha="center", fontsize=7.5)
    ax.set_xticks(xx); ax.set_xticklabels(["std20", "改写一", "改写二", "改写三"])
    ax.set_ylabel("RankIC 均值（%）"); ax.legend(fontsize=8)
    ax.set_title("std20 的三次 DeepSeek 改写：RankIC 逐级变化")
    save_figure(fig, FIG_DIR / "h02_rewrite_chain")

    # h03 合成权重
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))
    labels = [r["方案"] for r in weight_rows]
    xx = np.arange(len(labels)); w = 0.38
    axes[0].bar(xx - w / 2, [r["年化"] * 100 for r in weight_rows], width=w, color=C_BASE, label="年化收益")
    axes[0].bar(xx + w / 2, [r["夏普"] * 20 for r in weight_rows], width=w, color=C_RES, label="夏普 × 20")
    axes[0].set_xticks(xx); axes[0].set_xticklabels(labels, fontsize=8, rotation=12)
    axes[0].set_ylim(25, 36); axes[0].set_ylabel("年化收益（%）／夏普 × 20"); axes[0].legend(fontsize=8)
    axes[0].set_title("不同合成权重的绩效", fontsize=10)
    for r in weight_rows:
        s = scheme_nav[r["方案"]]
        axes[1].plot(s.index, (1 + s).cumprod().to_numpy(), lw=1.4, label=r["方案"])
    axes[1].set_ylabel("净值"); axes[1].legend(fontsize=7.5)
    axes[1].set_title("不同合成权重下的研究模型净值", fontsize=10)
    for ax in axes:
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "h03_weighting")

    # h04 信号平滑
    fig, ax = plt.subplots(figsize=(7.6, 3.5))
    lams = [r["λ"] for r in smooth_rows]
    ax.plot(lams, [r["夏普"] for r in smooth_rows], "o-", c=C_RES, lw=1.7, label="夏普（成本 10bps）")
    ax.plot(lams, [r["夏普_20bps"] for r in smooth_rows], "^--", c=C_GOLD, lw=1.3, label="夏普（成本 20bps）")
    ax.set_xlabel("当期信号权重 λ（λ = 1 表示不平滑）"); ax.set_ylabel("夏普比率")
    ax2 = ax.twinx()
    ax2.plot(lams, [r["换手"] for r in smooth_rows], "s--", c=C_BASE, lw=1.4, label="周均单边换手")
    ax2.set_ylabel("周均单边换手"); ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.set_ylim(1.27, 1.36)
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")
    ax.set_title("信号平滑对夏普与换手的影响")
    save_figure(fig, FIG_DIR / "h04_smoothing")

    # h05 市场状态
    fig = plt.figure(figsize=(10.2, 3.7))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.35])
    ax = fig.add_subplot(gs[0])
    st = ["市场上涨", "市场下跌", "高波动", "低波动", "小盘占优", "大盘占优"]
    xx = np.arange(len(st)); w = 0.26
    for k, (n, c) in enumerate(zip(CORE, [C_RES, C_BASE, C_GOLD])):
        ax.bar(xx + (k - 1) * w, [regime.loc[s, n] * 100 for s in st], width=w, color=c, label=n)
    ax.set_xticks(xx); ax.set_xticklabels(st, fontsize=8)
    ax.set_ylabel("平均 RankIC（%）"); ax.set_ylim(0, 11.5)
    ax.legend(fontsize=8, ncol=3, loc="upper center")
    ax.set_title("不同市场状态下的因子 RankIC", fontsize=10)
    ax = fig.add_subplot(gs[1])
    roll = ic_alpha.rolling(26).mean() * 100
    ax.plot(roll.index, roll.to_numpy(), c=C_RES, lw=1.5, label="合成 Alpha：26 周移动平均 RankIC")
    ax.fill_between(roll.index, 0, roll.to_numpy(), where=(roll.to_numpy() < 0), color=C_RES, alpha=0.25)
    ax.axhline(0, c="black", lw=0.8); ax.axvline(TEST_START, ls=":", c="black", lw=1)
    ax.set_ylabel("RankIC（%）"); ax.legend(fontsize=8, loc="lower right")
    ax.set_title("合成 Alpha 的滚动 RankIC", fontsize=10)
    for a in fig.axes:
        a.tick_params(labelsize=8)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "h05_regime")

    # h06 市场走势与因子有效性
    fig, ax = plt.subplots(figsize=(9.4, 3.8))
    nav_hs = hs_nav.reindex(ic_alpha.index)
    ax.plot(nav_hs.index, nav_hs.to_numpy(), c=C_HS, lw=1.3, label="沪深 300（左轴）")
    ax.set_ylabel("沪深 300 净值")
    ax2 = ax.twinx()
    ax2.plot(roll.index, roll.to_numpy(), c=C_RES, lw=1.4, label="合成 Alpha 26 周 RankIC（右轴）")
    ax2.axhline(0, c=C_RES, lw=0.6); ax2.grid(False)
    ax2.set_ylabel("RankIC（%）")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    ax.set_title("市场走势与因子有效性")
    save_figure(fig, FIG_DIR / "h06_market")

    banner("完成")
    kv("耗时（分钟）", f"{(time.time() - t0) / 60:.1f}")
    kv("图表目录", str(FIG_DIR))


if __name__ == "__main__":
    main()