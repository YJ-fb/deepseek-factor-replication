# -*- coding: utf-8 -*-
"""
复刻流程的公共底座（pipeline）
================================================================================
复刻对象：信达证券《深度学习揭秘系列之三：用 DeepSeek 优化价量因子》（2025-03-21）

小组分工为三人各自复刻一支因子、最后合并为多因子模型。为了让三人的结果可比，
数据口径（样本区间、股票池、调仓频率）、预处理（缩尾 → 标准化 → 联合中性化）、
检验方法（RankIC、IC 衰减、秩自相关、Fama-MacBeth、五分组、多空组合）以及绩效
口径（周频、几何年化、单边成本）统一放在本模块，供下列脚本共同调用：

    factor_std20.py     复刻 std20 改写族（主因子 std20_opti_2）
    factor_corr20.py    复刻 corr20
    factor_qtld20.py    复刻 qtld20
    run_multifactor.py  三支因子合成、Size+BP 基准、研究模型与扩展检验

本模块只提供“怎么算”，不含任何一支因子的结论，也不写任何图表；
每支因子的表达式在 operators.py 的 build_all() 中，由各自负责的同学核对。

================================================================================
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import operators
from common import (cross_section_groups, cross_section_ic, drop_dead_codes,
                    forward_returns, load_company_info, load_field, performance,
                    rebalance_dates, winsorize_row, zscore_row)

# ------------------------------------------------------------------ 全局设定
START, END = "2020-01-02", "2025-12-31"
TRAIN_END = pd.Timestamp("2023-12-31")
TEST_START = pd.Timestamp("2024-01-01")
MIN_STOCKS = 50          # 单期截面最少股票数
WINSOR = (0.01, 0.99)    # 截面缩尾分位点
COST_BPS = 10.0          # 单边交易成本（万分之十）
TOP_Q = 0.20             # 纯多头组合持有得分最高的 20%
WINDOW = 20              # 因子窗口（交易日）
N_GROUP = 5              # 分组数

CORE = ["std20_opti_2", "corr20", "qtld20"]
REWRITE = ["std20", "std20_opti_1", "std20_opti_2", "std20_opti_3"]   # 研报对 std20 的三次改写
GENERATED = ["gen1", "gen2", "gen3", "gen4", "gen5"]                 # 研报表 9 的生成因子
FACTORS = REWRITE + GENERATED + ["corr20", "qtld20"]

# 研报表 1 的 29 支原始因子（用于复刻保真度校验）
ORIGINAL29 = ["std20", "beta20", "cntd20", "cntn20", "cntp20", "imax20", "imin20", "imxd20",
              "ma20", "max20", "min20", "qtld20", "qtlu20", "rank20", "resi20", "roc20",
              "rsqr20", "rsv20", "sumd20", "sumn20", "sump20", "vma20", "vstd20", "vsumd20",
              "vsumn20", "vsump20", "wvma20", "cord20", "corr20"]

# 研报披露的 RankIC 均值（表 1、表 3、表 9）
REPORT_IC = {
    "std20": 0.0403, "beta20": 0.0499, "cntd20": 0.0225, "cntn20": 0.0207, "cntp20": 0.0213,
    "imax20": 0.0337, "imin20": 0.0259, "imxd20": 0.0386, "ma20": 0.0689, "max20": 0.0107,
    "min20": 0.0748, "qtld20": 0.0734, "qtlu20": 0.0573, "rank20": 0.0564, "resi20": 0.0368,
    "roc20": 0.0668, "rsqr20": 0.0015, "rsv20": 0.0451, "sumd20": 0.0524, "sumn20": 0.0524,
    "sump20": 0.0524, "vma20": 0.0361, "vstd20": 0.0059, "vsumd20": 0.0428, "vsumn20": 0.0428,
    "vsump20": 0.0428, "wvma20": 0.0177, "cord20": 0.0509, "corr20": 0.0458,
}

# 研报披露的 RankIC 均值与 ICIR（表 1、表 3、表 9）
REPORT_STATS = {
    "std20": (0.0403, 0.31), "std20_opti_1": (0.0618, 0.42),
    "std20_opti_2": (0.0780, 0.55), "std20_opti_3": (0.0701, 0.79),
    "gen1": (0.0674, 0.83), "gen2": (0.0656, 0.82), "gen3": (0.0876, 0.87),
    "gen4": (0.0620, 0.87), "gen5": (0.0587, 0.90),
    "corr20": (0.0458, 0.68), "qtld20": (0.0734, 0.66),
}

C_RES, C_BASE, C_HS, C_LIGHT, C_GOLD = "#c0392b", "#2c6fbb", "#7f7f7f", "#9fb6cd", "#e08e0b"


# ====================================================================== 1. 数据
def load_market() -> dict:
    """读取原始行情与财务字段，划定股票池，生成周频前向收益。

    返回的字典包含后续所有步骤需要的面板与索引，三人共用同一份口径。
    """
    names = ["close", "high", "low", "open", "vol", "amount", "adj_factor",
             "total_mv", "pb", "pe_ttm", "is_st"]
    fields = {n: load_field(n, START, END) for n in names}
    dates, codes = fields["close"].index, fields["close"].columns
    fields = {n: f.reindex(index=dates, columns=codes).astype("float32") for n, f in fields.items()}

    close, volume = drop_dead_codes(fields["close"], fields["vol"])
    dates, codes = close.index, close.columns
    fields = {n: f.reindex(index=dates, columns=codes) for n, f in fields.items()}

    info = load_company_info()
    industry = info.reindex(codes)["l1_name"].fillna("UNKNOWN").astype(str)
    in_date = pd.to_datetime(info.reindex(codes)["in_date"], errors="coerce")
    dummies = pd.get_dummies(industry, drop_first=True, dtype=float).reindex(codes).fillna(0)

    adj = fields["adj_factor"].fillna(1.0)
    adj_close = (fields["close"] * adj).astype("float64")
    log_mv = np.log(fields["total_mv"].where(fields["total_mv"] > 0)).replace([np.inf, -np.inf], np.nan)
    bp = (1.0 / fields["pb"].where(fields["pb"] > 0)).replace([np.inf, -np.inf], np.nan)
    reb = rebalance_dates(dates)

    # 股票池：非 ST、市值 > 0、有行情、上市满 365 个自然日
    is_st = fields["is_st"].reindex(reb)
    mv = fields["total_mv"].reindex(reb)
    px = adj_close.reindex(reb)
    listed = pd.DataFrame(True, index=reb, columns=codes)
    for i, d in enumerate(reb):
        listed.iloc[i] = ((d - in_date).dt.days >= 365).to_numpy()
    mask = (is_st.ne(1) & mv.gt(0) & px.notna() & listed).fillna(False)

    fwd = forward_returns(adj_close, reb)
    fwd_k = {}
    for k in range(1, 7):
        a = adj_close.reindex(reb)
        r = a.shift(-k).div(a).sub(1).iloc[:-k]
        fwd_k[k] = r.replace([np.inf, -np.inf], np.nan)

    base = {"open": (fields["open"] * adj).astype("float64"),
            "high": (fields["high"] * adj).astype("float64"),
            "low": (fields["low"] * adj).astype("float64"),
            "close": adj_close,
            "volume": fields["vol"].astype("float64"),
            "amount": fields["amount"].astype("float64")}

    return {"dates": dates, "codes": codes, "reb": reb, "mask": mask, "fwd": fwd, "fwd_k": fwd_k,
            "base": base, "log_mv": log_mv, "bp": bp, "dummies": dummies,
            "adj_close": adj_close, "mv": mv,
            "n_all": int(mask.to_numpy().sum())}


def build_raw(market: dict, names: list) -> dict:
    """按 operators.build_all() 中的表达式构造因子，并对齐到调仓日。"""
    fns = operators.build_all(market["base"])
    raw = {}
    for name in names:
        panel = fns[name]().replace([np.inf, -np.inf], np.nan).reindex(market["reb"])
        raw[name] = panel.astype("float32")
    return raw


def coverage(market: dict, raw: dict) -> dict:
    """各因子在股票池内的覆盖率，用于检查表达式是否构造正确。"""
    n_all = market["n_all"]
    return {n: float(p.where(market["mask"]).notna().to_numpy().sum() / n_all) for n, p in raw.items()}


# ====================================================================== 2. 预处理
def preprocess(market: dict, raw: dict, names: list, reb: pd.DatetimeIndex | None = None) -> dict:
    """截面缩尾 → 标准化 → 对 ln 市值、BP 与行业哑变量联合回归取残差。"""
    mask, codes = market["mask"], market["codes"]
    log_mv, bp, dummies = market["log_mv"], market["bp"], market["dummies"]
    reb = market["reb"] if reb is None else reb
    neutral = {}
    for name in names:
        rows = {}
        for date in reb:
            values = raw[name].loc[date][mask.loc[date]].dropna()
            caps = log_mv.loc[date].reindex(values.index).dropna()
            books = bp.loc[date].reindex(values.index).dropna()
            cs = values.index.intersection(caps.index).intersection(books.index)
            if len(cs) < MIN_STOCKS:
                rows[date] = pd.Series(np.nan, index=codes)
                continue
            z = zscore_row(winsorize_row(values.loc[cs], WINSOR))
            X = np.column_stack([
                np.ones(len(cs)),
                zscore_row(caps.loc[cs]).to_numpy(),
                zscore_row(winsorize_row(books.loc[cs], WINSOR)).to_numpy(),
                dummies.reindex(cs).fillna(0).to_numpy(),
            ])
            y = z.to_numpy(float)
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            rows[date] = zscore_row(pd.Series(y - X @ beta, index=cs)).reindex(codes)
        neutral[name] = pd.DataFrame(rows).T.astype("float32")
    return neutral


# ====================================================================== 3. 工具
def ic_stats(s: pd.Series) -> dict:
    s = s.dropna()
    n = len(s)
    if n < 4:
        return {"ic": np.nan, "std": np.nan, "icir": np.nan, "t": np.nan, "pos": np.nan, "n": n}
    std = s.std(ddof=1)
    return {"ic": s.mean(), "std": std, "icir": s.mean() / std if std > 0 else np.nan,
            "t": s.mean() / std * np.sqrt(n) if std > 0 else np.nan,
            "pos": (s > 0).mean(), "n": n}


def ic_series(panel: pd.DataFrame, ret: pd.DataFrame) -> pd.Series:
    """逐期截面 Spearman 秩相关系数（RankIC）。"""
    vals = {}
    for date in panel.index:
        if date not in ret.index:
            continue
        _, ric, _ = cross_section_ic(panel.loc[date], ret.loc[date])
        if np.isfinite(ric):
            vals[date] = ric
    return pd.Series(vals).sort_index()


def nw_t(x, lags: int = 3) -> float:
    """Newey-West 调整后的 t 统计量（滞后 lags 阶）。"""
    x = np.asarray(x, dtype=float)
    n = len(x)
    e = x - x.mean()
    v = e @ e / n
    for l in range(1, lags + 1):
        v += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return float(x.mean() / np.sqrt(v / n)) if v > 0 else np.nan


def fm_regression(neutral: dict, names: list, fwd: pd.DataFrame):
    """Fama-MacBeth：逐期截面 OLS，r_{i,t+1} = a_t + Σ b_{k,t} f_{k,i,t} + e。"""
    coefs, r2s = [], []
    for date in neutral[names[0]].index:
        if date not in fwd.index:
            continue
        frame = pd.DataFrame({n: neutral[n].loc[date] for n in names})
        frame["r"] = fwd.loc[date] * 100          # 周收益，单位 %
        frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
        if len(frame) < 100:
            continue
        y = frame["r"].to_numpy()
        X = np.column_stack([np.ones(len(frame)), frame[names].to_numpy()])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ beta
        sst = ((y - y.mean()) ** 2).sum()
        coefs.append(pd.Series(beta[1:], index=names, name=date))
        r2s.append(1 - (resid @ resid) / sst if sst > 0 else np.nan)
    return pd.DataFrame(coefs), pd.Series(r2s, index=[c.name for c in coefs])


def long_only(score: pd.DataFrame, fwd: pd.DataFrame, cost_bps: float = COST_BPS,
              quantile: float = TOP_Q) -> dict:
    """纯多头：每期持有得分最高的 quantile 比例股票，等权，下一周收益扣单边成本。"""
    rets, turns, idx, prev = [], [], [], None
    for date in score.index:
        if date not in fwd.index:
            continue
        s = score.loc[date].dropna()
        r = fwd.loc[date]
        common = s.index.intersection(r.dropna().index)
        if len(common) < 100:
            continue
        s = s[common]
        n = max(int(len(s) * quantile), 1)
        codes = s.nlargest(n).index
        turn = 0.0 if prev is None else len(codes.difference(prev)) / n
        prev = codes
        rets.append(r[codes].mean() - turn * cost_bps / 1e4)
        turns.append(turn)
        idx.append(date)
    series = pd.Series(rets, index=pd.DatetimeIndex(idx))
    perf = performance(series, periods=52, sharpe_mode="geom")
    perf["turnover"] = float(np.mean(turns)) if turns else np.nan
    return {"series": series, **perf}


def long_short(score: pd.DataFrame, fwd: pd.DataFrame, cost_bps: float = COST_BPS,
               quantile: float = TOP_Q) -> dict:
    """多空：做多得分最高 quantile、做空最低 quantile，双边计成本。"""
    rets, idx, pl, ps = [], [], None, None
    for date in score.index:
        if date not in fwd.index:
            continue
        s = score.loc[date].dropna()
        r = fwd.loc[date]
        common = s.index.intersection(r.dropna().index)
        if len(common) < 100:
            continue
        s = s[common]
        n = max(int(len(s) * quantile), 1)
        lg, sh = s.nlargest(n).index, s.nsmallest(n).index
        turn = 0.0 if pl is None else (len(lg.difference(pl)) + len(sh.difference(ps))) / n
        pl, ps = lg, sh
        rets.append(r[lg].mean() - r[sh].mean() - turn * cost_bps / 1e4)
        idx.append(date)
    series = pd.Series(rets, index=pd.DatetimeIndex(idx))
    perf = performance(series, periods=52, sharpe_mode="geom")
    perf["turnover"] = np.nan
    return {"series": series, **perf}


def combine(neutral: dict, names: list, weights: dict) -> pd.DataFrame:
    out = None
    for n in names:
        part = neutral[n].mul(weights[n])
        out = part if out is None else out.add(part, fill_value=0)
    return out


def yearly(ser: pd.Series) -> pd.Series:
    return (1 + ser).groupby(ser.index.year).prod() - 1


def drawdown(ser: pd.Series) -> pd.Series:
    nav = (1 + ser).cumprod()
    return nav / nav.cummax() - 1


def excess(a: pd.Series, b: pd.Series) -> pd.Series:
    idx = a.index.intersection(b.index)
    return (1 + a[idx]) / (1 + b[idx]) - 1


def smooth(score: pd.DataFrame, lam: float) -> pd.DataFrame:
    """信号平滑：s'_t = λ·s_t + (1−λ)·s'_{t−1}；新进入股票池的用当期值，剔除的保持缺失。"""
    out, prev = {}, None
    for date in score.index:
        cur = score.loc[date]
        if prev is None:
            val = cur
        else:
            p = prev.reindex(cur.index)
            val = (lam * cur + (1 - lam) * p).where(p.notna(), cur).where(cur.notna())
        out[date] = val
        prev = val
    return pd.DataFrame(out).T


def index_returns(path: Path, rebalances: pd.DatetimeIndex) -> pd.Series:
    idx = pd.read_csv(path, index_col=0, parse_dates=True)["close"]
    px = idx.reindex(rebalances)
    ret = px.shift(-1).div(px).sub(1).iloc[:-1]
    ret.index = rebalances[:-1]
    return ret.dropna()


# ====================================================================== 4. 单因子检验
def factor_direction(ic_raw: dict) -> dict:
    """因子方向：以训练期原始 RankIC 的符号为准（负向因子取反后数值越大越好）。"""
    direction = {}
    for n, s in ic_raw.items():
        tr = s.loc[s.index <= TRAIN_END].mean()
        direction[n] = -1 if tr < 0 else 1
    return direction


def decay_row(panel: pd.DataFrame, fwd_k: dict, direction: int) -> dict:
    """因子与未来 1—6 周累计收益的 RankIC 均值。"""
    return {f"{k}周": ic_series(panel, fwd_k[k]).mean() * direction for k in fwd_k}


def autocorr_row(panel: pd.DataFrame) -> dict:
    """相邻 1—4 期的截面秩自相关，衡量因子取值的稳定性。"""
    row = {}
    for k in (1, 2, 3, 4):
        a, b = panel.iloc[:-k], panel.iloc[k:]
        vals = []
        for i in range(0, a.shape[0], 4):
            x, y = a.iloc[i].dropna(), b.iloc[i].dropna()
            common = x.index.intersection(y.index)
            if len(common) > 50:
                vals.append(x[common].rank().corr(y[common].rank()))
        row[f"lag{k}"] = float(np.mean(vals))
    return row


def group_means(panel: pd.DataFrame, fwd: pd.DataFrame, reb: pd.DatetimeIndex) -> pd.Series:
    """按因子值等分 N_GROUP 组，返回各组周均收益。"""
    rows = []
    for date in reb:
        if date not in fwd.index:
            continue
        g = cross_section_groups(panel.loc[date], fwd.loc[date], n_groups=N_GROUP)
        if g is not None and len(g) == N_GROUP:
            rows.append(g.rename(date))
    return pd.DataFrame(rows).mean()


def single_report(name: str, market: dict, raw: dict, neutral: dict, direction: int) -> dict:
    """一支因子的单因子检验汇总（三人各自调用一次）。"""
    fwd = market["fwd"]
    ic_n, ic_r = ic_series(neutral[name], fwd), ic_series(raw[name].where(market["mask"]), fwd)
    d = direction
    tr, te = ic_n.loc[ic_n.index <= TRAIN_END], ic_n.loc[ic_n.index >= TEST_START]
    a, b, full, raw_all = ic_stats(tr), ic_stats(te), ic_stats(ic_n), ic_stats(ic_r)

    gm = group_means(neutral[name].mul(d), fwd, market["reb"])
    ls = long_short(neutral[name].mul(d), fwd)

    row = {
        "因子": name,
        "方向": "负向" if d < 0 else "正向",
        "研报RankIC": REPORT_STATS[name][0], "研报ICIR": REPORT_STATS[name][1],
        "原始RankIC": raw_all["ic"] * d, "中性化RankIC": full["ic"] * d,
        "RankIC标准差": full["std"], "ICIR": full["icir"] * d,
        "IC为正比例": (ic_n * d > 0).mean(),
        "训练期RankIC": a["ic"] * d, "训练期ICIR": a["icir"] * d,
        "验证期RankIC": b["ic"] * d, "验证期ICIR": b["icir"] * d,
        "t值_NW3": nw_t(ic_n * d),
        "多空年化": ls["annual_return"], "多空夏普": ls["sharpe"], "多空最大回撤": ls["max_drawdown"],
    }
    return {"row": row, "ic": ic_n, "ic_raw": ic_r, "group_mean": gm, "ls": ls,
            "decay": decay_row(neutral[name], market["fwd_k"], d), "autocorr": autocorr_row(neutral[name])}


def print_single(res: dict) -> None:
    """把单因子结果与研报披露值并列打印，便于逐支核对。"""
    r = res["row"]
    print(f"  因子 {r['因子']}（{r['方向']}）")
    print(f"    研报披露 RankIC {r['研报RankIC']:.2%}、ICIR {r['研报ICIR']:.2f}")
    print(f"    本样本复刻 RankIC {r['中性化RankIC']:.2%}、ICIR {r['ICIR']:.2f}、t 值 {r['t值_NW3']:.2f}")
    print(f"    训练期 {r['训练期RankIC']:.2%} / {r['训练期ICIR']:.2f}，"
          f"验证期 {r['验证期RankIC']:.2%} / {r['验证期ICIR']:.2f}")
    print(f"    五分组周均收益：" + "、".join(f"G{i+1} {v:.2%}" for i, v in enumerate(res["group_mean"])))
    print(f"    多空组合年化 {r['多空年化']:.2%}、夏普 {r['多空夏普']:.2f}、最大回撤 {r['多空最大回撤']:.2%}")