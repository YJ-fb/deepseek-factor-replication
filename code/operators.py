# -*- coding: utf-8 -*-
"""Qlib 算子与研报因子表达式（信达 2025-03-21，Alpha158，窗口 20）。

只实现研报表 1/表 3/表 5—表 9 中给出的、且本数据集字段（开高低收、成交量、成交额）
可以支撑的表达式。所有函数输入输出都是"日期 × 股票"的 DataFrame，
返回与输入同形状的结果，缺失保持 NaN。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

EPS = 1e-12


# ------------------------------------------------------------------ 基础算子 --
def ref(df: pd.DataFrame, n: int = 1) -> pd.DataFrame:
    return df.shift(n)


def tmean(df, d):
    return df.rolling(d, min_periods=d).mean()


def tstd(df, d):
    return df.rolling(d, min_periods=d).std(ddof=0)


def tmax(df, d):
    return df.rolling(d, min_periods=d).max()


def tmin(df, d):
    return df.rolling(d, min_periods=d).min()


def tsum(df, d):
    return df.rolling(d, min_periods=d).sum()


def tquantile(df, d, q):
    return df.rolling(d, min_periods=d).quantile(q)


def ema(df, d):
    return df.ewm(span=d, adjust=False, min_periods=d).mean()


def wma(df, d):
    """线性加权移动平均，权重 1..d（近端最大）。"""
    weights = np.arange(1, d + 1, dtype=float)
    weights /= weights.sum()
    return df.rolling(d, min_periods=d).apply(lambda x: np.dot(x, weights), raw=True)


def greater(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(np.maximum(a.to_numpy(dtype="float64"), b.to_numpy(dtype="float64")),
                        index=a.index, columns=a.columns)


def lesser(a, b):
    return pd.DataFrame(np.minimum(a.to_numpy(dtype="float64"), b.to_numpy(dtype="float64")),
                        index=a.index, columns=a.columns)


def sign(df):
    return np.sign(df)


def power(df, p):
    return df.pow(p)


def log(df):
    return np.log(df.where(df > 0))


def absv(df):
    return df.abs()


# ------------------------------------------------------- 滚动回归类算子（解析解） --
def _linreg_parts(df: pd.DataFrame, d: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """返回 (斜率, 最新点残差, R²)，三个量共用同一组累计和。"""
    y = df.astype("float64")
    t = pd.Series(np.arange(len(df), dtype=float), index=df.index)
    s1 = y.rolling(d, min_periods=d).sum().to_numpy()
    s2 = y.mul(t, axis=0).rolling(d, min_periods=d).sum().to_numpy()
    syy = y.pow(2).rolling(d, min_periods=d).sum().to_numpy()
    sxx = d * (d * d - 1) / 12.0
    b_num = s2 - t.to_numpy()[:, None] * s1 + (d - 1) / 2.0 * s1
    b = b_num / sxx
    mean = s1 / d
    fitted_last = mean + b * (d - 1) / 2.0
    resid = y.to_numpy() - fitted_last
    sst = syy - s1 ** 2 / d
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = (b ** 2) * sxx / sst
    idx, cols = df.index, df.columns
    return (pd.DataFrame(b, index=idx, columns=cols),
            pd.DataFrame(resid, index=idx, columns=cols),
            pd.DataFrame(r2, index=idx, columns=cols))


def slope(df: pd.DataFrame, d: int) -> pd.DataFrame:
    """窗口内 y 关于 x=0..d−1 的最小二乘斜率（Qlib Slope）。"""
    return _linreg_parts(df, d)[0]


def resi(df: pd.DataFrame, d: int) -> pd.DataFrame:
    """窗口线性回归在最新一点上的残差。"""
    return _linreg_parts(df, d)[1]


def rsqr(df: pd.DataFrame, d: int) -> pd.DataFrame:
    """窗口线性回归的 R²。"""
    return _linreg_parts(df, d)[2]


def _window_op(df: pd.DataFrame, d: int, fn, chunk: int = 120, fill: float | None = None):
    """按列分块做滑动窗口运算，控制内存；fn 接收 (T−d+1, n, d) 的数组。

    fill 用于 argmax/argmin 这类不允许全 NaN 切片的算子：先把缺失填成哨兵值，
    算完再用 valid 掩码把无效窗口抹回 NaN。
    """
    arr = df.to_numpy(dtype="float32")
    out = np.full(arr.shape, np.nan, dtype="float32")
    ncol = arr.shape[1]
    for start in range(0, ncol, chunk):
        stop = min(start + chunk, ncol)
        block = arr[:, start:stop]
        view = sliding_window_view(block, d, axis=0)          # (T−d+1, n, d)
        valid = ~np.isnan(view).any(axis=2)                   # (T−d+1, n)
        safe = np.where(np.isnan(view), fill, view) if fill is not None else view
        res = fn(safe)
        res = np.where(valid, res, np.nan)
        out[d - 1:, start:stop] = res
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def idx_max(df: pd.DataFrame, d: int) -> pd.DataFrame:
    """窗口内最大值距当前的天数（0 = 当天就是最高）。"""
    return _window_op(df, d, lambda v: (d - 1) - np.argmax(v, axis=2), fill=-np.inf)


def idx_min(df: pd.DataFrame, d: int) -> pd.DataFrame:
    return _window_op(df, d, lambda v: (d - 1) - np.argmin(v, axis=2), fill=np.inf)


def ts_rank(df: pd.DataFrame, d: int) -> pd.DataFrame:
    """当前值在窗口内的百分位（0—1）。"""
    return _window_op(df, d, lambda v: (v <= v[:, :, -1:]).mean(axis=2))


def corr(x: pd.DataFrame, y: pd.DataFrame, d: int) -> pd.DataFrame:
    """滚动相关：用和的闭式解，避免逐列 apply。"""
    mx = x.rolling(d, min_periods=d).mean()
    my = y.rolling(d, min_periods=d).mean()
    mxy = (x * y).rolling(d, min_periods=d).mean()
    mxx = x.pow(2).rolling(d, min_periods=d).mean()
    myy = y.pow(2).rolling(d, min_periods=d).mean()
    cov = mxy - mx * my
    vx = (mxx - mx.pow(2)).clip(lower=0)
    vy = (myy - my.pow(2)).clip(lower=0)
    return cov / np.sqrt(vx * vy).replace(0, np.nan)


# ---------------------------------------------------------------- 因子定义 --
D = 20


def _bump(base: dict) -> dict:
    return base


def build_all(base: dict) -> dict[str, callable]:
    """返回 {因子名: 构造函数}，构造函数接收 base 字典，输出日频因子面板。"""
    o, h, l, c = base["open"], base["high"], base["low"], base["close"]
    v, a = base["volume"], base["amount"]
    vwap = (a / v.where(v > 0)).replace([np.inf, -np.inf], np.nan)
    ret = c.pct_change()
    prev = ref(c, 1)

    day_up = (c > prev).astype("float64").where(c.notna() & prev.notna())
    day_dn = (c < prev).astype("float64").where(c.notna() & prev.notna())
    delta = c - prev
    vol_chg = v - ref(v, 1)

    tr3 = greater(h - l, greater(absv(h - prev), absv(l - prev)))

    f = {}

    # ---- 表 1 / 表 3 的 29 个窗口 20 因子
    f["std20"] = lambda: tstd(c, D) / c
    f["beta20"] = lambda: slope(c, D) / c
    f["cntd20"] = lambda: tmean(day_up, D) - tmean(day_dn, D)
    f["cntn20"] = lambda: tmean(day_dn, D)
    f["cntp20"] = lambda: tmean(day_up, D)
    f["imax20"] = lambda: idx_max(h, D) / D
    f["imin20"] = lambda: idx_min(l, D) / D
    f["imxd20"] = lambda: (idx_max(h, D) - idx_min(l, D)) / D
    f["ma20"] = lambda: tmean(c, D) / c
    f["max20"] = lambda: tmax(h, D) / c
    f["min20"] = lambda: tmin(l, D) / c
    f["qtld20"] = lambda: tquantile(c, D, 0.2) / c
    f["qtlu20"] = lambda: tquantile(c, D, 0.8) / c
    f["rank20"] = lambda: ts_rank(c, D)
    f["resi20"] = lambda: resi(c, D) / c
    f["roc20"] = lambda: ref(c, D) / c
    f["rsqr20"] = lambda: rsqr(c, D)
    f["rsv20"] = lambda: (c - tmin(l, D)) / (tmax(h, D) - tmin(l, D) + EPS)
    f["sumd20"] = lambda: (tsum(delta.clip(lower=0), D) - tsum((-delta).clip(lower=0), D)) / (tsum(delta.abs(), D) + EPS)
    f["sumn20"] = lambda: tsum((-delta).clip(lower=0), D) / (tsum(delta.abs(), D) + EPS)
    f["sump20"] = lambda: tsum(delta.clip(lower=0), D) / (tsum(delta.abs(), D) + EPS)
    f["vma20"] = lambda: tmean(v, D) / (v + EPS)
    f["vstd20"] = lambda: tstd(v, D) / (v + EPS)
    f["vsumd20"] = lambda: (tsum(vol_chg.clip(lower=0), D) - tsum((-vol_chg).clip(lower=0), D)) / (tsum(vol_chg.abs(), D) + EPS)
    f["vsumn20"] = lambda: tsum((-vol_chg).clip(lower=0), D) / (tsum(vol_chg.abs(), D) + EPS)
    f["vsump20"] = lambda: tsum(vol_chg.clip(lower=0), D) / (tsum(vol_chg.abs(), D) + EPS)
    f["wvma20"] = lambda: tstd(ret.abs() * v, D) / (tmean(ret.abs() * v, D) + EPS)
    f["cord20"] = lambda: corr(c / prev.replace(0, np.nan), log(v / ref(v, 1) + 1), D)
    f["corr20"] = lambda: corr(c, log(v + 1), D)

    # ---- std20 的三次改进（表 3 / 正文）
    f["std20_opti_1"] = lambda: tmean(tr3, D) / c
    f["std20_opti_2"] = lambda: ema(tr3 * v, D) / ema(v, D) / c
    tr4 = greater(tr3, absv(o - prev))
    f["std20_opti_3"] = lambda: (ema(tr4 * sign(c - prev + 1e-5) * v, D) / ema(v, D) / c)

    # ---- 表 9 中 ICIR > 0.8 的 5 个生成因子（原文表达式，方向均为负向）
    g1_up = greater(c - prev, 0 * c) * power(c / prev - 1, 2) * v
    g1_dn = greater(prev - c, 0 * c) * power(prev / c - 1, 2) * v
    f["gen1"] = lambda: ema(g1_up, D) / ema(v, D) - ema(g1_dn, D) / ema(v, D)

    vr = v / ema(v, D)
    r = c / prev - 1
    resi_c = resi(c, D)
    f["gen2"] = lambda: ema(r * sign(v - ema(v, D)) * absv(r), D) / tstd(r, D)
    f["gen3"] = lambda: ema(greater(h - prev, absv(c - ref(l, 1))) * r * vr, D) / tstd(resi_c, D)
    f["gen4"] = lambda: ema(r * (v / ref(v, 1) - 1), D) / tstd(r, D)
    f["gen5"] = lambda: ema(r * sign(v / ref(v, 1) - 1), D) / tstd(r, D)

    return f
