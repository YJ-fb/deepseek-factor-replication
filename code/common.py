# -*- coding: utf-8 -*-
"""
复刻与扩展检验的公共模块（common）
================================================================================
课程：案例实务分析（期末考核）

提供数据读取、截面处理、绩效计算与绘图的通用函数，供 run_replication.py 调用，
避免这些代码在脚本里重复编写：

    run_replication.py   三支核心因子的复刻、多因子回测与扩展检验

模块内容
--------
1. 路径管理      PROJECT_ROOT、DATA_DIR、result_dirs(tag)
2. 数据读取      read_matrix_csv、load_field、drop_dead_codes、load_company_info
3. 截面处理      winsorize_row、mad_clip_row、zscore_row、neutralize_frame
4. 检验与绩效    cross_section_ic、cross_section_groups、performance
5. 绘图          setup_plot_style、save_figure
6. 输出与提示    banner、kv、save_table

设计原则
--------
- 只沉淀通用的数据处理能力；因子公式、股票池口径、预处理流程属于研究设定，
  留在主脚本内部，便于阅读与复现。
- 每个函数只做一件事，输入输出都是 pandas 对象，可脱离主流程单独调用复核。
- 缺失值一律保留为 NaN，不做隐式填补；结构性错误（文件缺失、列名冲突）
  直接抛出异常，避免带着错误数据静默跑完。
================================================================================
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")          # 无图形界面环境下 TkAgg 会因缺少 init.tcl 报错
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================================
# 1. 路径与常量
# ============================================================================

# 代码位于 <项目根目录>/期末提交材料/code/，数据集在项目根目录的 dataset/ 下
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "dataset"
MARKETS = ("sh", "sz")          # 数据集中沪深两市分别存放，列名互不重叠
WEEKS_PER_YEAR = 52
DAYS_PER_YEAR = 252

# 三个脚本统一使用的配色，保证整套图的视觉一致
PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]


def result_dirs(tag: str) -> tuple[Path, Path, Path]:
    """创建并返回某个脚本的输出目录：tables（表格）、figures（图）、cache（中间结果）。"""
    base = PROJECT_ROOT / "results" / tag
    dirs = (base / "tables", base / "figures", base / "cache")
    for folder in dirs:
        folder.mkdir(parents=True, exist_ok=True)
    return dirs


def banner(title: str, char: str = "=", width: int = 80) -> None:
    """打印分节标题，与脚本内的"第 N 部分"编号一一对应，便于对照控制台与源码。"""
    print(f"\n{char * width}")
    print(title)
    print(char * width)


def kv(label: str, value: object, fmt: str | None = None) -> None:
    """打印一行"指标：取值"，统一缩进，避免各脚本各写一种格式。"""
    text = format(value, fmt) if (fmt and isinstance(value, (int, float, np.floating)) ) else value
    print(f"  {label:<24}{text}")


# ============================================================================
# 2. 数据读取
# ============================================================================

def read_matrix_csv(path: Path) -> pd.DataFrame:
    """读取"日期 × 股票代码"矩阵 CSV，统一索引类型、数值类型与重复日期处理。

    dataset 中 sz 文件的 2025-12-31 存在一行完全重复的记录，这里保留最后一条；
    若重复日期之间数值不同，则打印警告并在后续人工核查，程序不静默选择。
    """
    if not path.exists():
        raise FileNotFoundError(f"找不到数据文件：{path}")

    frame = pd.read_csv(path, index_col=0)
    frame.index = pd.to_datetime(frame.index, errors="coerce")
    frame = frame.loc[~frame.index.isna()]
    frame = frame.apply(pd.to_numeric, errors="coerce").sort_index()

    duplicated = frame.index[frame.index.duplicated(keep=False)].unique()
    if len(duplicated):
        for date in duplicated:
            block = frame.loc[[date]].to_numpy(dtype=float)
            if not np.array_equal(block[0], block[-1], equal_nan=True):
                warnings.warn(
                    f"{path.name} 的 {pd.Timestamp(date).date()} 存在数值不一致的重复行，"
                    "已保留最后一条，请核查原始数据。",
                    RuntimeWarning,
                )
        frame = frame.loc[~frame.index.duplicated(keep="last")]

    return frame


def load_field(field: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """读取沪深同名行情字段并横向合并为一个"日期 × 股票"面板。

    dataset 的 _sh 与 _sz 文件列名互不重叠（核对列名交集为空），
    因此直接按列拼接即可得到完整股票池；若出现同代码不同市场，
    视为数据异常并抛出，避免一只股票被算成两只。
    """
    frames = {}
    for market in MARKETS:
        path = DATA_DIR / f"{field}_{market}.csv"
        if path.exists():
            frames[market] = read_matrix_csv(path)
    if not frames:
        raise FileNotFoundError(f"dataset/ 下没有 {field}_sh.csv 或 {field}_sz.csv")

    overlap = pd.Index([])
    if len(frames) == 2:
        overlap = frames["sh"].columns.intersection(frames["sz"].columns)
    if len(overlap):
        raise ValueError(f"{field} 的沪深文件存在重复股票代码：{overlap.tolist()[:10]}")

    panel = pd.concat(frames.values(), axis=1).sort_index()
    if start is not None:
        panel = panel.loc[panel.index >= pd.Timestamp(start)]
    if end is not None:
        panel = panel.loc[panel.index <= pd.Timestamp(end)]
    return panel


def drop_dead_codes(close: pd.DataFrame, vol: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """剔除整列无行情的"僵尸代码"，并把成交量严格对齐到收盘价的索引与列。

    dataset 中存在 118 只股票：复权因子有值，但收盘价与成交量整列为空。
    这类代码永远进不了截面，若保留会虚增股票池规模、污染覆盖率统计。
    """
    has_quote = close.notna().any() & vol.notna().any()
    dropped = close.columns[~has_quote.to_numpy()].tolist()
    if dropped:
        print(f"  剔除整列无行情的股票：{len(dropped)} 只（示例 {dropped[:5]} ...）")
    close = close.loc[:, has_quote]
    vol = vol.reindex(index=close.index, columns=close.columns)
    return close, vol


def rebalance_dates(dates: pd.DatetimeIndex, rule: str = "W-FRI") -> pd.DatetimeIndex:
    """把交易日序列压缩为调仓日序列：每个周期取最后一个实际交易日。

    使用真实交易日而非日历日期，避免节假日、年末最后一个交易日在周末时
    取到不存在的日期。
    """
    dates = pd.DatetimeIndex(dates)
    periods = dates.to_period(rule)
    return pd.DatetimeIndex(pd.Series(dates).groupby(periods).max().to_numpy()).sort_values()


def load_company_info() -> pd.DataFrame:
    """读取 dataset/stk_company_info.csv：行业归属与上市日期。

    原始文件是长表，一行一条行业归类记录，末尾有空行，且个别股票因行业调整
    存在多条记录。这里解析日期后按 in_date 取最新一条，保证 ts_code 唯一，
    便于后续按股票代码 reindex。
    """
    path = DATA_DIR / "stk_company_info.csv"
    if not path.exists():
        raise FileNotFoundError(f"找不到公司信息文件：{path}")

    info = pd.read_csv(path, dtype=str)
    info = info.dropna(subset=["ts_code", "l1_name"]).copy()
    info["ts_code"] = info["ts_code"].str.strip()
    info = info.loc[info["ts_code"].ne("") & info["ts_code"].ne("nan")]

    for column in ("in_date", "out_date"):
        if column in info.columns:
            info[column] = pd.to_datetime(info[column], format="%Y%m%d", errors="coerce")

    info = info.sort_values(["ts_code", "in_date"], na_position="first")
    info = info.drop_duplicates("ts_code", keep="last")
    return info.set_index("ts_code")


# ============================================================================
# 3. 截面处理
# ============================================================================

def winsorize_row(values: pd.Series, limits: tuple[float, float] = (0.01, 0.99)) -> pd.Series:
    """按给定分位点做截面缩尾，把极端值压到边界上。"""
    valid = values.dropna()
    if valid.empty:
        return values
    lower, upper = valid.quantile(limits[0]), valid.quantile(limits[1])
    return values.clip(lower, upper)


def mad_clip_row(values: pd.Series, n: float = 3.0) -> pd.Series:
    """按中位数绝对偏差（MAD）做截面去极值，对分布尾部比标准差更稳健。"""
    median = values.median()
    mad = (values - median).abs().median()
    if not np.isfinite(mad) or mad == 0:
        return values
    return values.clip(median - n * mad, median + n * mad)


def zscore_row(values: pd.Series) -> pd.Series:
    """截面标准化：减均值、除标准差；标准差为零或缺失时只做中心化。"""
    mean, std = values.mean(), values.std()
    if not np.isfinite(std) or std == 0:
        return values - mean
    return (values - mean) / std


def residualize_row(values: pd.Series, caps: pd.Series,
                    dummies: pd.DataFrame | None = None) -> pd.Series:
    """给定同一截面的因子值与 ln(市值)，回归取残差（可选行业哑变量）。

    调用方负责事先把 values、caps、dummies 对齐到同一批股票代码上，
    本函数不再做任何筛选，保证"哪些股票进了这一期截面"完全由调用方决定。
    """
    codes = values.index
    y = values.to_numpy(float)
    blocks = [np.ones(len(codes)), caps.to_numpy(float)]
    if dummies is not None:
        blocks.append(dummies.reindex(codes).fillna(0).to_numpy(float))
    design = np.column_stack(blocks)
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    return pd.Series(y - design @ beta, index=codes, dtype=float)


def neutralize_frame(factor: pd.DataFrame,
                     log_mv: pd.DataFrame,
                     dummies: pd.DataFrame | None = None,
                     industry: pd.DataFrame | None = None,
                     min_stocks: int = 30) -> pd.DataFrame:
    """逐期截面回归取残差：因子 ~ 1 + ln(市值) [+ 行业哑变量]。

    因子与市值共线时，原始因子里混着"大市值涨得好"这类风格暴露；
    取残差后因子只保留剔除市值（与行业）后的个股信息，
    这是多因子合成前对齐 alpha 口径的标准做法。

    dummies：预先算好的行业哑变量矩阵（列 = 行业，行 = 股票代码），截面内所有行业
    都出现时，与逐期 get_dummies 等价，可省掉每期构造哑变量的开销。
    industry：逐期行业归属面板，与 dummies 二者提供其一即可。
    """
    aligned = factor.align(log_mv, join="inner")
    fac, mv = aligned
    rows = []

    for date in fac.index:
        values = fac.loc[date].dropna()
        caps = mv.loc[date].dropna()
        codes = values.index.intersection(caps.index)
        if len(codes) < min_stocks:
            continue

        if dummies is not None:
            block = dummies.reindex(codes).fillna(0)
        elif industry is not None and date in industry.index:
            labels = industry.loc[date].reindex(codes).fillna("UNKNOWN")
            block = pd.get_dummies(labels, drop_first=True).astype(float)
        else:
            block = None

        residual = residualize_row(values.loc[codes], caps.loc[codes], block)
        residual.name = date
        rows.append(residual)

    return pd.DataFrame(rows)


def forward_returns(prices: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """按给定调仓日序列计算"下一调仓日收盘价 / 本调仓日收盘价 − 1"。"""
    aligned = prices.reindex(dates)
    result = aligned.shift(-1).div(aligned).sub(1).iloc[:-1]
    result.index = dates[:-1]
    return result.replace([np.inf, -np.inf], np.nan)


# ============================================================================
# 4. 检验与绩效
# ============================================================================

def cross_section_ic(factor_row: pd.Series,
                     return_row: pd.Series,
                     min_stocks: int = 30,
                     min_unique: int = 2) -> tuple[float, float, int]:
    """单期截面 IC：返回 (Pearson IC, Spearman RankIC, 有效样本数)。

    样本量不足或因子/收益在截面上无差异时返回 NaN，交由调用方决定是否跳过该期。
    """
    valid = factor_row.notna() & return_row.notna() & np.isfinite(factor_row) & np.isfinite(return_row)
    x, y = factor_row[valid], return_row[valid]
    n = len(x)
    if n < min_stocks or x.nunique() < min_unique or y.nunique() < min_unique:
        return np.nan, np.nan, n
    return x.corr(y, method="pearson"), x.corr(y, method="spearman"), n


def cross_section_groups(score: pd.Series,
                         forward_return: pd.Series,
                         n_groups: int = 5,
                         min_stocks: int = 50,
                         method: str = "percentile") -> pd.Series | None:
    """按因子值升序等分 n_groups 组，返回各组下一期等权收益（索引 1..n_groups）。

    两种等分实现都保证各组股票数相差不超过 1 只，只在"边界那一只股票归左组还是右组"
    上有差别：
        percentile：名次占比 × 组数向上取整，边界按 (k/n) 判定；
        quantile  ：先 rank 再按分位点切分，边界按分位点插值判定。
    差异不超过每组 1 只股票，但会让回测净值在第 3—4 位小数上不同。为让报告表 2
    的既有数值可以逐位复现，各脚本在全局配置里显式声明自己的分组方法，不做隐式切换。
    """
    valid = score.notna() & forward_return.notna() & np.isfinite(score) & np.isfinite(forward_return)
    values, returns = score[valid], forward_return[valid]
    if len(values) < max(min_stocks, n_groups * 5):
        return None

    if method == "quantile":
        codes = pd.qcut(values.rank(method="first"), q=n_groups, labels=False, duplicates="drop")
        labels = pd.Series(np.asarray(codes, dtype=int) + 1, index=values.index)
    else:
        labels = np.ceil(values.rank(method="first", pct=True) * n_groups).clip(1, n_groups).astype(int)

    grouped = returns.groupby(labels).mean()
    if len(grouped) != n_groups:
        return None
    grouped.index = [int(i) for i in grouped.index]
    return grouped


def performance(returns: pd.Series, periods: int = WEEKS_PER_YEAR,
                sharpe_mode: str = "geom") -> dict:
    """组合绩效：年化收益、年化波动、夏普比率、最大回撤、累计收益、胜率。

    sharpe_mode="geom"：年化收益 / 年化波动（几何口径，多因子脚本与 cntd20 采用）；
    sharpe_mode="arith"：均值 / 标准差 × √期数（算术口径，factor5 与 std20 采用）。
    两种口径只在复利效应明显的高波动组合上才有可见差异，脚本在全局配置中显式指定，
    不做隐式切换。
    """
    ret = pd.Series(returns).dropna()
    if len(ret) < 2:
        return {"n": len(ret), "annual_return": np.nan, "annual_vol": np.nan, "sharpe": np.nan,
                "max_drawdown": np.nan, "cum_return": np.nan, "win_rate": np.nan}

    nav = (1 + ret).cumprod()
    annual_return = nav.iloc[-1] ** (periods / len(ret)) - 1 if nav.iloc[-1] > 0 else np.nan
    annual_vol = ret.std(ddof=1) * np.sqrt(periods)
    if sharpe_mode == "arith":
        sharpe = ret.mean() / ret.std(ddof=1) * np.sqrt(periods) if ret.std(ddof=1) > 0 else np.nan
    else:
        sharpe = annual_return / annual_vol if annual_vol > 0 else np.nan

    return {
        "n": len(ret),
        "annual_return": annual_return,
        "annual_vol": annual_vol,
        "sharpe": sharpe,
        "max_drawdown": (nav / nav.cummax() - 1).min(),
        "cum_return": nav.iloc[-1] - 1,
        "win_rate": (ret > 0).mean(),
    }


# ============================================================================
# 5. 绘图
# ============================================================================

def setup_plot_style() -> None:
    """统一字体与负号显示，保证三套图在报告里外观一致。"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 110
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25


def save_figure(fig: plt.Figure, stem: Path, dpi: int = 300) -> None:
    """同时输出位图 png 与矢量 pdf：png 供报告预览，pdf 便于排版放大不失真。"""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(suffix), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# 6. 输出
# ============================================================================

def save_table(frame: pd.DataFrame | pd.Series, path: Path, index: bool = True) -> None:
    """统一以 utf-8-sig 写出表格，Excel 直接打开不会乱码。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, encoding="utf-8-sig", index=index)
