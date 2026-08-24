#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ETF 动量轮动回测（菱少侠帖中的规则）

策略 A（四资产简化版，对应帖中 245% 那组参数）
  标的: 黄金 / 纳指 / 创业板 / 上证180
  每周一调仓，持有 1 只
  过滤: 收盘价 > MA20
  打分: ROC25（动量计算周期 25）
  若无人入选则空仓

策略 B（完整规则，对应帖中筛选 + Top5）
  标的: A 股核心 + 可买的跨境 ETF + 黄金
  每周一调仓，最多持有 5 只等权
  入选硬过滤:
      EMA60 > EMA120
      Close > MA120 * 1.005
      ROC20 > 0
      ROC60 > 0
  打分: ROC20 * 1.0 + ROC60 * 1.5
  卖出: 掉出 Top5 清仓；ROC20 < 0 减半仓；价格跌破成本的 80% 硬止损
  不足 5 只时剩余资金空仓
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import AmazingData as ad

OUT = Path(os.environ.get("ROTATION_OUT", "/tmp/rotation_out"))
OUT.mkdir(parents=True, exist_ok=True)

JQ_TO_AD = {
    "518880.XSHG": "518880.SH",
    "513100.XSHG": "513100.SH",
    "159915.XSHE": "159915.SZ",
    "510180.XSHG": "510180.SH",
    "510300.XSHG": "510300.SH",
    "588000.XSHG": "588000.SH",
    "510500.XSHG": "510500.SH",
    "512880.XSHG": "512880.SH",
    "510880.XSHG": "510880.SH",
    "513500.XSHG": "513500.SH",
    "513600.XSHG": "513600.SH",
    "513520.XSHG": "513520.SH",
    "513080.XSHG": "513080.SH",
    "159959.XSHE": "159959.SZ",
    "513890.XSHG": "513890.SH",
    "513550.XSHG": "513550.SH",
    "159605.XSHE": "159605.SZ",
}

POOL_A = ["518880.SH", "513100.SH", "159915.SZ", "510180.SH"]
POOL_B_POST = [
    "510300.SH", "588000.SH", "159915.SZ", "510500.SH", "512880.SH", "510880.SH",
    "513100.SH", "513500.SH", "513600.SH",
    "513520.SH", "513080.SH",
    "159959.SZ", "513890.SH", "513550.SH",
    "159605.SZ",
    "518880.SH",
]
BENCHMARK = "000300.SH"
WARMUP_START = 20200101
BACKTEST_START = 20210104
POST_END = 20260601


def login() -> None:
    missing = [k for k in ("AD_USERNAME", "AD_PASSWORD", "AD_HOST", "AD_PORT") if not os.environ.get(k)]
    if missing:
        raise SystemExit(f"缺少环境变量: {', '.join(missing)}")
    ad.login(
        username=os.environ["AD_USERNAME"],
        password=os.environ["AD_PASSWORD"],
        host=os.environ["AD_HOST"],
        port=int(os.environ["AD_PORT"]),
    )


def kline_field(kline_dict: dict, field: str) -> pd.DataFrame:
    series = {}
    for code, df in kline_dict.items():
        if df is None or getattr(df, "empty", True) or field not in df.columns:
            continue
        s = df.copy()
        if "kline_time" in s.columns:
            s = s.set_index("kline_time")
        s.index = pd.to_datetime(s.index)
        series[code] = pd.to_numeric(s[field], errors="coerce")
    panel = pd.DataFrame(series).sort_index()
    panel = panel[~panel.index.duplicated(keep="last")]
    return panel


def ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False, min_periods=span).mean()


def max_drawdown(nav: pd.Series) -> tuple[float, str | None, str | None]:
    peak = nav.cummax()
    dd = nav / peak - 1.0
    end = dd.idxmin()
    if pd.isna(end):
        return float("nan"), None, None
    start = nav.loc[:end].idxmax()
    return float(dd.min()), str(start.date()), str(end.date())


def ann_return(nav: pd.Series) -> float:
    if nav.empty or nav.iloc[0] <= 0:
        return float("nan")
    days = (nav.index[-1] - nav.index[0]).days
    if days <= 0:
        return float("nan")
    return float((nav.iloc[-1] / nav.iloc[0]) ** (365.25 / days) - 1)


def sharpe(returns: pd.Series, rf: float = 0.0) -> float:
    r = returns.dropna()
    if r.std() == 0 or r.empty:
        return float("nan")
    return float((r.mean() - rf / 252) / r.std() * np.sqrt(252))


def sortino(returns: pd.Series) -> float:
    r = returns.dropna()
    downside = r[r < 0]
    if downside.empty or downside.std() == 0:
        return float("nan")
    return float(r.mean() / downside.std() * np.sqrt(252))


def alpha_beta(strat_ret: pd.Series, bench_ret: pd.Series) -> tuple[float, float]:
    aligned = pd.concat([strat_ret, bench_ret], axis=1, join="inner").dropna()
    if len(aligned) < 20:
        return float("nan"), float("nan")
    y = aligned.iloc[:, 0].values
    x = aligned.iloc[:, 1].values
    var = np.var(x)
    if var == 0:
        return float("nan"), float("nan")
    beta = float(np.cov(y, x, ddof=0)[0, 1] / var)
    alpha_d = float(y.mean() - beta * x.mean())
    return alpha_d * 252, beta


def summarize(nav: pd.Series, bench: pd.Series, trades: list[dict], label: str) -> dict:
    nav = nav.dropna()
    bench = bench.reindex(nav.index).ffill()
    sret = nav.pct_change().fillna(0)
    bret = bench.pct_change().fillna(0)
    mdd, mdd_s, mdd_e = max_drawdown(nav)
    alpha, beta = alpha_beta(sret, bret)
    wins = [t for t in trades if t.get("pnl_pct") is not None and t["pnl_pct"] > 0]
    losses = [t for t in trades if t.get("pnl_pct") is not None and t["pnl_pct"] <= 0]
    closed = wins + losses
    cum = float(nav.iloc[-1] / nav.iloc[0] - 1) if len(nav) else float("nan")
    bcum = float(bench.iloc[-1] / bench.iloc[0] - 1) if len(bench) and bench.iloc[0] else float("nan")
    return {
        "label": label,
        "start": str(nav.index[0].date()),
        "end": str(nav.index[-1].date()),
        "cum_return": cum,
        "ann_return": ann_return(nav),
        "bench_return": bcum,
        "excess_return": cum - bcum if pd.notna(cum) and pd.notna(bcum) else float("nan"),
        "max_drawdown": mdd,
        "mdd_start": mdd_s,
        "mdd_end": mdd_e,
        "sharpe": sharpe(sret),
        "sortino": sortino(sret),
        "calmar": (ann_return(nav) / abs(mdd)) if mdd and mdd < 0 else float("nan"),
        "alpha": alpha,
        "beta": beta,
        "n_closed_trades": len(closed),
        "n_wins": len(wins),
        "n_losses": len(losses),
        "win_rate": (len(wins) / len(closed)) if closed else float("nan"),
        "final_nav": float(nav.iloc[-1]),
    }


@dataclass
class CostModel:
    commission: float = 0.0003
    slippage: float = 0.0005


def expand_universe(code_info: pd.DataFrame) -> list[str]:
    """帖子扩大池 + 名称匹配到的跨境/核心宽基 ETF。"""
    keywords = [
        "纳指", "纳斯达克", "标普", "标普500", "日经", "德国", "法国", "印度",
        "恒生", "恒科", "东南亚", "黄金ETF", "黄金9999", "创业板", "科创50",
        "沪深300", "中证500", "中证1000", "上证50", "上证180", "中证100",
        "证券ETF", "中概", "互联网", "美债", "日经225", "DAX", "CAC",
    ]
    exclude = ["货币", "债基", "可转债", "地产", "银行", "红利低波", "500增强"]
    picked = set(POOL_B_POST + POOL_A)
    for code, row in code_info.iterrows():
        name = str(row.get("symbol") or "")
        if any(x in name for x in exclude):
            continue
        if any(k in name for k in keywords):
            picked.add(str(code))
    return sorted(picked)


def fetch_data(codes: list[str], end_date: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    base = ad.BaseData()
    calendar = base.get_calendar()
    market = ad.MarketData(calendar)
    info = ad.InfoData()
    code_info = base.get_code_info(security_type="EXTRA_ETF")
    names = {str(i): str(r.get("symbol") or i) for i, r in code_info.iterrows()}
    names[BENCHMARK] = "沪深300"

    want = sorted(set(codes + [BENCHMARK]))
    print(f"下载 K 线 {WARMUP_START} -> {end_date}, {len(want)} 只", flush=True)
    kline = market.query_kline(
        code_list=want,
        begin_date=WARMUP_START,
        end_date=end_date,
        period=ad.constant.Period.day.value,
    )
    close = kline_field(kline, "close")
    opn = kline_field(kline, "open")
    high = kline_field(kline, "high")
    # fill open with close if missing
    opn = opn.reindex_like(close).fillna(close)
    return close, opn, high, names


def first_valid_monday(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    weeks = {}
    for d in index:
        key = d.to_period("W-SUN")  # week ending Sunday; Monday is start
        weeks.setdefault(key, []).append(d)
    days = []
    for _k, ds in weeks.items():
        mondays = [d for d in ds if d.weekday() == 0]
        days.append(mondays[0] if mondays else ds[0])
    return pd.DatetimeIndex(sorted(days))


def prev_trade_day(index: pd.DatetimeIndex, day: pd.Timestamp) -> pd.Timestamp | None:
    loc = index.searchsorted(day)
    if loc <= 0:
        return None
    return index[loc - 1]


class Broker:
    def __init__(self, capital: float, cost: CostModel):
        self.cash = capital
        self.pos: dict[str, float] = {}  # shares
        self.cost_basis: dict[str, float] = {}
        self.cost = cost
        self.trades: list[dict] = []
        self.half_cut: set[str] = set()

    def equity(self, prices: pd.Series) -> float:
        value = self.cash
        for c, sh in self.pos.items():
            px = prices.get(c, np.nan)
            if pd.notna(px):
                value += sh * float(px)
        return value

    def _px(self, raw: float, side: str) -> float:
        slip = self.cost.slippage
        return raw * (1 + slip) if side == "buy" else raw * (1 - slip)

    def target_weights(self, date, weights: dict[str, float], prices: pd.Series, note: str) -> None:
        eq = self.equity(prices)
        if eq <= 0:
            return
        # sell names not in target
        for code in list(self.pos.keys()):
            if weights.get(code, 0) <= 0 and self.pos[code] > 0:
                self._sell(code, self.pos[code], prices, date, note + "|清仓")
        # rebalance remaining
        for code, w in weights.items():
            px = prices.get(code, np.nan)
            if pd.isna(px) or px <= 0:
                continue
            target_val = eq * w
            cur_sh = self.pos.get(code, 0.0)
            cur_val = cur_sh * float(px)
            delta = target_val - cur_val
            if abs(delta) < max(10.0, 0.002 * eq):
                continue
            if delta > 0:
                self._buy(code, delta, prices, date, note)
            else:
                sh = min(cur_sh, abs(delta) / float(px))
                self._sell(code, sh, prices, date, note)

    def _buy(self, code: str, value: float, prices: pd.Series, date, note: str) -> None:
        raw = float(prices[code])
        px = self._px(raw, "buy")
        value = min(value, self.cash * 0.999)
        if value <= 0 or px <= 0:
            return
        commission = value * self.cost.commission
        shares = (value - commission) / px
        if shares <= 0:
            return
        self.cash -= value
        old_sh = self.pos.get(code, 0.0)
        old_cost = self.cost_basis.get(code, px) * old_sh
        self.pos[code] = old_sh + shares
        self.cost_basis[code] = (old_cost + shares * px) / self.pos[code]
        self.trades.append({"date": str(pd.Timestamp(date).date()), "code": code, "side": "buy",
                            "shares": shares, "price": px, "note": note, "pnl_pct": None})
        self.half_cut.discard(code)

    def _sell(self, code: str, shares: float, prices: pd.Series, date, note: str) -> None:
        shares = min(shares, self.pos.get(code, 0.0))
        if shares <= 0:
            return
        raw = float(prices.get(code, np.nan))
        if pd.isna(raw) or raw <= 0:
            return
        px = self._px(raw, "sell")
        proceeds = shares * px
        commission = proceeds * self.cost.commission
        self.cash += proceeds - commission
        basis = self.cost_basis.get(code, px)
        pnl_pct = px / basis - 1 if basis else None
        self.pos[code] -= shares
        if self.pos[code] <= 1e-8:
            self.pos.pop(code, None)
            self.cost_basis.pop(code, None)
            self.half_cut.discard(code)
        self.trades.append({"date": str(pd.Timestamp(date).date()), "code": code, "side": "sell",
                            "shares": shares, "price": px, "note": note, "pnl_pct": pnl_pct})


def run_strategy_a(close: pd.DataFrame, opn: pd.DataFrame, bench: pd.Series,
                   start: pd.Timestamp, end: pd.Timestamp, cost: CostModel,
                   execute: str = "open") -> tuple[pd.Series, list[dict], pd.DataFrame]:
    """四资产：MA20 过滤 + ROC25 选最强 1 只。"""
    pool = [c for c in POOL_A if c in close.columns]
    px = close[pool]
    ma20 = px.rolling(20).mean()
    roc25 = px / px.shift(25) - 1
    idx = px.loc[start:end].index
    rebals = first_valid_monday(idx)
    broker = Broker(1_000_000, cost)
    nav_rows = []
    holdings = []

    for i, day in enumerate(idx):
        prices_m2m = px.loc[day]
        exec_px = opn.loc[day] if execute == "open" and day in opn.index else prices_m2m

        if day in rebals:
            sig = prev_trade_day(px.index, day) if execute == "open" else day
            weights = {}
            if sig is not None and sig in roc25.index:
                scores = {}
                for c in pool:
                    p = px.at[sig, c] if c in px.columns else np.nan
                    m = ma20.at[sig, c] if c in ma20.columns else np.nan
                    r = roc25.at[sig, c] if c in roc25.columns else np.nan
                    if pd.notna(p) and pd.notna(m) and pd.notna(r) and p > m:
                        scores[c] = float(r)
                if scores:
                    best = max(scores, key=scores.get)
                    weights = {best: 1.0}
            broker.target_weights(day, weights, exec_px, "A周度调仓")

        nav_rows.append((day, broker.equity(prices_m2m)))
        if broker.pos:
            holdings.append({"date": str(day.date()), **{c: broker.pos.get(c, 0) for c in pool}})

    nav = pd.Series({d: v for d, v in nav_rows}, name="nav").sort_index()
    hold_df = pd.DataFrame(holdings)
    return nav, broker.trades, hold_df


def run_strategy_b(close: pd.DataFrame, opn: pd.DataFrame, bench: pd.Series,
                   pool: list[str], start: pd.Timestamp, end: pd.Timestamp,
                   cost: CostModel, execute: str = "open") -> tuple[pd.Series, list[dict], pd.DataFrame]:
    pool = [c for c in pool if c in close.columns]
    px = close[pool]
    ema60 = px.apply(lambda s: ema(s, 60))
    ema120 = px.apply(lambda s: ema(s, 120))
    ma120 = px.rolling(120).mean()
    roc20 = px / px.shift(20) - 1
    roc60 = px / px.shift(60) - 1
    idx = px.loc[start:end].index
    rebals = set(first_valid_monday(idx))
    broker = Broker(1_000_000, cost)
    nav_rows = []
    snap = []

    for day in idx:
        prices_m2m = px.loc[day]
        exec_px = opn.loc[day] if execute == "open" and day in opn.index else prices_m2m

        # daily hard stop: price < 80% of cost
        for code in list(broker.pos.keys()):
            p = prices_m2m.get(code, np.nan)
            basis = broker.cost_basis.get(code)
            if pd.notna(p) and basis and p < 0.8 * basis:
                broker._sell(code, broker.pos[code], exec_px, day, "硬止损0.8")

        # daily ROC20 < 0: sell 50% once until next re-entry
        for code in list(broker.pos.keys()):
            r20 = roc20.at[day, code] if code in roc20.columns else np.nan
            if pd.notna(r20) and r20 < 0 and code not in broker.half_cut:
                sh = broker.pos[code] * 0.5
                broker._sell(code, sh, exec_px, day, "ROC20<0减半")
                broker.half_cut.add(code)

        if day in rebals:
            sig = prev_trade_day(px.index, day) if execute == "open" else day
            ranked = []
            if sig is not None:
                for c in pool:
                    try:
                        p = px.at[sig, c]
                        e60 = ema60.at[sig, c]
                        e120 = ema120.at[sig, c]
                        m120 = ma120.at[sig, c]
                        r20 = roc20.at[sig, c]
                        r60 = roc60.at[sig, c]
                    except KeyError:
                        continue
                    if any(pd.isna(x) for x in (p, e60, e120, m120, r20, r60)):
                        continue
                    if not (e60 > e120):
                        continue
                    if not (p > m120 * 1.005):
                        continue
                    if not (r20 > 0 and r60 > 0):
                        continue
                    score = float(r20) * 1.0 + float(r60) * 1.5
                    ranked.append((c, score, float(r20), float(r60)))
            ranked.sort(key=lambda x: x[1], reverse=True)
            top = ranked[:5]
            weights = {c: 1.0 / 5 for c, *_ in top}  # 不足 5 只时剩余空仓
            broker.target_weights(day, weights, exec_px, "B周度调仓")
            snap.append({
                "date": str(day.date()),
                "n_pass": len(ranked),
                "top": [(c, round(s, 4)) for c, s, *_ in top],
                "cash_weight": round(1.0 - sum(weights.values()), 4),
            })

        nav_rows.append((day, broker.equity(prices_m2m)))

    nav = pd.Series({d: v for d, v in nav_rows}, name="nav").sort_index()
    return nav, broker.trades, pd.DataFrame(snap)


def fmt_pct(x) -> str:
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return "NA"
    return f"{x*100:.2f}%"


def print_summary(s: dict) -> None:
    print(f"\n===== {s['label']} =====")
    print(f"区间 {s['start']} ~ {s['end']}")
    print(f"策略累计 {fmt_pct(s['cum_return'])}  年化 {fmt_pct(s['ann_return'])}")
    print(f"沪深300 {fmt_pct(s['bench_return'])}  超额 {fmt_pct(s['excess_return'])}")
    print(f"最大回撤 {fmt_pct(s['max_drawdown'])}  ({s['mdd_start']} ~ {s['mdd_end']})")
    print(f"夏普 {s['sharpe']:.3f}  索提诺 {s['sortino']:.3f}  卡玛 {s['calmar']:.3f}"
          if all(isinstance(s[k], float) and np.isfinite(s[k]) for k in ("sharpe", "sortino", "calmar"))
          else f"夏普 {s['sharpe']}  索提诺 {s['sortino']}  卡玛 {s['calmar']}")
    print(f"Alpha {s['alpha']:.3f}  Beta {s['beta']:.3f}")
    wr = fmt_pct(s["win_rate"]) if pd.notna(s["win_rate"]) else "NA"
    print(f"闭合交易 {s['n_closed_trades']}  盈 {s['n_wins']}  亏 {s['n_losses']}  胜率 {wr}")


def slice_nav(nav: pd.Series, start: str, end: str) -> pd.Series:
    s = nav.loc[start:end]
    if s.empty:
        return s
    return s / s.iloc[0]


def main() -> None:
    login()
    print("login ok", flush=True)
    today = int(datetime.now().strftime("%Y%m%d"))
    end_date = today

    base = ad.BaseData()
    code_info = base.get_code_info(security_type="EXTRA_ETF")
    universe_b = expand_universe(code_info)
    print("扩大池数量", len(universe_b), flush=True)

    close, opn, _high, names = fetch_data(POOL_A + universe_b, end_date)
    close.to_csv(OUT / "close.csv")
    with open(OUT / "names.json", "w", encoding="utf-8") as f:
        json.dump({c: names.get(c, c) for c in close.columns}, f, ensure_ascii=False, indent=2)

    present_a = [c for c in POOL_A if c in close.columns]
    present_b = [c for c in universe_b if c in close.columns]
    print("四资产实际可用", [(c, names.get(c, c)) for c in present_a])
    print("扩大池实际可用", len(present_b))
    print("扩大池名单:")
    for c in present_b:
        print(f"  {c} {names.get(c, '')}")

    if BENCHMARK not in close.columns:
        raise SystemExit("缺少沪深300基准 000300.SH")
    bench_full = close[BENCHMARK].dropna()

    start = pd.Timestamp(str(BACKTEST_START))
    end = close.index.max()
    post_end = pd.Timestamp(str(POST_END))
    if post_end > end:
        post_end = end

    setups = [
        ("A_4etf_open_cost", lambda: run_strategy_a(
            close, opn, bench_full, start, end, CostModel(0.0003, 0.0005), "open")),
        ("A_4etf_close_0cost", lambda: run_strategy_a(
            close, opn, bench_full, start, end, CostModel(0.0, 0.0), "close")),
        ("B_full_open_cost", lambda: run_strategy_b(
            close, opn, bench_full, present_b, start, end, CostModel(0.0003, 0.0005), "open")),
        ("B_full_close_0cost", lambda: run_strategy_b(
            close, opn, bench_full, present_b, start, end, CostModel(0.0, 0.0), "close")),
        ("B_postpool_close_0cost", lambda: run_strategy_b(
            close, opn, bench_full, [c for c in POOL_B_POST if c in close.columns],
            start, end, CostModel(0.0, 0.0), "close")),
    ]

    all_summaries = []
    navs = {"000300.SH": bench_full}
    for label, fn in setups:
        print(f"\n运行 {label} ...", flush=True)
        nav, trades, extra = fn()
        nav.to_csv(OUT / f"nav_{label}.csv")
        pd.DataFrame(trades).to_csv(OUT / f"trades_{label}.csv", index=False, encoding="utf-8-sig")
        extra.to_csv(OUT / f"extra_{label}.csv", index=False, encoding="utf-8-sig")
        navs[label] = nav
        bench = bench_full.reindex(nav.index).ffill()
        s = summarize(nav / nav.iloc[0], bench / bench.iloc[0], trades, label)
        print_summary(s)
        all_summaries.append(s)

        # 与帖子对齐的子区间
        for sub_name, ss, ee in [
            ("帖子全区间_20210104_20260601", "2021-01-04", "2026-06-01"),
            ("熊市_20210104_20230101", "2021-01-04", "2023-01-01"),
            ("近段_20240101_20260601", "2024-01-01", "2026-06-01"),
            ("至今_20210104_latest", "2021-01-04", str(end.date())),
        ]:
            sn = slice_nav(nav, ss, ee)
            sb = slice_nav(bench_full, ss, ee)
            if sn.empty or len(sn) < 10:
                continue
            sub = summarize(sn, sb.reindex(sn.index).ffill(), [], f"{label}|{sub_name}")
            all_summaries.append(sub)
            print(f"  -- {sub_name}: 策略 {fmt_pct(sub['cum_return'])}  "
                  f"年化 {fmt_pct(sub['ann_return'])}  回撤 {fmt_pct(sub['max_drawdown'])}  "
                  f"沪深300 {fmt_pct(sub['bench_return'])}")

    # combined nav
    nav_df = pd.DataFrame({k: v / v.dropna().iloc[0] for k, v in navs.items() if v is not None and len(v.dropna())})
    nav_df.to_csv(OUT / "nav_combined.csv")
    with open(OUT / "summary.json", "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, ensure_ascii=False, indent=2, default=str)

    print("\n结果已写入", OUT)


if __name__ == "__main__":
    main()
