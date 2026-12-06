"""Align posts and news to price bars and build the daily (ticker x session) panel."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Asset
from .market import assign_bar, bar_close_utc
from .sentiment import engagement_weight

SENT_FEATURES = ["sent_w_abn", "sent_w_chg", "bull_share_abn", "log_mentions_z", "news_sent"]
TECH_FEATURES = ["r1", "r5", "r20", "vol20", "ma20_gap", "rsi14", "idx_r1"]


def technicals(px: pd.DataFrame, idx: pd.DataFrame | None) -> pd.DataFrame:
    c = px["Close"]
    f = pd.DataFrame(index=px.index)
    f["close"] = c
    f["r1"] = c.pct_change()
    f["r5"] = c.pct_change(5)
    f["r20"] = c.pct_change(20)
    f["vol20"] = f["r1"].rolling(20).std()
    f["ma20_gap"] = c / c.rolling(20).mean() - 1
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14).mean()
    f["rsi14"] = (100 - 100 / (1 + up / dn)) / 100 - 0.5
    f["idx_r1"] = idx["Close"].pct_change().reindex(f.index).fillna(0) if idx is not None else 0.0
    f["target"] = c.shift(-1) / c - 1          # next-session return (n+1)
    return f


def _covered_seconds(spans, lo: pd.Timestamp, hi: pd.Timestamp) -> float:
    tot = 0.0
    for a, b in spans or []:
        if a is None or b is None or pd.isna(a) or pd.isna(b):
            continue
        tot += max(0.0, (min(b, hi) - max(a, lo)).total_seconds())
    return tot


def attach_bars(posts: pd.DataFrame, exchange: str, dates: pd.DatetimeIndex) -> pd.DataFrame:
    if posts.empty:
        return posts
    closes = bar_close_utc(dates, exchange)
    posts = posts.copy()
    posts["bar"] = assign_bar(pd.to_datetime(posts["ts_utc"], utc=True), closes)
    return posts


def daily_social(posts: pd.DataFrame, exchange: str, dates: pd.DatetimeIndex, coverage: dict,
                 window_start: pd.Timestamp) -> pd.DataFrame:
    """Per (ticker, bar): engagement-weighted sentiment, bull share, holder share,
    sampled post count and an estimated true mention count (rate x interval)."""
    if posts.empty:
        return pd.DataFrame()
    closes = bar_close_utc(dates, exchange)
    p = posts.copy()
    p["w"] = engagement_weight(p)
    rows = []
    bar_list = list(closes.index)
    for (ticker, bar), g in p.dropna(subset=["bar"]).groupby(["ticker", "bar"]):
        bar = pd.Timestamp(bar)
        i = bar_list.index(bar)
        hi = closes.iloc[i]
        lo = closes.iloc[i - 1] if i > 0 else hi - pd.Timedelta(days=1)
        lo = max(lo, window_start)
        if hi <= lo:
            continue
        interval = (hi - lo).total_seconds()
        est = 0.0
        for src, gs in g.groupby("source"):
            spans = (coverage.get(src) or {}).get(ticker)
            cov = _covered_seconds(spans, lo, hi) if spans is not None else interval
            cov = min(cov, interval)
            n_in = ((gs["ts_utc"] > lo) & (gs["ts_utc"] <= hi)).sum()
            est += n_in * interval / cov if cov > 1800 else n_in
        s = g["sentiment"]
        polar = g[s.abs() > 0.1]
        rows.append({
            "ticker": ticker, "date": bar, "n_posts": len(g), "mentions_est": est,
            "sent_w": float(np.average(s, weights=g["w"])) if len(g) else 0.0,
            "sent_mean": float(s.mean()),
            "bull_share": float((polar["sentiment"] > 0).mean()) if len(polar) else 0.5,
            "holder_share": float(g["holder_verified"].dropna().astype(float).mean())
            if g["holder_verified"].notna().any() else np.nan,
            "engagement": float(g["w"].sum()),
        })
    return pd.DataFrame(rows)


def daily_news(news: pd.DataFrame, exchange: str, dates: pd.DatetimeIndex) -> pd.DataFrame:
    if news.empty:
        return pd.DataFrame(columns=["ticker", "date", "news_sent", "news_n"])
    n = news.dropna(subset=["published"]).copy()
    if n.empty:
        return pd.DataFrame(columns=["ticker", "date", "news_sent", "news_n"])
    n["ts_utc"] = pd.to_datetime(n["published"], utc=True, errors="coerce")
    n = n.dropna(subset=["ts_utc"])
    n["bar"] = assign_bar(n["ts_utc"], bar_close_utc(dates, exchange))
    g = n.dropna(subset=["bar"]).groupby(["ticker", "bar"])
    out = g["sentiment"].agg(["mean", "size"]).reset_index()
    out.columns = ["ticker", "date", "news_sent", "news_n"]
    out["date"] = pd.to_datetime(out["date"])
    return out


def build_panel(assets: list[Asset], prices: dict, index_px: pd.DataFrame | None,
                social: pd.DataFrame, news_daily: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for a in assets:
        if a.ticker not in prices:
            continue
        f = technicals(prices[a.ticker], index_px)
        f["ticker"] = a.ticker
        f = f.reset_index().rename(columns={"index": "date"})
        frames.append(f)
    panel = pd.concat(frames, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"])
    if not social.empty:
        social = social.copy()
        social["date"] = pd.to_datetime(social["date"])
        panel = panel.merge(social, on=["ticker", "date"], how="left")
    if not news_daily.empty:
        panel = panel.merge(news_daily, on=["ticker", "date"], how="left")
    for c in ["sent_w", "bull_share", "mentions_est", "news_sent", "n_posts", "holder_share", "news_n"]:
        if c not in panel:
            panel[c] = np.nan
    panel["has_social"] = panel["n_posts"].fillna(0) > 0
    panel = panel.sort_values(["ticker", "date"])
    # ticker-relative transforms (each board has its own baseline mood and volume)
    g = panel.groupby("ticker")
    panel["log_mentions"] = np.log1p(panel["mentions_est"])
    # expanding stats only, so a row's z-score never uses future sessions (no look-ahead)
    mu = g["log_mentions"].transform(lambda s: s.expanding().mean())
    sd = g["log_mentions"].transform(lambda s: s.expanding(min_periods=2).std()).replace(0, np.nan)
    panel["log_mentions_z"] = ((panel["log_mentions"] - mu) / sd).fillna(0)
    panel["sent_w_chg"] = g["sent_w"].diff()
    for c in ["sent_w", "sent_w_chg", "news_sent"]:
        panel[c] = panel[c].fillna(0.0)
    panel["bull_share"] = panel["bull_share"].fillna(0.5) - 0.5
    # "abnormal" sentiment: each board has a persistent mood bias (Naver skews hopeful), so the
    # tradeable signal is the deviation from that ticker's own running baseline (expanding, no look-ahead)
    for c in ("sent_w", "bull_share"):
        base = panel[c].where(panel["has_social"])
        mean = base.groupby(panel["ticker"]).transform(lambda s: s.expanding().mean().ffill())
        panel[c + "_abn"] = (panel[c] - mean).where(panel["has_social"], 0.0).fillna(0.0)
    return panel
