"""Prices (yfinance), news (Exa) and technical support/resistance levels."""
from __future__ import annotations

import logging
from datetime import timedelta

import numpy as np
import pandas as pd

from .config import EXCHANGES, Asset, Settings
from .sentiment import lexicon_score

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- prices
def load_prices(tickers: list[str], period: str = "2y") -> dict[str, pd.DataFrame]:
    import yfinance as yf

    out = {}
    for t in tickers:  # one at a time: yfinance's threaded cache can lock on Windows
        try:
            df = yf.Ticker(t).history(period=period, interval="1d", auto_adjust=True)
        except Exception as e:
            log.warning("price download failed for %s: %s", t, e)
            continue
        if df.empty:
            log.warning("no prices for %s", t)
            continue
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
        df.index = pd.DatetimeIndex(df.index.date, name="date")
        out[t] = df
    return out


def bar_close_utc(dates: pd.DatetimeIndex, exchange: str) -> pd.Series:
    """UTC timestamp of each session's close (the cut-off for posts belonging to that bar)."""
    hh, mm = map(int, EXCHANGES[exchange].close_utc.split(":"))
    return pd.Series(pd.DatetimeIndex(dates).tz_localize("UTC") + pd.Timedelta(hours=hh, minutes=mm), index=dates)


def assign_bar(ts_utc: pd.Series, closes_utc: pd.Series) -> pd.Series:
    """Map each post to the first session whose close is at/after the post: a post written
    after Tuesday's close can only affect Wednesday's bar. Posts after the latest close map
    to the *next* (not yet traded) bar, labelled NaT here and handled as 'live' sentiment."""
    edges = closes_utc.dt.tz_convert(None).to_numpy() if closes_utc.dt.tz is not None else closes_utc.to_numpy()
    t = pd.DatetimeIndex(ts_utc).tz_convert("UTC").tz_localize(None).values
    pos = np.searchsorted(edges, t, side="left")
    labels = pd.DatetimeIndex(closes_utc.index).append(pd.DatetimeIndex([pd.NaT]))
    return pd.Series(labels[pos].values, index=ts_utc.index)


# ---------------------------------------------------------------- news (Exa)
def fetch_news_rss(settings: Settings, asset: Asset) -> list[dict]:
    """Keyless fallback (Google News RSS) so the pipeline still has a news leg without EXA_API_KEY.
    Exa remains the primary source; rows are labelled with their provider."""
    import xml.etree.ElementTree as ET
    from email.utils import parsedate_to_datetime
    from urllib.parse import quote_plus

    import requests

    q = quote_plus(f'"{asset.name}" stock when:{settings.lookback_days}d')
    url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
    try:
        r = requests.get(url, timeout=15, headers={"User-Agent": "sentiment-agent/1.0"})
        r.raise_for_status()
        root = ET.fromstring(r.content)
    except Exception as e:
        log.warning("RSS news failed for %s: %s", asset.ticker, e)
        return []
    items = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        try:
            pub = parsedate_to_datetime(it.findtext("pubDate")).isoformat()
        except (TypeError, ValueError):
            pub = None
        s, hits = lexicon_score(title)
        items.append({"ticker": asset.ticker, "title": title, "url": it.findtext("link"), "published": pub,
                      "sentiment": s, "hits": hits, "text": title, "provider": "google-news-rss"})
        if len(items) >= settings.exa_results:
            break
    return items


def fetch_news(settings: Settings, asset: Asset) -> list[dict]:
    if not settings.exa_api_key:
        return fetch_news_rss(settings, asset)
    from exa_py import Exa

    exa = Exa(settings.exa_api_key)
    since = (pd.Timestamp.now(tz="UTC") - timedelta(days=settings.lookback_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    query = f"{asset.name} ({asset.ticker}) stock news"
    try:
        res = exa.search(
            query,
            type="auto",
            category="news",
            num_results=settings.exa_results,
            start_published_date=since,
            contents={"text": {"max_characters": 1500}, "highlights": {"num_sentences": 3}},
        )
    except Exception as e:
        log.warning("Exa search failed for %s (%s); falling back to RSS", asset.ticker, e)
        return fetch_news_rss(settings, asset)
    items = []
    for r in res.results:
        text = " ".join(filter(None, [r.title or "", " ".join(getattr(r, "highlights", None) or []),
                                      (getattr(r, "text", None) or "")[:800]]))
        s, hits = lexicon_score(text)
        items.append({"ticker": asset.ticker, "title": r.title, "url": r.url,
                      "published": getattr(r, "published_date", None), "sentiment": s, "hits": hits,
                      "text": text[:600], "provider": "exa"})
    return items


# ---------------------------------------------------------------- levels
def support_resistance(px: pd.DataFrame, lookback: int = 120, k: int = 3) -> dict:
    """Classic floor pivots from the last bar + swing-pivot clusters from recent history."""
    last = px.iloc[-1]
    p = (last.High + last.Low + last.Close) / 3
    pivots = {"P": p, "R1": 2 * p - last.Low, "S1": 2 * p - last.High,
              "R2": p + (last.High - last.Low), "S2": p - (last.High - last.Low)}

    h = px.tail(lookback)
    highs = h.High[(h.High == h.High.rolling(2 * k + 1, center=True).max())]
    lows = h.Low[(h.Low == h.Low.rolling(2 * k + 1, center=True).min())]
    levels = np.sort(np.concatenate([highs.values, lows.values]))
    # cluster swing points within ~1 ATR
    atr = (h.High - h.Low).rolling(14).mean().iloc[-1]
    clusters: list[list[float]] = []
    for v in levels:
        if clusters and v - clusters[-1][-1] <= 0.6 * atr:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    zones = [(float(np.mean(c)), len(c)) for c in clusters]
    price = float(last.Close)
    below = sorted([z for z in zones if z[0] < price], key=lambda z: price - z[0])
    above = sorted([z for z in zones if z[0] > price], key=lambda z: z[0] - price)
    return {
        "support": below[0][0] if below else pivots["S1"],
        "support_strength": below[0][1] if below else 0,
        "resistance": above[0][0] if above else pivots["R1"],
        "resistance_strength": above[0][1] if above else 0,
        "pivots": {k_: float(v) for k_, v in pivots.items()},
        "atr": float(atr),
    }
