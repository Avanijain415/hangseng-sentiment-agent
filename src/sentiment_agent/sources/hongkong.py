"""LIHKG + Telegram via Apify Store actors.

Both sites sit behind anti-bot JavaScript challenges, so these run on Apify's
hosted actors (browser + proxy) rather than plain HTTP. They are pay-per-result,
so every call carries `max_total_charge_usd` and an item cap.

Field names follow each actor's published dataset schema; the normalisers are
tolerant (`_first`) because Store actors evolve.
"""
from __future__ import annotations

import logging
import re
from typing import Any

import pandas as pd

from ..config import ACTOR_LIHKG, ACTOR_TELEGRAM, Asset, Settings, assets_for
from ..fetchers import run_store_actor

log = logging.getLogger(__name__)


def _first(d: dict, *keys, default=None):
    for k in keys:
        cur: Any = d
        for part in k.split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
        if cur not in (None, ""):
            return cur
    return default


def _to_utc(v) -> pd.Timestamp | None:
    if v in (None, ""):
        return None
    try:
        if isinstance(v, (int, float)) or (isinstance(v, str) and v.isdigit()):
            x = float(v)
            return pd.Timestamp(x / 1000 if x > 1e12 else x, unit="s", tz="UTC")
        t = pd.Timestamp(v)
        # LIHKG timestamps without offset are Hong Kong local time
        return t.tz_localize("Asia/Hong_Kong").tz_convert("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    except (ValueError, TypeError):
        return None


def mentions(asset: Asset, text: str) -> bool:
    t = (text or "").lower()
    for a in asset.aliases:
        a = a.lower()
        if a.isdigit():
            # numeric codes only count as whole tokens ("700" inside "17000" is not Tencent)
            if re.search(rf"(?<!\d){re.escape(a)}(?!\d)", t):
                return True
        elif a in t:
            return True
    return False


def _match_asset(assets: list[Asset], query: str | None, text: str) -> Asset | None:
    for a in assets:
        if query and any(query.strip().lower() == s.lower() for s in a.search_terms) and mentions(a, text):
            return a
    for a in assets:
        if mentions(a, text):
            return a
    return None


def scrape_lihkg(settings: Settings, assets: list[Asset]) -> tuple[pd.DataFrame, dict]:
    keywords = [a.search_terms[0] for a in assets]  # Chinese names work best on LIHKG
    run_input = {
        "mode": "search",
        "keywords": keywords,
        "order": "desc_create_time",
        "dateFrom": f"{settings.lookback_days}d",
        "maxItems": settings.lihkg_max_items,
        "aiLabels": False,
        "proxyConfiguration": {"useApifyProxy": True},
    }
    items, meta = run_store_actor(settings, ACTOR_LIHKG, run_input, "lihkg")
    rows = []
    for it in items:
        text = " ".join(str(x) for x in (_first(it, "title"), _first(it, "own_text", "content")) if x)
        a = _match_asset(assets, _first(it, "source_query"), text)
        if a is None:
            continue
        rows.append({
            "source": "lihkg", "ticker": a.ticker, "exchange": a.exchange,
            "post_id": str(_first(it, "thread_id", "id", default="")) + ":" + str(_first(it, "reply_id", "msg_num", default="0")),
            "ts_utc": _to_utc(_first(it, "created_at", "create_time", "reply_time")),
            "title": _first(it, "title", default=""), "text": _first(it, "own_text", "content", default=""),
            "likes": _first(it, "like_count", "likes", default=0) or 0,
            "dislikes": _first(it, "dislike_count", "dislikes", default=0) or 0,
            "views": None, "replies": _first(it, "reply_count", default=0) or 0,
            "author": _first(it, "author", "user_nickname"), "author_followers": None,
            "holder_verified": None, "url": _first(it, "thread_url", "url"),
        })
    return pd.DataFrame(rows), meta


def scrape_telegram(settings: Settings, assets: list[Asset]) -> tuple[pd.DataFrame, dict]:
    keywords = [k for a in assets for k in a.search_terms]
    run_input = {
        "mode": "keyword",
        "keywords": keywords,
        "afterDate": f"{settings.lookback_days} days",
        # results arrive in pages of 10; TELEGRAM_MAX_ITEMS is the per-asset budget
        "maxResultsPerKeyword": max(10, settings.telegram_max_items // max(1, len(keywords) // len(assets))),
        "countryCode": "hk",
        "languageCode": "zh",
    }
    items, meta = run_store_actor(settings, ACTOR_TELEGRAM, run_input, "telegram")
    rows = []
    for it in items:
        text = _first(it, "text", default="") or ""
        a = _match_asset(assets, _first(it, "keyword", "query", "search_keyword"), text)
        if a is None:
            continue
        reactions = it.get("reactions") or {}
        n_react = sum(v for v in reactions.values() if isinstance(v, (int, float))) if isinstance(reactions, dict) else 0
        rows.append({
            "source": "telegram", "ticker": a.ticker, "exchange": a.exchange,
            "post_id": f"{_first(it, 'source_id', 'sender', default='')}:{_first(it, 'id', default='')}",
            "ts_utc": _to_utc(_first(it, "date")),
            "title": "", "text": text,
            "likes": n_react, "dislikes": 0,
            "views": _first(it, "view_count", "views", default=0) or 0, "replies": None,
            "author": _first(it, "source_name"),
            # channel subscribers = the author's follower count
            "author_followers": _first(it, "channel_info.subscribers", "channel_info.participants_count"),
            "holder_verified": None,
            "url": _first(it, "url", "source_url"),
        })
    return pd.DataFrame(rows), meta


def scrape_hongkong(settings: Settings) -> tuple[pd.DataFrame, list[dict]]:
    assets = assets_for("HKEX")
    if not settings.apify_token:
        log.warning("APIFY_TOKEN not set: skipping LIHKG/Telegram (they need Apify's hosted browsers)")
        return pd.DataFrame(), []
    frames, metas = [], []
    for fn in (scrape_lihkg, scrape_telegram):
        try:
            df, meta = fn(settings, assets)
            frames.append(df)
            metas.append(meta)
        except Exception as e:
            log.exception("%s failed: %s", fn.__name__, e)
            metas.append({"label": fn.__name__, "error": str(e)})
    frames = [f for f in frames if not f.empty]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not df.empty:
        df = df.dropna(subset=["ts_utc"]).drop_duplicates(["source", "post_id"])
    return df, metas
