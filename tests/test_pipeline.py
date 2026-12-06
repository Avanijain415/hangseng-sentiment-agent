"""Offline tests (no network, no keys): parsing, UTC alignment, no look-ahead, sentiment."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sentiment_agent import model as M  # noqa: E402
from sentiment_agent.config import ASSETS, Settings, assets_for  # noqa: E402
from sentiment_agent.features import build_panel, daily_social  # noqa: E402
from sentiment_agent.market import assign_bar, bar_close_utc, support_resistance  # noqa: E402
from sentiment_agent.sentiment import crowd_price_levels, lexicon_score  # noqa: E402
from sentiment_agent.sources import hongkong as HK  # noqa: E402
from sentiment_agent.sources.korea import parse_daum, parse_naver  # noqa: E402

SAMSUNG = next(a for a in ASSETS if a.ticker == "005930.KS")
TENCENT = next(a for a in ASSETS if a.ticker == "0700.HK")


# ------------------------------------------------------------------ sentiment
@pytest.mark.parametrize("text,sign", [
    ("삼성전자 떡상 가즈아", 1), ("물렸다 한강 간다", -1), ("오늘 안 오른다", -1),
    ("騰訊大升 上車", 1), ("坐艇 割韭菜", -1), ("very bullish breakout", 1), ("chip shortage", 0),
])
def test_lexicon_polarity(text, sign):
    s, _ = lexicon_score(text)
    assert np.sign(round(s, 6)) == sign


def test_crowd_levels_find_round_numbers():
    texts = ["20만 간다"] * 4 + ["200,000원 돌파"] * 2 + ["목표 999,999"]
    assert 200000.0 in crowd_price_levels(texts, price=188800)


# ------------------------------------------------------------------ parsing
def test_parse_naver():
    payload = {"result": {"posts": [{
        "id": "433435818", "postType": "normal", "writtenAt": "2026-12-06T15:11:34",
        "title": "t", "contentSwReplaced": "c", "recommendCount": 3, "notRecommendCount": 1,
        "viewCount": 9, "isHolderVerified": True, "writer": {"nickname": "n"}}]}}
    r = parse_naver(SAMSUNG, payload)[0]
    assert r["post_id"] == 433435818 and r["likes"] == 3 and r["holder_verified"] is True


def test_parse_daum():
    payload = {"data": {"posts": [{"id": 1, "title": "t", "content": "c", "daumName": "a", "readCount": 5,
                                   "agreeCount": 2, "disagreeCount": 0, "commentCount": 1,
                                   "createdAt": "2026-12-05 16:56:19"}]}}
    r = parse_daum(SAMSUNG, payload, page=2, size=100)[0]
    assert r["_rank"] == 100 and r["replies"] == 1


def test_lihkg_normaliser(monkeypatch):
    # field names from the actor's published dataset schema
    items = [{"thread_id": 4126423, "title": "騰訊今日大升", "content": "上車", "author": "x", "reply_count": 30,
              "like_count": 12, "created_at": "2026-12-04T10:00:00+08:00", "thread_url": "https://lihkg.com/thread/1",
              "source_query": "騰訊"},
             {"thread_id": 2, "title": "今晚食咩", "created_at": "2026-12-04T10:00:00+08:00", "source_query": "騰訊"}]
    monkeypatch.setattr(HK, "run_store_actor", lambda *a, **k: (items, {"run_id": "test"}))
    df, _ = HK.scrape_lihkg(Settings(), assets_for("HKEX"))
    assert len(df) == 1                                   # off-topic thread dropped
    assert df.iloc[0]["ticker"] == "0700.HK"
    assert df.iloc[0]["ts_utc"] == pd.Timestamp("2026-12-04T02:00:00Z")


def test_telegram_normaliser(monkeypatch):
    items = [{"id": 55, "date": "2026-12-03T09:00:00+00:00", "text": "$0700.HK Tencent rally, buy",
              "view_count": 1200, "reactions": {"👍": 7, "🔥": 3}, "source_id": 99, "source_name": "HK Stocks",
              "channel_info": {"subscribers": 25000}}]
    monkeypatch.setattr(HK, "run_store_actor", lambda *a, **k: (items, {"run_id": "test"}))
    df, _ = HK.scrape_telegram(Settings(), assets_for("HKEX"))
    r = df.iloc[0]
    assert r["ticker"] == "0700.HK" and r["likes"] == 10 and r["author_followers"] == 25000


def test_numeric_alias_needs_whole_token():
    assert HK.mentions(TENCENT, "0700 今日")
    assert not HK.mentions(TENCENT, "恒指 17000 點")


# ------------------------------------------------------------------ alignment
def test_post_after_close_goes_to_next_bar():
    dates = pd.DatetimeIndex(["2026-12-01", "2026-12-02", "2026-12-03"])
    closes = bar_close_utc(dates, "KRX")                     # 06:30 UTC
    ts = pd.Series(pd.to_datetime(["2026-12-01T06:29:00Z", "2026-12-01T06:31:00Z", "2026-12-03T07:00:00Z"]))
    bars = assign_bar(ts, closes)
    assert bars.iloc[0] == pd.Timestamp("2026-12-01")
    assert bars.iloc[1] == pd.Timestamp("2026-12-02")
    assert pd.isna(bars.iloc[2])                             # after the latest close -> live bucket


def test_mentions_scaled_by_coverage():
    dates = pd.DatetimeIndex(["2026-12-01", "2026-12-02"])
    closes = bar_close_utc(dates, "KRX")
    lo, hi = closes.iloc[0], closes.iloc[1]
    ts = pd.date_range(lo + pd.Timedelta(hours=1), periods=10, freq="5min")
    posts = pd.DataFrame({"source": "naver", "ticker": "005930.KS", "ts_utc": ts, "bar": pd.Timestamp("2026-12-02"),
                          "sentiment": 0.5, "likes": 0, "dislikes": 0, "replies": 0, "views": 0,
                          "author_followers": None, "holder_verified": False})
    cov = {"naver": {"005930.KS": [(lo + pd.Timedelta(hours=1), lo + pd.Timedelta(hours=7))]}}  # 6h of 24h
    out = daily_social(posts, "KRX", dates, cov, lo - pd.Timedelta(days=1))
    assert out.iloc[0]["mentions_est"] == pytest.approx(40)  # 10 posts / 6h * 24h


# ------------------------------------------------------------------ model
def _synthetic(n_days=300, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-06-02", periods=n_days)
    prices, social = {}, []
    assets = assets_for("KRX")
    for a in assets:
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n_days)))
        prices[a.ticker] = pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c,
                                         "Volume": 1.0}, index=dates)
        for d in dates[-8:]:
            social.append({"ticker": a.ticker, "date": d, "n_posts": 50, "mentions_est": 50.0,
                           "sent_w": rng.normal(), "bull_share": 0.5, "holder_share": 0.1})
    idx = prices[assets[0].ticker]
    return assets, prices, idx, pd.DataFrame(social), dates


def test_walk_forward_has_no_lookahead(monkeypatch):
    assets, prices, idx, social, dates = _synthetic()
    panel = build_panel(assets, prices, idx, social, pd.DataFrame())
    seen = []
    real = M._fit_predict

    def spy(train, test, wtrain):
        seen.append((train["date"].max(), test["date"].min(), wtrain["date"].max() if len(wtrain) else None))
        return real(train, test, wtrain)

    monkeypatch.setattr(M, "_fit_predict", spy)
    start = pd.Timestamp(dates[-8]).tz_localize("UTC")
    res = M.walk_forward(panel, start)
    assert len(res) > 0
    for train_max, test_date, w_max in seen:
        assert train_max < test_date
        assert w_max is None or w_max < test_date


def test_forecast_and_levels_are_sane():
    assets, prices, idx, social, dates = _synthetic()
    panel = build_panel(assets, prices, idx, social, pd.DataFrame())
    start = pd.Timestamp(dates[-8]).tz_localize("UTC")
    fc = M.forecast(panel, start, M.walk_forward(panel, start))
    assert set(fc["ticker"]) == {a.ticker for a in assets}
    assert (fc["pred_lo"] < fc["pred_close"]).all() and (fc["pred_close"] < fc["pred_hi"]).all()
    lv = support_resistance(prices[assets[0].ticker])
    last = prices[assets[0].ticker]["Close"].iloc[-1]
    assert lv["support"] < last < lv["resistance"] or lv["support"] <= last
