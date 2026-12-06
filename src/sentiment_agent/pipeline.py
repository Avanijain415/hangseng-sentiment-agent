"""End-to-end run: scrape -> score -> align -> validate -> forecast -> report."""
from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path

import pandas as pd

from . import config as C
from .features import attach_bars, build_panel, daily_news, daily_social
from .fetchers import make_fetcher
from .market import fetch_news, load_prices, support_resistance
from .model import forecast, score, walk_forward
from .sentiment import engagement_weight, lexicon_score, score_posts
from .signals import build_cards
from .sources.hongkong import scrape_hongkong
from .sources.korea import scrape_korea

log = logging.getLogger(__name__)


def scrape(settings: C.Settings, run_dir: Path, now: pd.Timestamp) -> dict:
    fetcher = make_fetcher(settings)
    log.info("fetch mode: %s", fetcher.name)
    kr, kr_cov = scrape_korea(settings, fetcher, now)
    hk, hk_meta = scrape_hongkong(settings)
    posts = pd.concat([d for d in (kr, hk) if not d.empty], ignore_index=True) if (len(kr) or len(hk)) \
        else pd.DataFrame()
    news = pd.DataFrame([n for a in C.ASSETS for n in fetch_news(settings, a)])
    runs = getattr(fetcher, "runs", []) + [m for m in hk_meta if m]
    raw = {"posts": posts, "news": news, "coverage": kr_cov, "apify_runs": runs, "now": now,
           "fetch_mode": fetcher.name}
    with open(run_dir / "raw.pkl", "wb") as fh:
        pickle.dump(raw, fh)
    (run_dir / "apify_runs.json").write_text(json.dumps(runs, indent=2, default=str), encoding="utf-8")
    return raw


def analyse(settings: C.Settings, raw: dict, run_dir: Path) -> dict:
    now: pd.Timestamp = raw["now"]
    window_start = now - pd.Timedelta(days=settings.lookback_days)
    posts = raw["posts"]
    if not posts.empty:
        posts = posts.copy()
        posts["ts_utc"] = pd.to_datetime(posts["ts_utc"], utc=True)
        posts = posts[(posts["ts_utc"] >= window_start) & (posts["ts_utc"] <= now)]
        posts = score_posts(posts, settings.anthropic_enabled, settings.claude_model)
        posts["w"] = engagement_weight(posts)
    news = raw["news"]
    if not news.empty:   # rescore so lexicon changes apply to reused runs too
        news = news.copy()
        news["sentiment"] = news["text"].fillna(news["title"]).map(lambda t: lexicon_score(t)[0])

    tickers = [a.ticker for a in C.ASSETS] + [e.index for e in C.EXCHANGES.values()]
    prices = load_prices(tickers)

    out = {"exchanges": {}, "window_start": window_start, "now": now, "fetch_mode": raw["fetch_mode"],
           "apify_runs": raw["apify_runs"], "lookback": settings.lookback_days, "engine": "claude" if settings.anthropic_enabled else "lexicon"}
    all_cards, all_oos, all_posts = [], [], []
    for ex_name, ex in C.EXCHANGES.items():
        assets = [a for a in C.assets_for(ex_name) if a.ticker in prices]
        if not assets:
            continue
        dates = prices[assets[0].ticker].index
        p_ex = posts[posts["exchange"] == ex_name] if not posts.empty else pd.DataFrame()
        p_ex = attach_bars(p_ex, ex_name, dates)
        social = daily_social(p_ex, ex_name, dates, raw["coverage"], window_start)
        n_ex = news[news["ticker"].isin([a.ticker for a in assets])] if not news.empty else pd.DataFrame()
        nd = daily_news(n_ex, ex_name, dates)
        panel = build_panel(assets, prices, prices.get(ex.index), social, nd)
        oos = walk_forward(panel, window_start)
        metrics = score(oos)
        fc = forecast(panel, window_start, oos)
        levels = {a.ticker: support_resistance(prices[a.ticker]) for a in assets}
        cards = build_cards(assets, prices, panel, p_ex if len(p_ex) else pd.DataFrame(columns=["ticker"]),
                            n_ex if len(n_ex) else pd.DataFrame(columns=["ticker"]), levels, fc)
        daily = panel[panel["date"] >= window_start.tz_localize(None).normalize()][
            ["ticker", "date", "close", "sent_w", "mentions_est", "n_posts", "has_social"]]
        out["exchanges"][ex_name] = {"cards": cards, "metrics": metrics, "oos": oos, "daily": daily,
                                     "currency": ex.currency, "sources": ex.sources,
                                     "posts_by_source": p_ex.groupby("source").size().to_dict() if len(p_ex) else {}}
        all_cards.append(cards)
        if len(oos):
            all_oos.append(oos.assign(exchange=ex_name))
        if len(p_ex):
            all_posts.append(p_ex)

    # persist tidy outputs
    cards = pd.concat(all_cards, ignore_index=True)
    cards.drop(columns=["top_posts", "news"]).to_csv(run_dir / "signals.csv", index=False, encoding="utf-8-sig")
    if all_oos:
        pd.concat(all_oos).to_csv(run_dir / "walk_forward_predictions.csv", index=False)
    if all_posts:
        cols = ["source", "exchange", "ticker", "post_id", "ts_utc", "bar", "title", "text", "likes", "dislikes",
                "views", "replies", "author", "author_followers", "holder_verified", "sentiment", "w", "url"]
        pd.concat(all_posts)[cols].to_csv(run_dir / "posts.csv", index=False, encoding="utf-8-sig")
    if not news.empty:
        news.to_csv(run_dir / "news.csv", index=False, encoding="utf-8-sig")
    # forecast ledger for `check` (n+1 verification once the next session closes)
    ledger = cards[["exchange", "ticker", "last_bar", "price", "pred_close", "pred_lo", "pred_hi", "pred_ret",
                    "direction", "position"]].copy()
    ledger["run_id"] = run_dir.name
    C.PRED_DIR.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(C.PRED_DIR / f"forecast_{run_dir.name}.csv", index=False)
    return out


def check_forecasts() -> pd.DataFrame:
    """Score every saved n+1 forecast whose next session has now closed."""
    files = sorted(C.PRED_DIR.glob("forecast_*.csv"))
    if not files:
        return pd.DataFrame()
    led = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    prices = load_prices(led["ticker"].unique().tolist(), period="3mo")
    rows = []
    for r in led.itertuples():
        px = prices.get(r.ticker)
        if px is None:
            continue
        after = px[px.index > pd.Timestamp(r.last_bar)]
        if after.empty:
            rows.append({**r._asdict(), "status": "pending"})
            continue
        actual = float(after["Close"].iloc[0])
        act_ret = actual / r.price - 1
        rows.append({**r._asdict(), "status": "scored", "actual_date": after.index[0].strftime("%Y-%m-%d"),
                     "actual_close": actual, "abs_err_%": abs(r.pred_close / actual - 1) * 100,
                     "rw_abs_err_%": abs(r.price / actual - 1) * 100,
                     "direction_hit": bool((r.pred_ret > 0) == (act_ret > 0)),
                     "in_band": bool(r.pred_lo <= actual <= r.pred_hi)})
    df = pd.DataFrame(rows).drop(columns=["Index"], errors="ignore")
    df.to_csv(C.PRED_DIR / "scorecard.csv", index=False)
    return df
