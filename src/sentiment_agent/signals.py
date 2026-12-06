"""Per-ticker signal card: sentiment, direction, position, levels."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .sentiment import crowd_price_levels


def direction_label(x: float, thr: float = 0.05) -> str:
    if x > thr:
        return "Bullish"
    if x < -thr:
        return "Bearish"
    return "Neutral"


def position_call(pred_ret: float, ret_sd: float, sent: float, levels: dict, price: float) -> dict:
    """Trade idea only when model and crowd agree and the move clears a noise threshold.
    Stops/targets come from the S/R map, not from the forecast alone."""
    edge = pred_ret / ret_sd if ret_sd > 0 else 0
    atr = levels["atr"]
    if edge > 0.25 and sent >= -0.05:
        stop = min(levels["support"], price - atr) - 0.25 * atr
        target = max(levels["resistance"], price * (1 + pred_ret))
        side = "LONG"
    elif edge < -0.25 and sent <= 0.05:
        stop = max(levels["resistance"], price + atr) + 0.25 * atr
        target = min(levels["support"], price * (1 + pred_ret))
        side = "SHORT"
    else:
        return {"side": "FLAT", "stop": None, "target": None, "rr": None, "edge": edge}
    rr = abs(target - price) / abs(price - stop) if stop != price else None
    return {"side": side, "stop": stop, "target": target, "rr": rr, "edge": edge}


def build_cards(assets, prices, panel, posts, news, levels, fc) -> pd.DataFrame:
    rows = []
    for a in assets:
        if a.ticker not in prices:
            continue
        px = prices[a.ticker]
        price = float(px["Close"].iloc[-1])
        p_t = posts[posts["ticker"] == a.ticker] if not posts.empty else posts
        n_t = news[news["ticker"] == a.ticker] if not news.empty else news
        pan = panel[(panel["ticker"] == a.ticker) & panel["has_social"]]
        f = fc[fc["ticker"] == a.ticker].iloc[0] if (fc["ticker"] == a.ticker).any() else None

        if len(p_t):
            w = p_t["w"].values
            sent = float(np.average(p_t["sentiment"], weights=w))
            polar = p_t[p_t["sentiment"].abs() > 0.1]
            bull_share = float((polar["sentiment"] > 0).mean()) if len(polar) else np.nan
            last = pan.sort_values("date").tail(2)["sent_w"].tolist()
            trend = (last[-1] - last[0]) if len(last) == 2 else 0.0
        else:
            sent, bull_share, trend = np.nan, np.nan, 0.0
        # posts after the latest close (overnight / weekend): not in any training bar yet, shown as live mood
        live = p_t[p_t["bar"].isna()] if len(p_t) and "bar" in p_t else p_t.iloc[0:0]
        live_sent = float(np.average(live["sentiment"], weights=live["w"])) if len(live) else np.nan
        news_sent = float(n_t["sentiment"].mean()) if len(n_t) else np.nan
        # blend: social carries the signal, news confirms (or is all we have)
        parts = [(sent, 0.7), (news_sent, 0.3)]
        parts = [(v, wt) for v, wt in parts if not pd.isna(v)]
        blended = sum(v * wt for v, wt in parts) / sum(wt for _, wt in parts) if parts else 0.0

        lv = levels[a.ticker]
        crowd = crowd_price_levels((p_t["title"].fillna("") + " " + p_t["text"].fillna("")).tolist(), price) \
            if len(p_t) else []
        pred_ret = float(f["pred_ret"]) if f is not None else 0.0
        ret_sd = float(f["ret_sd"]) if f is not None else 0.02
        pos = position_call(pred_ret, ret_sd, blended, lv, price)
        holder = p_t["holder_verified"].dropna() if len(p_t) else pd.Series(dtype=float)
        mentions_total = float(pan["mentions_est"].sum()) if len(pan) else 0.0
        top_posts = (p_t.assign(_s=p_t["w"] * p_t["sentiment"].abs())
                     .sort_values("_s", ascending=False).head(3)) if len(p_t) else p_t
        rows.append({
            "exchange": a.exchange, "ticker": a.ticker, "name": a.name, "price": price,
            "chg_1d": float(px["Close"].pct_change().iloc[-1]),
            "last_bar": px.index[-1].strftime("%Y-%m-%d"),
            "mentions_est": mentions_total, "posts_scraped": int(len(p_t)),
            "sources": ", ".join(sorted(p_t["source"].unique())) if len(p_t) else "",
            "social_sent": sent, "news_sent": news_sent, "sentiment": blended,
            "direction": direction_label(blended), "sent_trend": trend,
            "live_sent": live_sent, "live_posts": int(len(live)), "bull_share": bull_share,
            "holder_share": float(holder.astype(float).mean()) if len(holder) else np.nan,
            "support": lv["support"], "resistance": lv["resistance"], "pivot": lv["pivots"]["P"],
            "crowd_levels": crowd,
            "pred_close": float(f["pred_close"]) if f is not None else np.nan,
            "pred_lo": float(f["pred_lo"]) if f is not None else np.nan,
            "pred_hi": float(f["pred_hi"]) if f is not None else np.nan,
            "pred_ret": pred_ret, "pred_tech_ret": float(f["pred_tech"]) if f is not None else np.nan,
            "position": pos["side"], "stop": pos["stop"], "target": pos["target"], "rr": pos["rr"],
            "top_posts": [{"source": r.source, "text": (f"{r.title} {r.text}").strip()[:160],
                           "sent": float(r.sentiment), "url": r.url} for r in top_posts.itertuples()],
            "news": [{"title": r.title, "url": r.url, "sent": float(r.sentiment),
                      "provider": getattr(r, "provider", "exa")} for r in n_t.head(4).itertuples()]
            if len(n_t) else [],
        })
    cards = pd.DataFrame(rows)
    return cards.sort_values(["exchange", "mentions_est", "sentiment"], ascending=[True, False, False])
