"""n+1 price model with strict walk-forward (out-of-sample) validation.

Two stages, because 10 days of social data is ~7 sessions - far too few to fit
a model from scratch, while price history is plentiful:

1. Technical base: pooled Ridge per exchange on 2 years of daily bars
   (momentum, volatility, RSI, MA gap, index return) -> next-session return.
2. Sentiment overlay: a heavily-regularised Ridge that explains the *residual*
   of stage 1 with social/news features, fitted only on the scraped window.

Validation is walk-forward by date: to predict session d, both stages are fit
only on rows whose target was known before d (target date < d). Benchmarks:
random walk (price unchanged) and the technical base alone, so we can see
whether sentiment adds anything out of sample.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import SENT_FEATURES, TECH_FEATURES

log = logging.getLogger(__name__)
OVERLAY_ALPHA = 25.0


def _tech_model():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 30)))


def _overlay_model():
    # No intercept and no centering: zero sentiment must mean zero adjustment. With an intercept
    # the overlay just learns the window's average drift (e.g. a +2% rally week) and replays it.
    return make_pipeline(StandardScaler(with_mean=False), Ridge(alpha=OVERLAY_ALPHA, fit_intercept=False))


def _fit_predict(train: pd.DataFrame, test: pd.DataFrame, window_train: pd.DataFrame) -> pd.DataFrame:
    tech = _tech_model().fit(train[TECH_FEATURES], train["target"])
    out = test[["ticker", "date", "close", "target"]].copy()
    out["pred_tech"] = tech.predict(test[TECH_FEATURES])
    out["pred_sent"] = out["pred_tech"]
    w = window_train[window_train["has_social"]]
    if len(w) >= 6 and w["date"].nunique() >= 2:
        resid = w["target"] - tech.predict(w[TECH_FEATURES])
        ov = _overlay_model().fit(w[SENT_FEATURES], resid)
        has = test["has_social"].values
        out.loc[has, "pred_sent"] = out.loc[has, "pred_tech"] + ov.predict(test.loc[has, SENT_FEATURES])
    return out


def walk_forward(panel: pd.DataFrame, window_start: pd.Timestamp, min_window_dates: int = 2) -> pd.DataFrame:
    """Out-of-sample predictions for every window session with a known next-day close."""
    p = panel.dropna(subset=TECH_FEATURES).copy()
    known = p.dropna(subset=["target"])
    win_dates = sorted(known.loc[known["date"] >= window_start.tz_localize(None).normalize(), "date"].unique())
    preds = []
    for d in win_dates[min_window_dates:]:
        # We predict at session d's close. Row x's target (close[x+1]/close[x]) is known once
        # session x+1 has closed, so every row dated before d is fair game, and nothing else is.
        train = known[known["date"] < d]
        wtrain = train[train["date"] >= window_start.tz_localize(None).normalize()]
        test = known[known["date"] == d]
        preds.append(_fit_predict(train, test, wtrain))
    if not preds:
        return pd.DataFrame()
    res = pd.concat(preds, ignore_index=True)
    res["actual_close"] = res["close"] * (1 + res["target"])
    return res


def score(res: pd.DataFrame) -> pd.DataFrame:
    """MAE (price, %), RMSE (return), hit-rate for RW, tech and tech+sentiment."""
    if res.empty:
        return pd.DataFrame()
    rows = []
    for name, col in (("Random walk", None), ("Technical", "pred_tech"), ("Technical + sentiment", "pred_sent")):
        pr = np.zeros(len(res)) if col is None else res[col].values
        err = pr - res["target"].values
        hit = np.nan if col is None else float(np.mean(np.sign(pr) == np.sign(res["target"].values)))
        rows.append({"model": name, "n": len(res), "MAE_%": 100 * np.mean(np.abs(err)),
                     "RMSE_%": 100 * np.sqrt(np.mean(err ** 2)), "hit_rate": hit})
    return pd.DataFrame(rows)


def forecast(panel: pd.DataFrame, window_start: pd.Timestamp, oos: pd.DataFrame) -> pd.DataFrame:
    """Fit on everything known and predict the next session for each ticker's latest bar."""
    p = panel.dropna(subset=TECH_FEATURES)
    known = p.dropna(subset=["target"])
    latest = p.sort_values("date").groupby("ticker").tail(1)
    wtrain = known[known["date"] >= window_start.tz_localize(None).normalize()]
    out = _fit_predict(known, latest, wtrain)
    # uncertainty band from out-of-sample residuals (fallback: recent realised vol)
    if not oos.empty:
        sd = float(np.std(oos["pred_sent"] - oos["target"]))
    else:
        sd = float(latest["vol20"].median())
    out["ret_sd"] = sd
    out["pred_ret"] = out["pred_sent"]
    out["pred_close"] = out["close"] * (1 + out["pred_ret"])
    out["pred_lo"] = out["close"] * (1 + out["pred_ret"] - sd)
    out["pred_hi"] = out["close"] * (1 + out["pred_ret"] + sd)
    return out.drop(columns=["target"])
