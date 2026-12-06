"""Post-level sentiment scoring.

Default: a hand-built *retail trader* lexicon for Korean, Cantonese/Chinese and
English. Generic sentiment models miss the slang that carries most of the signal
on these boards: 떡상/떡락 ("rice-cake rise/fall" = moon/crash), 가즈아 (to the
moon), 물렸다 (bag-holding), 한강 (suicide joke = catastrophic loss), 坐艇
("sitting in the boat" = stuck in a loser), 上車/落車 (get on/off), 割韭菜
(retail getting harvested), 好友/淡友 (bulls/bears) ...

Optional: `USE_CLAUDE=1` scores posts with Claude in batches (structured output),
which handles sarcasm and context better. The lexicon stays the fallback.
"""
from __future__ import annotations

import json
import logging
import math
import re
from typing import Iterable

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# term -> weight in [-2, 2]
LEXICON: dict[str, float] = {
    # ---------------- Korean ----------------
    "떡상": 2, "가즈아": 1.5, "가자": 1, "상한가": 2, "급등": 1.5, "폭등": 2, "신고가": 1.5, "반등": 1,
    "상승": 1, "오른다": 1, "오르": 0.5, "매수": 0.8, "풀매수": 1.5, "추매": 1, "줍줍": 1.2, "매집": 1,
    "호재": 1.5, "저평가": 1, "바닥": 0.6, "돌파": 1, "익절": 0.6, "수익": 0.6, "불기둥": 2, "양봉": 0.8,
    "기대": 0.6, "강세": 1, "실적개선": 1.2, "목표가 상향": 1.5, "외인 매수": 1, "기관 매수": 1,
    "떡락": -2, "하한가": -2, "급락": -1.5, "폭락": -2, "하락": -1, "떨어": -0.8, "매도": -0.8,
    "손절": -1.2, "물렸": -1.2, "물타기": -0.6, "악재": -1.5, "고점": -0.6, "설거지": -1.5,
    "한강": -2, "망했": -1.8, "탈출": -1, "약세": -1, "음봉": -0.8, "공매도": -1, "개미털기": -0.8,
    "손실": -1, "고평가": -1, "거품": -1.2, "외인 매도": -1, "기관 매도": -1, "존버": -0.3,
    "ㅠㅠ": -0.5, "ㅜㅜ": -0.5, "ㅋㅋ": 0.1,
    # ---------------- Cantonese / Chinese ----------------
    "大升": 1.8, "爆升": 2, "急升": 1.5, "升": 0.6, "漲": 0.8, "涨": 0.8, "反彈": 1, "反弹": 1,
    "好友": 1, "牛市": 1.5, "上車": 1.2, "上车": 1.2, "入貨": 1, "入货": 1, "揸貨": 0.8, "揸": 0.5,
    "加注": 1, "抄底": 1, "見底": 1, "见底": 1, "利好": 1.5, "突破": 1, "創新高": 1.5, "新高": 1.2,
    "買入": 0.8, "买入": 0.8, "看好": 1.2, "睇好": 1.2, "賺": 0.8, "赚": 0.8, "正": 0.3, "食糊": 1.5,
    "大跌": -1.8, "插水": -2, "急跌": -1.5, "跌": -0.6, "淡友": -1, "熊市": -1.5, "落車": -1.2,
    "落车": -1.2, "走貨": -1, "走货": -1, "沽": -0.8, "沽空": -1.2, "做空": -1.2, "止蝕": -1.2,
    "止损": -1.2, "坐艇": -1.5, "套牢": -1.5, "見頂": -1, "见顶": -1, "利淡": -1.5, "利空": -1.5,
    "割韭菜": -1.5, "韭菜": -0.8, "賣出": -0.8, "卖出": -0.8, "看淡": -1.2, "睇淡": -1.2, "輸": -0.8,
    "蝕": -1, "爆煲": -2, "唔掂": -1, "仆街": -1.2, "跌穿": -1.5, "破位": -1.2,
    # ---------------- English ----------------
    "bullish": 1.5, "moon": 1.5, "rally": 1.2, "breakout": 1.2, "buy": 0.6, "long": 0.4, "upgrade": 1.2,
    "beat": 0.8, "surge": 1.4, "soar": 1.4, "record high": 1.4, "outperform": 1, "calls": 0.5,
    "bearish": -1.5, "dump": -1.5, "crash": -1.8, "sell": -0.6, "short": -0.6, "downgrade": -1.2,
    "miss": -0.8, "plunge": -1.6, "slump": -1.3, "underperform": -1, "puts": -0.5, "bagholder": -1.2,
    # news-headline verbs
    "gains": 1, "gain": 0.8, "jumps": 1.3, "jump": 1.2, "rises": 1, "rise": 0.8, "climbs": 1, "climb": 0.8,
    "rallies": 1.2, "soars": 1.5, "surges": 1.5, "rebounds": 1.1, "rebound": 1, "beats": 1, "tops": 0.6,
    "raises": 0.6, "boost": 0.8, "boosts": 0.8, "record": 0.6, "upbeat": 1, "optimism": 1, "strong": 0.6,
    "slips": -1, "slip": -0.9, "sheds": -1, "falls": -1, "fall": -0.8, "drops": -1, "drop": -0.8,
    "declines": -1, "decline": -0.9, "tumbles": -1.5, "tumble": -1.4, "sinks": -1.3, "slides": -1.1,
    "misses": -1, "cuts": -0.7, "probe": -0.8, "fine": -0.5, "lawsuit": -0.9, "weak": -0.8,
    "warning": -0.8, "loss": -0.9, "losses": -0.9, "selloff": -1.4, "sell-off": -1.4, "slowdown": -0.9,
}

# negators flip a term that follows within a few characters
NEGATORS = ("안 ", "못 ", "안", "못", "唔", "不", "冇", "沒", "没", "not ", "no ", "never ")
NEG_WINDOW = 3

_TERMS = sorted(LEXICON, key=len, reverse=True)
# ASCII terms need word boundaries ("short" must not fire on "shortage"); CJK has no spaces.
_PATTERN = re.compile("|".join(rf"\b{re.escape(t)}\b" if t.isascii() else re.escape(t) for t in _TERMS),
                      re.IGNORECASE)


def lexicon_score(text: str) -> tuple[float, int]:
    """Return (score in [-1,1], number of matched terms)."""
    if not text:
        return 0.0, 0
    total, hits = 0.0, 0
    for m in _PATTERN.finditer(text):
        w = LEXICON.get(m.group(0)) or LEXICON.get(m.group(0).lower(), 0.0)
        pre = text[max(0, m.start() - NEG_WINDOW - 3):m.start()]
        if any(pre.endswith(n) or pre.rstrip().endswith(n.strip()) for n in NEGATORS):
            w = -w
        total += w
        hits += 1
    if hits == 0:
        return 0.0, 0
    return float(math.tanh(total / 2.0)), hits


def score_lexicon(df: pd.DataFrame) -> pd.DataFrame:
    text = (df["title"].fillna("") + " " + df["text"].fillna("")).str.slice(0, 2000)
    res = text.map(lexicon_score)
    df = df.copy()
    df["sentiment"] = res.map(lambda x: x[0])
    df["sent_hits"] = res.map(lambda x: x[1])
    df["sent_engine"] = "lexicon"
    return df


# ---------------------------------------------------------------- Claude (optional)
def score_claude(df: pd.DataFrame, model: str, batch_size: int = 40, max_posts: int = 1500) -> pd.DataFrame:
    """Score posts with Claude using structured output. Falls back to the lexicon on any failure."""
    try:
        import anthropic
        from pydantic import BaseModel, Field
    except ImportError:
        log.warning("anthropic SDK not installed; using lexicon")
        return score_lexicon(df)

    class PostScore(BaseModel):
        i: int
        sentiment: float = Field(description="-1 very bearish .. +1 very bullish on the named stock; 0 neutral/off-topic")

    class Scores(BaseModel):
        scores: list[PostScore]

    df = score_lexicon(df)
    client = anthropic.Anthropic()
    # spend the budget on the posts that matter most: highest engagement first
    order = df.assign(_e=df["likes"].fillna(0) + df["views"].fillna(0) / 50).sort_values("_e", ascending=False)
    idx = list(order.index[:max_posts])
    system = ("You score retail investor forum posts (Korean, Cantonese, Chinese, English) for sentiment "
              "toward the named stock. Understand trader slang and sarcasm (e.g. 떡상, 가즈아, 물렸다, 한강, "
              "坐艇, 上車, 割韭菜). Return one score per post id.")
    for start in range(0, len(idx), batch_size):
        chunk = idx[start:start + batch_size]
        lines = [{"i": int(k), "stock": df.at[k, "ticker"],
                  "text": f"{df.at[k, 'title']} {df.at[k, 'text']}"[:500]} for k in chunk]
        try:
            resp = client.messages.parse(
                model=model,
                max_tokens=4000,
                output_config={"effort": "low"},
                system=system,
                messages=[{"role": "user", "content": json.dumps(lines, ensure_ascii=False)}],
                output_format=Scores,
            )
            if resp.stop_reason == "refusal" or resp.parsed_output is None:
                continue
            for s in resp.parsed_output.scores:
                if s.i in df.index:
                    df.at[s.i, "sentiment"] = float(np.clip(s.sentiment, -1, 1))
                    df.at[s.i, "sent_engine"] = "claude"
        except anthropic.APIError as e:
            log.warning("Claude scoring batch failed (%s); keeping lexicon scores", e)
    return df


def score_posts(df: pd.DataFrame, use_claude: bool = False, model: str = "claude-opus-5-5") -> pd.DataFrame:
    if df.empty:
        return df
    return score_claude(df, model) if use_claude else score_lexicon(df)


def engagement_weight(df: pd.DataFrame) -> pd.Series:
    """Heavier weight for posts people actually read/agreed with and for big channels."""
    likes = df["likes"].fillna(0).astype(float)
    dislikes = df["dislikes"].fillna(0).astype(float)
    replies = df["replies"].fillna(0).astype(float)
    views = df["views"].fillna(0).astype(float)
    foll = pd.to_numeric(df["author_followers"], errors="coerce").fillna(0)
    return (1 + np.log1p(likes + replies) + 0.5 * np.log1p(dislikes)
            + 0.5 * np.log1p(views / 50) + 0.5 * np.log1p(foll / 1000))


PRICE_RE = re.compile(r"(?<![\d.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?:\s*(만원|만|원|元|蚊|hkd|krw))?", re.I)


def crowd_price_levels(texts: Iterable[str], price: float, band: float = 0.15, top: int = 3) -> list[float]:
    """Price levels the crowd keeps mentioning near the current price ("magnets"):
    round numbers retail anchors on (20만, 200元 ...) often act as intraday S/R."""
    vals = []
    for t in texts:
        for num, unit in PRICE_RE.findall(t or ""):
            try:
                v = float(num.replace(",", ""))
            except ValueError:
                continue
            if unit in ("만", "만원"):
                v *= 10_000
            if price * (1 - band) <= v <= price * (1 + band) and v not in (price,):
                vals.append(v)
    if len(vals) < 3:
        return []
    # round to 3 significant figures (people quote round numbers) and keep repeat mentions
    counts = pd.Series([float(f"{v:.3g}") for v in vals]).value_counts()
    return [float(x) for x in counts[counts >= 3].head(top).index]
