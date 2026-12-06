"""Naver Finance 종목토론실 + Daum Finance 토론 scrapers (via Apify cheerio-scraper).

Volume differs by ~100x between tickers (Samsung gets ~100 Naver posts per
30 minutes in session; Kakao ~100 per two days), so "take the newest N pages"
would give Samsung half a day and Kakao ten. Instead we sample the 10-day
window *evenly in time*:

* Naver post ids are a single global sequence across all boards, so every page
  we fetch (for any ticker) is an (id, time) anchor. We interpolate the id that
  corresponds to each target time, jump there with `offset=-id`, and grow those
  "segments" backwards in later rounds until they meet or the budget runs out.
* Daum is low volume and page-indexed, so we crawl it fully.

Daily mention counts are then exact where coverage is complete and estimated
from the local posting rate (posts / covered seconds) where it is sampled.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import Asset, Settings, assets_for

log = logging.getLogger(__name__)
KST = "Asia/Seoul"

NAVER_URL = ("https://m.stock.naver.com/front-api/discussion/list?discussionType=domesticStock"
             "&itemCode={code}&pageSize={size}&isHolderOnly=false&excludesItemNews=true"
             "&isItemNewsOnly=false{offset}")
DAUM_URL = "https://finance.daum.net/content/debates/A{code}?page={page}&perPage={size}"


def _kst_to_utc(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.tz_localize(KST).dt.tz_convert("UTC")


# ---------------------------------------------------------------- parsing
def parse_naver(asset: Asset, payload: dict) -> list[dict]:
    posts = ((payload or {}).get("result") or {}).get("posts") or []
    rows = []
    for p in posts:
        if p.get("postType") not in (None, "normal"):
            continue
        w = p.get("writer") or {}
        rows.append({
            "source": "naver", "ticker": asset.ticker, "exchange": asset.exchange,
            "post_id": int(p["id"]), "ts_local": p.get("writtenAt"),
            "title": p.get("title") or "", "text": p.get("contentSwReplaced") or "",
            "likes": p.get("recommendCount") or 0, "dislikes": p.get("notRecommendCount") or 0,
            "views": p.get("viewCount") or 0, "replies": None,
            "author": w.get("nickname"), "author_followers": None,
            # Naver verifies brokerage-linked holders: a direct read on *positioning*
            "holder_verified": bool(p.get("isHolderVerified") or w.get("isHolderVerified")),
            "url": f"https://stock.naver.com/domestic/stock/{asset.code}/discussion/{p['id']}",
        })
    return rows


def parse_daum(asset: Asset, payload: dict, page: int, size: int) -> list[dict]:
    posts = ((payload or {}).get("data") or {}).get("posts") or []
    rows = []
    for i, p in enumerate(posts):
        rows.append({
            "source": "daum", "ticker": asset.ticker, "exchange": asset.exchange,
            "post_id": int(p["id"]), "ts_local": p.get("createdAt"),
            "title": p.get("title") or "", "text": p.get("content") or "",
            "likes": p.get("agreeCount") or 0, "dislikes": p.get("disagreeCount") or 0,
            "views": p.get("readCount") or 0, "replies": p.get("commentCount") or 0,
            "author": p.get("daumName"), "author_followers": None, "holder_verified": None,
            "url": f"https://finance.daum.net/quotes/A{asset.code}#talks/{p['id']}",
            "_rank": (page - 1) * size + i,
        })
    return rows


# ---------------------------------------------------------------- sampling state
@dataclass
class Segment:
    top_cursor: int | None          # cursor used to fetch the segment's first page
    pages: int = 0
    oldest_id: int | None = None
    newest_ts: pd.Timestamp | None = None
    oldest_ts: pd.Timestamp | None = None
    exhausted: bool = False


@dataclass
class TickerState:
    asset: Asset
    rows: list[dict] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)
    pages: int = 0


def _ts(row: dict) -> pd.Timestamp:
    return pd.Timestamp(row["ts_local"]).tz_localize(KST).tz_convert("UTC")


class NaverSampler:
    def __init__(self, settings: Settings, fetcher, now_utc: pd.Timestamp):
        self.s, self.fetcher = settings, fetcher
        self.size = settings.page_size
        self.start = now_utc - pd.Timedelta(days=settings.lookback_days)
        self.anchors: list[tuple[int, float]] = []   # (global id, unix seconds)

    def _req(self, asset: Asset, cursor: int | None, key: str) -> dict:
        off = f"&offset=-{cursor}" if cursor else ""
        return {"key": key, "url": NAVER_URL.format(code=asset.code, size=self.size, offset=off)}

    def _absorb(self, st: TickerState, seg: Segment, payload: dict):
        rows = parse_naver(st.asset, payload)
        st.pages += 1
        seg.pages += 1
        if not rows:
            seg.exhausted = True
            return
        for r in rows:
            r["_ts"] = _ts(r)
            self.anchors.append((r["post_id"], r["_ts"].timestamp()))
        st.rows.extend(rows)
        seg.oldest_id = min(r["post_id"] for r in rows)
        seg.oldest_ts = min(r["_ts"] for r in rows)
        if seg.newest_ts is None:
            seg.newest_ts = max(r["_ts"] for r in rows)
        if len(rows) < self.size * 0.5:
            seg.exhausted = True

    def _id_at(self, t: pd.Timestamp) -> int:
        """Interpolate the global post id at time t from every anchor seen so far."""
        a = np.array(sorted(set(self.anchors), key=lambda x: x[1]), dtype=float)
        ids, ts = a[:, 0], a[:, 1]
        x = t.timestamp()
        if ts[0] <= x <= ts[-1]:
            return int(np.interp(x, ts, ids))
        slope = np.polyfit(ts, ids, 1)[0] if len(ts) > 2 and ts[-1] - ts[0] > 3600 else 0.65
        ref_t, ref_id = (ts[0], ids[0]) if x < ts[0] else (ts[-1], ids[-1])
        return int(ref_id + slope * (x - ref_t))

    def run(self, assets: list[Asset]) -> pd.DataFrame:
        states = {a.ticker: TickerState(a) for a in assets}
        # round 1: newest page everywhere
        reqs = []
        for a in assets:
            st = states[a.ticker]
            st.segments.append(Segment(top_cursor=None))
            reqs.append(self._req(a, None, f"naver|{a.ticker}|0"))
        self._apply(states, self.fetcher.fetch(reqs))
        self._calibrate(assets[0])

        # round 2: seed segments evenly over the window for tickers that need sampling
        reqs = []
        for st in states.values():
            seg0 = st.segments[0]
            if seg0.oldest_ts is None or seg0.oldest_ts <= self.start or seg0.exhausted:
                continue
            span = (seg0.newest_ts - seg0.oldest_ts).total_seconds() or 1
            pages_needed = (seg0.oldest_ts - self.start).total_seconds() / span
            n_seeds = int(min(self.s.pages_per_ticker - st.pages, math.ceil(pages_needed)))
            if n_seeds <= 0:
                continue
            targets = pd.date_range(self.start, seg0.oldest_ts, periods=n_seeds + 1)[1:]
            for t in targets:
                seg = Segment(top_cursor=self._id_at(t))
                st.segments.append(seg)
                reqs.append(self._req(st.asset, seg.top_cursor, f"naver|{st.asset.ticker}|{len(st.segments)-1}"))
        self._apply(states, self.fetcher.fetch(reqs))

        # rounds 3..n: extend each segment backwards until it meets the next older one
        for _ in range(max(0, self.s.max_rounds - 2)):
            reqs = []
            for st in states.values():
                segs = sorted([g for g in st.segments if g.oldest_ts is not None],
                              key=lambda g: g.newest_ts, reverse=True)
                for i, seg in enumerate(segs):
                    if st.pages + len([r for r in reqs if r["key"].startswith(f"naver|{st.asset.ticker}|")]) \
                            >= self.s.pages_per_ticker:
                        break
                    if seg.exhausted or seg.oldest_ts <= self.start:
                        continue
                    nxt = segs[i + 1] if i + 1 < len(segs) else None
                    if nxt is not None and nxt.newest_ts >= seg.oldest_ts:
                        continue   # already contiguous with the next (older) segment
                    seg.top_cursor = seg.oldest_id
                    reqs.append(self._req(st.asset, seg.oldest_id,
                                          f"naver|{st.asset.ticker}|{st.segments.index(seg)}"))
            if not reqs:
                break
            self._apply(states, self.fetcher.fetch(reqs))

        frames = []
        for st in states.values():
            df = pd.DataFrame(st.rows)
            if df.empty:
                continue
            df = df.drop_duplicates("post_id")
            spans = [(g.oldest_ts, g.newest_ts) for g in st.segments if g.oldest_ts is not None]
            df.attrs["spans"] = spans
            frames.append(df)
            log.info("naver %s: %d posts, %d pages, %d segments", st.asset.ticker, len(df), st.pages,
                     len(spans))
        self.coverage = {st.asset.ticker: [(g.oldest_ts, g.newest_ts) for g in st.segments
                                           if g.oldest_ts is not None] for st in states.values()}
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def _calibrate(self, asset: Asset, n_probes: int = 6):
        """Anchors from round 1 cover a day or two (often a weekend, when the id rate is low),
        so extrapolating them 10 days back lands days off. Probe a few tiny pages spread over
        the window (with a generous rate guess) to get real (id, time) anchors across it."""
        if not self.anchors:
            return
        top_id = max(i for i, _ in self.anchors)
        per_day = 80_000   # deliberately high: overshooting back in time is fine, it just adds anchors
        days = np.linspace(1, self.s.lookback_days + 2, n_probes)
        reqs = [{"key": f"cal|{k}",
                 "url": NAVER_URL.format(code=asset.code, size=5, offset=f"&offset=-{int(top_id - d * per_day)}")}
                for k, d in enumerate(days)]
        for payload in self.fetcher.fetch(reqs).values():
            for r in parse_naver(asset, payload):
                self.anchors.append((r["post_id"], _ts(r).timestamp()))

    def _apply(self, states: dict[str, TickerState], results: dict):
        for key, payload in results.items():
            _, ticker, idx = key.split("|")
            st = states[ticker]
            self._absorb(st, st.segments[int(idx)], payload)


class DaumCrawler:
    def __init__(self, settings: Settings, fetcher, now_utc: pd.Timestamp):
        self.s, self.fetcher = settings, fetcher
        self.size = settings.page_size
        self.start = now_utc - pd.Timedelta(days=settings.lookback_days)

    def _req(self, a: Asset, page: int) -> dict:
        return {"key": f"daum|{a.ticker}|{page}", "url": DAUM_URL.format(code=a.code, page=page, size=self.size),
                "headers": {"Referer": f"https://finance.daum.net/quotes/A{a.code}"}}

    def run(self, assets: list[Asset]) -> pd.DataFrame:
        rows: dict[str, list[dict]] = {a.ticker: [] for a in assets}
        next_page = {a.ticker: 1 for a in assets}
        done: set[str] = set()
        by_t = {a.ticker: a for a in assets}
        batch = {a.ticker: 1 for a in assets}       # pages to request this round
        for _ in range(self.s.max_rounds):
            reqs = [self._req(by_t[t], p) for t in by_t if t not in done
                    for p in range(next_page[t], next_page[t] + batch[t])]
            if not reqs:
                break
            res = self.fetcher.fetch(reqs)
            for t in list(by_t):
                if t in done:
                    continue
                got = []
                for p in range(next_page[t], next_page[t] + batch[t]):
                    payload = res.get(f"daum|{t}|{p}")
                    if payload is not None:
                        got.extend(parse_daum(by_t[t], payload, p, self.size))
                next_page[t] += batch[t]
                if not got:
                    done.add(t)
                    continue
                rows[t].extend(got)
                oldest = min(_ts(r) for r in got)
                newest = max(_ts(r) for r in rows[t])
                if oldest <= self.start or next_page[t] > self.s.pages_per_ticker:
                    done.add(t)
                    continue
                # size the next batch from the observed posting rate
                span = max((newest - oldest).total_seconds(), 3600)
                remaining = (oldest - self.start).total_seconds()
                batch[t] = int(min(max(1, math.ceil(remaining / span * (next_page[t] - 1) * 1.2)),
                                   self.s.pages_per_ticker - next_page[t] + 1, 8))
        df = pd.DataFrame([r for v in rows.values() for r in v])
        if not df.empty:
            df = df.drop_duplicates("post_id")
            df["_ts"] = df.apply(_ts, axis=1)
        self.coverage = {}
        for t in by_t:
            sub = df[df.ticker == t] if not df.empty else df
            self.coverage[t] = [(sub["_ts"].min(), sub["_ts"].max())] if len(sub) else []
        return df


def scrape_korea(settings: Settings, fetcher, now_utc: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    assets = assets_for("KRX")
    frames, coverage = [], {}
    for name, cls in (("naver", NaverSampler), ("daum", DaumCrawler)):
        try:
            runner = cls(settings, fetcher, now_utc)
            df = runner.run(assets)
            frames.append(df)
            coverage[name] = runner.coverage
        except Exception as e:  # one dead source must not kill the pipeline
            log.exception("%s scrape failed: %s", name, e)
    df = pd.concat([f for f in frames if not f.empty], ignore_index=True) if frames else pd.DataFrame()
    if not df.empty:
        df["ts_utc"] = df["_ts"]
        df = df.drop(columns=[c for c in ("_ts", "_rank", "ts_local") if c in df.columns])
    return df, coverage
