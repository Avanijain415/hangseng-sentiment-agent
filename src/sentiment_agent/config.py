"""Central configuration: assets, sources, Apify actor IDs and pipeline knobs."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
PRED_DIR = DATA_DIR / "predictions"
REPORT_DIR = ROOT / "reports"


@dataclass(frozen=True)
class Asset:
    ticker: str            # Yahoo Finance symbol, used as the canonical id
    code: str              # exchange-local code (Naver/Daum/HKEX)
    name: str
    exchange: str          # "HKEX" | "KRX"
    aliases: tuple[str, ...]          # terms that must appear for a post to count as a mention
    search_terms: tuple[str, ...] = ()  # keyword / cashtag queries sent to the social actors


@dataclass(frozen=True)
class Exchange:
    name: str
    index: str             # Yahoo symbol of the benchmark index
    tz: str
    close_utc: str         # official close in UTC, "HH:MM" (posts after it roll to the next bar)
    currency: str
    sources: tuple[str, ...]


EXCHANGES: dict[str, Exchange] = {
    # HKEX closes 16:00 HKT (+10 min closing auction) = 08:10 UTC
    "HKEX": Exchange("HKEX", "^HSI", "Asia/Hong_Kong", "08:10", "HKD", ("lihkg", "telegram")),
    # KRX closes 15:30 KST = 06:30 UTC
    "KRX": Exchange("KRX", "^KS11", "Asia/Seoul", "06:30", "KRW", ("naver", "daum")),
}

ASSETS: list[Asset] = [
    # ---- Hong Kong (Hang Seng constituents) ----
    Asset("0700.HK", "00700", "Tencent", "HKEX",
          ("騰訊", "腾讯", "tencent", "00700", "0700", "700.hk", "鵝廠", "企鵝"),
          ("騰訊", "Tencent 0700", "$0700.HK")),
    Asset("9988.HK", "09988", "Alibaba", "HKEX",
          ("阿里", "alibaba", "09988", "9988", "baba"),
          ("阿里巴巴", "Alibaba 9988", "$9988.HK")),
    Asset("3690.HK", "03690", "Meituan", "HKEX",
          ("美團", "美团", "meituan", "03690", "3690"),
          ("美團", "Meituan 3690", "$3690.HK")),
    Asset("1810.HK", "01810", "Xiaomi", "HKEX",
          ("小米", "xiaomi", "01810", "1810"),
          ("小米 股", "Xiaomi 1810", "$1810.HK")),
    Asset("0005.HK", "00005", "HSBC Holdings", "HKEX",
          ("匯豐", "滙豐", "汇丰", "hsbc", "00005", "0005"),
          ("匯豐", "HSBC 0005", "$0005.HK")),
    # ---- Korea (KOSPI) ----
    Asset("005930.KS", "005930", "Samsung Electronics", "KRX", ("삼성전자", "삼전", "samsung", "005930")),
    Asset("000660.KS", "000660", "SK hynix", "KRX", ("하이닉스", "하닉", "hynix", "000660")),
    Asset("035420.KS", "035420", "NAVER", "KRX", ("네이버", "naver", "035420")),
    Asset("035720.KS", "035720", "Kakao", "KRX", ("카카오", "kakao", "035720")),
    Asset("005380.KS", "005380", "Hyundai Motor", "KRX", ("현대차", "현대자동차", "hyundai", "005380")),
]


def assets_for(exchange: str) -> list[Asset]:
    return [a for a in ASSETS if a.exchange == exchange]


# ---------------------------------------------------------------------------
# Apify actors (IDs are public; anyone with an Apify token can rerun them)
# ---------------------------------------------------------------------------
ACTOR_CHEERIO = "apify/cheerio-scraper"                              # official; Naver + Daum JSON boards
ACTOR_LIHKG = "claude_code_reviewer/lihkg-scraper-en"               # LIHKG keyword search (store actor)
ACTOR_TELEGRAM = "lofomachines/telegram-keyword-search-scraper"     # Telegram public-channel keyword search


@dataclass
class Settings:
    apify_token: str | None = field(default_factory=lambda: os.getenv("APIFY_TOKEN") or None)
    exa_api_key: str | None = field(default_factory=lambda: os.getenv("EXA_API_KEY") or None)
    anthropic_enabled: bool = field(default_factory=lambda: os.getenv("USE_CLAUDE", "0") == "1")
    claude_model: str = field(default_factory=lambda: os.getenv("CLAUDE_MODEL", "claude-opus-5-5"))

    lookback_days: int = int(os.getenv("LOOKBACK_DAYS", "10"))
    # "apify" (default when APIFY_TOKEN is set) or "direct" (plain HTTP, Naver/Daum only - for local dev)
    fetch_mode: str = field(default_factory=lambda: os.getenv("FETCH_MODE", ""))

    # Naver/Daum sampling budget
    page_size: int = 100
    pages_per_ticker: int = int(os.getenv("PAGES_PER_TICKER", "24"))
    max_rounds: int = int(os.getenv("MAX_ROUNDS", "4"))

    # Store-actor limits (also bound cost, these actors are pay-per-result)
    lihkg_max_items: int = int(os.getenv("LIHKG_MAX_ITEMS", "60"))
    telegram_max_items: int = int(os.getenv("TELEGRAM_MAX_ITEMS", "60"))
    max_charge_usd: float = float(os.getenv("APIFY_MAX_CHARGE_USD", "1.0"))

    exa_results: int = int(os.getenv("EXA_RESULTS", "8"))

    def resolved_fetch_mode(self) -> str:
        if self.fetch_mode:
            return self.fetch_mode
        return "apify" if self.apify_token else "direct"
