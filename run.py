"""CLI.

    python run.py              # scrape + analyse + report (default)
    python run.py --reuse RUN  # re-analyse a previous run's raw data without re-scraping (no API cost)
    python run.py check        # score saved n+1 forecasts against the actual next close
"""
from __future__ import annotations

import argparse
import logging
import pickle
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

from sentiment_agent import config as C  # noqa: E402
from sentiment_agent.pipeline import analyse, check_forecasts, scrape  # noqa: E402
from sentiment_agent.report import render  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="HK/KR social-sentiment n+1 price agent")
    ap.add_argument("command", nargs="?", default="run", choices=["run", "check"])
    ap.add_argument("--reuse", help="run id under data/raw/ to re-analyse without scraping")
    ap.add_argument("--mode", choices=["apify", "direct"], help="override FETCH_MODE")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "urllib3", "yfinance", "peewee"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.command == "check":
        df = check_forecasts()
        if df.empty:
            print("No saved forecasts yet - run the pipeline first.")
            return
        scored = df[df["status"] == "scored"]
        print(df.to_string(index=False, max_colwidth=14))
        if len(scored):
            print(f"\nScored {len(scored)}: model MAE {scored['abs_err_%'].mean():.2f}% vs random walk "
                  f"{scored['rw_abs_err_%'].mean():.2f}% | direction hit {scored['direction_hit'].mean():.0%} "
                  f"| inside ±1σ band {scored['in_band'].mean():.0%}")
        print(f"\nSaved to {C.PRED_DIR / 'scorecard.csv'}")
        return

    settings = C.Settings()
    if args.mode:
        settings.fetch_mode = args.mode
    if args.reuse:
        run_dir = C.RAW_DIR / args.reuse
        with open(run_dir / "raw.pkl", "rb") as fh:
            raw = pickle.load(fh)
    else:
        now = pd.Timestamp.now(tz="UTC").floor("s")
        run_dir = C.RAW_DIR / now.strftime("%Y%m%dT%H%M%SZ")
        run_dir.mkdir(parents=True, exist_ok=True)
        raw = scrape(settings, run_dir, now)
    result = analyse(settings, raw, run_dir)
    path = render(result, run_dir.name)
    print(f"\nReport:  {path}\nOutputs: {run_dir}")


if __name__ == "__main__":
    main()
