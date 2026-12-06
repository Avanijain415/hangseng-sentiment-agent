# HK & KR Social-Sentiment → n+1 Price Agent

A Python pipeline that scrapes retail-investor chatter for **5 Hang Seng (HKEX)** and **5 KOSPI (KRX)** stocks
over the last 10 days, adds Exa news, scores sentiment (including trader slang), aligns everything to
price bars in UTC, and predicts each stock's **next-session close (n+1)**. Every prediction is
validated out of sample with a walk-forward test. Results are written to a visual HTML report.

| Exchange | Assets | Social sources (2 per exchange) | News |
|---|---|---|---|
| HKEX | Tencent 0700, Alibaba 9988, Meituan 3690, Xiaomi 1810, HSBC 0005 | **LIHKG**, **Telegram** | Exa |
| KRX | Samsung 005930, SK hynix 000660, Hyundai 005380, NAVER 035420, Kakao 035720 | **Naver 종목토론실**, **Daum 토론** | Exa |

## Quick start

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
cp .env.example .env                                # add APIFY_TOKEN and EXA_API_KEY
python run.py                                       # scrape -> analyse -> reports/latest.html
python run.py check                                 # after the next close: score saved n+1 forecasts
python run.py --reuse <run_id>                      # re-analyse a saved run, no API calls
```

Without keys, `python run.py --mode direct` still runs. It fetches Naver and Daum directly over plain HTTP,
skips LIHKG and Telegram, and uses Google News RSS for news in place of Exa. The report flags every missing or
substituted source.

```bash
pytest -q tests        # 17 offline tests: parsers, UTC alignment, no look-ahead, slang lexicon
```

## Apify actors used

| Source | Actor ID | How |
|---|---|---|
| Naver, Daum | [`apify/cheerio-scraper`](https://apify.com/apify/cheerio-scraper) (official) | The pipeline sends batches of the boards' JSON endpoints as `startUrls`, and a tiny `pageFunction` returns the body. Uses Apify proxy. |
| LIHKG | [`claude_code_reviewer/lihkg-scraper-en`](https://apify.com/claude_code_reviewer/lihkg-scraper-en) | Runs in `search` mode with the Chinese name per stock and `dateFrom: 10d`. |
| Telegram | [`lofomachines/telegram-keyword-search-scraper`](https://apify.com/lofomachines/telegram-keyword-search-scraper) | Runs in `keyword` mode (name, `Name code`, `$CODE.HK` cashtag) over public channels. Channel subscriber counts serve as author follower counts. |

LIHKG and Futu sit behind anti-bot JavaScript challenges, so they go through Apify's hosted actors.
The pay-per-result actors run with `max_total_charge_usd` (default $1 per run) and item caps.
Every run ID is written to `data/raw/<run>/apify_runs.json`.

## How it works

```
sources/korea.py     Naver + Daum (time-stratified sampling, below)
sources/hongkong.py  LIHKG + Telegram (Apify Store actors)
market.py            yfinance prices, Exa news, support/resistance
sentiment.py         slang lexicon (KO / Cantonese / EN), optional Claude scorer, crowd price levels
features.py          UTC bar alignment, daily panel, abnormal-sentiment features
model.py             technical Ridge + sentiment overlay, walk-forward validation, n+1 forecast
signals.py           per-ticker card: direction, position, stops and targets
report.py            HTML report (Plotly, light and dark)
```

**1. Ingestion and sampling.** Posting volume varies about 100× between tickers. Samsung gets roughly 100 Naver
posts every 30 minutes during the session, while Kakao gets about 100 every two days. Taking the newest N pages
would give Samsung half a day and Kakao ten. Naver post IDs are one global sequence, so every fetched page is an
(id, time) anchor. The sampler probes a few tiny pages across the window to calibrate, interpolates the ID for
each target time, jumps there with `offset=-id`, and then grows those segments backwards. As a result, every day
in the window is sampled. Daily **mention counts** are exact where a board was fully crawled (Daum) and
rate-estimated elsewhere (posts ÷ covered seconds × interval).

**2. Fields extracted.** Each post has a UTC timestamp, text, likes and dislikes, views, replies, author,
follower count (from Telegram channel subscribers), and Naver's **brokerage-verified holder** flag. The holder
flag is a direct read on crowd positioning.

**3. UTC alignment.** A post counts toward the first session whose close (HKEX 08:10 UTC, KRX 06:30 UTC) is at or
after its timestamp. So a post written after Tuesday's close lands in Wednesday's bar, which rules out look-ahead.
Posts after the latest close appear as *since last close* sentiment.

**4. Sentiment.** By default the pipeline uses a retail-slang lexicon with negation handling. Examples include
떡상/떡락 (moon/crash), 물렸다 (bag-holding), 한강 (catastrophic loss), 坐艇 (stuck in a losing trade),
上車/落車 (get on/off), and 割韭菜 (retail getting fleeced). Post weights grow with likes, replies, views and
follower count. Set `USE_CLAUDE=1` to score the most-engaged posts with Claude through structured outputs; the
lexicon stays as the fallback. Social and news are blended 70/30.

**5. Per-ticker output.** Each ticker gets its price, sentiment, direction and trend, and a "since last close"
reading. It also gets a **position**: LONG or SHORT only when the model and the crowd agree and the edge clears
0.25σ, with stops and targets set from S/R. **Support and resistance** combine clustered swing pivots with floor
pivots. There are also **crowd price magnets**, the round numbers the board keeps quoting.

**6. Model and validation.**
- *Technical base*: a pooled Ridge per exchange, trained on 2 years of bars (momentum, volatility, RSI, MA gap,
  index return) to predict the next-session return.
- *Sentiment overlay*: a heavily regularised Ridge with **no intercept**, fitted on the technical model's
  residuals using **abnormal** sentiment (each ticker relative to its own expanding baseline), sentiment change,
  bull share, mention z-score and news.
- *Walk-forward*: to predict session *d*, both stages are fitted only on rows whose outcome was known before *d*.
  Results are compared with a random walk and with the technical model alone (MAE, RMSE, direction hit rate).
- `python run.py check` scores the saved live forecasts once the next session closes, building a real track
  record in `data/predictions/scorecard.csv`.

## Results so far (6 Dec 2026, direct mode: Naver + Daum only, no keys)

Two independent scrapes of the same window (the Naver sampler lands on different pages each time):

| KRX, walk-forward, n = 20 per run | Run 1 MAE | Run 1 hit | Run 2 MAE | Run 2 hit |
|---|---|---|---|---|
| Random walk | 2.49% | – | 2.49% | – |
| Technical only | 2.56% | 45% | 2.56% | 45% |
| Technical + sentiment | **2.00%** | **70%** | **2.38%** | **55%** |

In both runs, sentiment beat the random walk and the technical model. The size of the gain depends on which posts
were sampled. Twenty out-of-sample points are **indicative, not statistically significant**. `python run.py check`
keeps scoring the model on new sessions. The HKEX numbers in `reports/latest.html` come from the technical model
alone, because LIHKG and Telegram need an Apify token.

## Known limitations

- Daum is quiet for some names (NAVER and Kakao get only a few posts a week), so Naver carries most of the KRX signal.
- Store actors can change their output fields. The normalisers accept several field names, and raw items
  are saved for inspection.
- Lexicon sentiment misses sarcasm, which the Claude scorer handles. Neither engine is investment advice.
