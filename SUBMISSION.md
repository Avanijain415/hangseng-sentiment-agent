# Submission email (draft)

**To:** gilad@crowdwisdomtrading.com
**Subject:** AI Agents Developer Intern – HengSeng Sentiment Agent submission

Hi Gilad,

Thank you for the assignment. Here is my submission for the sentiment price prediction agent.

**Repository:** https://github.com/Avanijain415/hangseng-sentiment-agent

**What it does**
- Scrapes 10 days of retail posts for 5 HKEX stocks (LIHKG + Telegram) and 5 KRX stocks
  (Naver 종목토론실 + Daum), plus news from Exa.
- Extracts UTC timestamps, text, likes, views, replies and follower counts, and aligns every post to the
  correct price bar with no look-ahead.
- For each ticker it extracts the price, sentiment and direction, a suggested position with stop and target,
  support and resistance levels, and "crowd price magnets".
- Produces a visual HTML report ranked by mentions and sentiment for each exchange (`reports/latest.html`).
- Predicts the n+1 close with walk-forward out-of-sample validation against a random walk.
  `python run.py check` scores the live forecasts after each close.

**Apify actors used**
| Source | Actor ID |
|---|---|
| Naver, Daum | `apify/cheerio-scraper` |
| LIHKG | `claude_code_reviewer/lihkg-scraper-en` |
| Telegram | `lofomachines/telegram-keyword-search-scraper` |

**Tokens:** the pipeline reads `APIFY_TOKEN` and `EXA_API_KEY` from `.env` (template in `.env.example`).
Please run it with your own keys. Without keys it still runs end to end on the Korean boards, with Google News
RSS standing in for Exa.

**Run**
```
pip install -r requirements.txt
cp .env.example .env   # add APIFY_TOKEN, EXA_API_KEY
python run.py
```

Best regards,
Avani
