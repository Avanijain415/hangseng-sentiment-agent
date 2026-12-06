"""Self-contained HTML report (Plotly via CDN). Light and dark themes."""
from __future__ import annotations

import html
import json
import math

import numpy as np
import pandas as pd

from .config import REPORT_DIR

CSS = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--page:#f9f9f9;--text-primary:#191919;--text-secondary:#666666;
--grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,.10);
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;
--bull:#2370cd;--bear:#dc3c3d;--neutral:#9c9c9c;--good:#006c10}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--surface-1:#191919;--page:#0b0b0b;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;
--border:rgba(255,255,255,.10);--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;
--bull:#519ced;--bear:#eb6263;--neutral:#777;--good:#53c556}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--page:#0b0b0b;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--s1:#338ced;--s2:#e76624;
--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--bull:#519ced;--bear:#eb6263;--neutral:#777;--good:#53c556}
body{margin:0}
.viz-root{background:var(--page);color:var(--text-primary);font:14px/1.45 system-ui,-apple-system,"Segoe UI",
"Noto Sans KR","Noto Sans TC",sans-serif;padding:28px clamp(12px,3vw,40px);min-height:100vh}
h1{font-size:24px;margin:0 0 4px} h2{font-size:19px;margin:36px 0 10px} h3{font-size:15px;margin:0 0 8px}
.sub{color:var(--text-secondary)} a{color:var(--s1)}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:16px;margin:12px 0}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:12px}
.grid3{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:7px 8px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}
th{color:var(--text-secondary);font-weight:600;font-size:12px}
td:first-child,th:first-child,td.l,th.l{text-align:left}
.tag{display:inline-block;padding:1px 8px;border-radius:999px;font-size:12px;font-weight:600;border:1px solid}
.Bullish{color:var(--bull);border-color:var(--bull)} .Bearish{color:var(--bear);border-color:var(--bear)}
.Neutral{color:var(--text-secondary);border-color:var(--neutral)}
.LONG{color:var(--bull);border-color:var(--bull)} .SHORT{color:var(--bear);border-color:var(--bear)}
.FLAT{color:var(--text-secondary);border-color:var(--neutral)}
.bar{display:inline-block;height:8px;border-radius:4px;vertical-align:middle}
.kv{display:grid;grid-template-columns:auto 1fr;gap:2px 12px;font-size:13px}
.kv span:nth-child(odd){color:var(--text-secondary)}
.post{font-size:12.5px;border-left:2px solid var(--grid);padding:2px 8px;margin:6px 0;color:var(--text-primary)}
.note{font-size:12.5px;color:var(--text-secondary)}
.warn{border-left:3px solid #fbb315;padding:6px 10px;background:var(--surface-1);font-size:13px;margin:8px 0}
.toggle{float:right;font-size:12px;background:var(--surface-1);color:var(--text-primary);border:1px solid var(--border);
border-radius:6px;padding:4px 10px;cursor:pointer}
.chart{height:300px}
"""

JS = r"""
const css = n => getComputedStyle(document.querySelector('.viz-root')).getPropertyValue(n).trim();
function layout(extra){return Object.assign({margin:{l:110,r:20,t:10,b:40},paper_bgcolor:'rgba(0,0,0,0)',
 plot_bgcolor:'rgba(0,0,0,0)',font:{color:css('--text-secondary'),size:12},
 xaxis:{gridcolor:css('--grid'),zerolinecolor:css('--axis'),linecolor:css('--axis')},
 yaxis:{gridcolor:css('--grid'),zerolinecolor:css('--axis'),linecolor:css('--axis'),automargin:true},
 hoverlabel:{bgcolor:css('--surface-1'),font:{color:css('--text-primary')}},showlegend:false},extra||{})}
const cfg={displayModeBar:false,responsive:true};
function draw(){
 for (const [ex,d] of Object.entries(DATA)){
  if (!d.empty){
  // mentions, sorted
  Plotly.react('m_'+ex,[{type:'bar',orientation:'h',y:d.m.names,x:d.m.vals,marker:{color:css('--s1')},
   text:d.m.vals.map(v=>v.toLocaleString(undefined,{maximumFractionDigits:0})),textposition:'outside',
   cliponaxis:false,hovertemplate:'%{y}<br>est. mentions %{x:,.0f}<extra></extra>'}],
   layout({xaxis:{title:'Estimated mentions (10 days)',gridcolor:css('--grid')},bargap:0.35}),cfg);
  // sentiment, diverging
  Plotly.react('s_'+ex,[{type:'bar',orientation:'h',y:d.s.names,x:d.s.vals,
   marker:{color:d.s.vals.map(v=>v>0.05?css('--bull'):(v<-0.05?css('--bear'):css('--neutral')))},
   text:d.s.vals.map(v=>(v>0.05?'▲ ':v<-0.05?'▼ ':'● ')+v.toFixed(2)),textposition:'outside',cliponaxis:false,
   hovertemplate:'%{y}<br>net sentiment %{x:.3f}<extra></extra>'}],
   layout({xaxis:{title:'Net sentiment (−1 bearish … +1 bullish)',range:d.s.range,gridcolor:css('--grid'),
   zerolinecolor:css('--axis'),zerolinewidth:2},bargap:0.35}),cfg);
  // daily sentiment lines
  const cols=['--s1','--s2','--s3','--s4','--s5'];
  Plotly.react('d_'+ex,d.daily.map((t,i)=>({type:'scatter',mode:'lines+markers',name:t.name,x:t.x,y:t.y,
   line:{width:2,color:css(cols[i%5])},marker:{size:8,color:css(cols[i%5]),line:{width:2,color:css('--surface-1')}},
   hovertemplate:t.name+' · %{x}<br>sentiment %{y:.3f}<extra></extra>'})),
   layout({margin:{l:50,r:20,t:10,b:40},showlegend:true,legend:{orientation:'h',y:1.12},hovermode:'x unified',
   yaxis:{title:'Weighted sentiment',gridcolor:css('--grid'),zerolinecolor:css('--axis')}}),cfg);
  }
  // out-of-sample predicted vs actual
  if (d.oos.x.length){
   const lim=Math.max(...d.oos.x.map(Math.abs),...d.oos.y.map(Math.abs))*1.1;
   Plotly.react('o_'+ex,[{type:'scatter',mode:'lines',x:[-lim,lim],y:[-lim,lim],line:{color:css('--axis'),dash:'dot',width:1},hoverinfo:'skip'},
    {type:'scatter',mode:'markers',x:d.oos.x,y:d.oos.y,text:d.oos.t,marker:{size:9,color:css('--s1'),
    line:{width:2,color:css('--surface-1')}},hovertemplate:'%{text}<br>predicted %{x:.2%}<br>actual %{y:.2%}<extra></extra>'}],
    layout({margin:{l:60,r:20,t:10,b:45},xaxis:{title:'Predicted next-day return',tickformat:'.1%',gridcolor:css('--grid'),zerolinecolor:css('--axis')},
    yaxis:{title:'Actual',tickformat:'.1%',gridcolor:css('--grid'),zerolinecolor:css('--axis')}}),cfg);
  }
 }
}
document.addEventListener('DOMContentLoaded',draw);
matchMedia('(prefers-color-scheme: dark)').addEventListener('change',draw);
function toggleTheme(){const r=document.documentElement;const dark=r.dataset.theme?r.dataset.theme==='dark':
 matchMedia('(prefers-color-scheme: dark)').matches;r.dataset.theme=dark?'light':'dark';draw();}
"""


def _e(x) -> str:
    return html.escape(str(x)) if x is not None else ""


def _num(x, d=2, pct=False) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "–"
    if pct:
        return f"{x * 100:+.{d}f}%"
    return f"{x:,.{d}f}"


def _px(x, cur) -> str:
    return _num(x, 0 if cur == "KRW" else 2)


def _sent_cell(v) -> str:
    if v is None or pd.isna(v):
        return "<td>–</td>"
    w = int(min(abs(v), 1) * 40)
    color = "var(--bull)" if v > 0.05 else "var(--bear)" if v < -0.05 else "var(--neutral)"
    return f'<td>{v:+.2f} <span class="bar" style="width:{max(w, 2)}px;background:{color}"></span></td>'


def _ranking_table(cards: pd.DataFrame, cur: str) -> str:
    head = ("<tr><th class=l>Ticker</th><th class=l>Name</th><th>Est. mentions</th><th>Posts</th><th>Sentiment</th>"
            "<th>Direction</th><th>Bull share</th><th>Holders</th><th>Last ({c})</th><th>1d</th><th>n+1 forecast</th>"
            "<th>±1σ range</th><th>Support</th><th>Resistance</th><th>Position</th></tr>").format(c=cur)
    body = []
    for r in cards.itertuples():
        body.append(
            f"<tr><td><b>{_e(r.ticker)}</b></td><td class=l>{_e(r.name)}</td><td>{_num(r.mentions_est, 0)}</td>"
            f"<td>{r.posts_scraped:,}</td>{_sent_cell(r.sentiment)}"
            f"<td><span class='tag {r.direction}'>{'▲' if r.direction == 'Bullish' else '▼' if r.direction == 'Bearish' else '●'} {r.direction}</span></td>"
            f"<td>{_num(r.bull_share * 100 if not pd.isna(r.bull_share) else np.nan, 0)}{'%' if not pd.isna(r.bull_share) else ''}</td>"
            f"<td>{_num(r.holder_share * 100 if not pd.isna(r.holder_share) else np.nan, 0)}{'%' if not pd.isna(r.holder_share) else ''}</td>"
            f"<td>{_px(r.price, cur)}</td><td>{_num(r.chg_1d, 1, pct=True)}</td>"
            f"<td><b>{_px(r.pred_close, cur)}</b> <span class=note>({_num(r.pred_ret, 2, pct=True)})</span></td>"
            f"<td>{_px(r.pred_lo, cur)} – {_px(r.pred_hi, cur)}</td>"
            f"<td>{_px(r.support, cur)}</td><td>{_px(r.resistance, cur)}</td>"
            f"<td><span class='tag {r.position}'>{r.position}</span></td></tr>")
    return f"<table>{head}{''.join(body)}</table>"


def _ticker_card(r, cur: str) -> str:
    pos = (f"{r.position} · stop {_px(r.stop, cur)} · target {_px(r.target, cur)} · R:R {_num(r.rr, 1)}"
           if r.position != "FLAT" else "FLAT: model and crowd disagree, or the edge is below noise")
    crowd = ", ".join(_px(x, cur) for x in r.crowd_levels) or "–"
    posts = "".join(f"<div class=post>[{_e(p['source'])} {p['sent']:+.2f}] {_e(p['text'])}</div>"
                    for p in r.top_posts) or "<div class=note>No social posts in window.</div>"
    news = "".join(f"<div class=post>[{_e(n.get('provider', 'exa'))} {n['sent']:+.2f}] <a href='{_e(n['url'])}' target=_blank rel=noopener>"
                   f"{_e(n['title'])}</a></div>" for n in r.news) or "<div class=note>No news found in the window.</div>"
    return f"""<div class=card><h3>{_e(r.ticker)} · {_e(r.name)}
      <span class='tag {r.direction}' style='float:right'>{r.direction}</span></h3>
      <div class=kv>
        <span>Price</span><span>{_px(r.price, cur)} {cur} (bar {r.last_bar}, {_num(r.chg_1d, 2, pct=True)})</span>
        <span>n+1 forecast</span><span><b>{_px(r.pred_close, cur)}</b> ({_num(r.pred_ret, 2, pct=True)};
          technical only {_num(r.pred_tech_ret, 2, pct=True)})</span>
        <span>Sentiment</span><span>social {_num(r.social_sent)} · news {_num(r.news_sent)} · blended {_num(r.sentiment)}
          · trend {_num(r.sent_trend, 2)}</span>
        <span>Since last close</span><span>{_num(r.live_sent)} ({r.live_posts:,} posts after the {r.last_bar} close)</span>
        <span>Support / Resistance</span><span>{_px(r.support, cur)} / {_px(r.resistance, cur)} (pivot {_px(r.pivot, cur)})</span>
        <span>Crowd price magnets</span><span>{crowd}</span>
        <span>Position</span><span>{pos}</span>
        <span>Sources</span><span>{_e(r.sources) or '–'} ({r.posts_scraped:,} posts)</span>
      </div>
      <h3 style="margin-top:12px">Most influential posts</h3>{posts}
      <h3 style="margin-top:12px">News (Exa; Google News RSS when no key)</h3>{news}</div>"""


def render(result: dict, run_id: str) -> str:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    data, sections = {}, []
    for ex, d in result["exchanges"].items():
        cards, cur = d["cards"], d["currency"]
        m = cards.sort_values("mentions_est")
        s = cards.sort_values("sentiment")
        smax = max(0.3, float(np.nanmax(np.abs(cards["sentiment"].fillna(0)))) * 1.35)
        daily = []
        for t in cards["ticker"]:
            g = d["daily"][(d["daily"]["ticker"] == t) & d["daily"]["has_social"]].sort_values("date")
            if len(g):
                daily.append({"name": t, "x": g["date"].dt.strftime("%Y-%m-%d").tolist(),
                              "y": [round(v, 4) for v in g["sent_w"]]})
        oos = d["oos"]
        empty = not d["posts_by_source"]
        no_data = "<div class=note style='padding:40px 0;text-align:center'>No social posts for this exchange in this run.</div>"
        data[ex] = {
            "empty": empty,
            "m": {"names": m["ticker"].tolist(), "vals": [round(float(v), 1) for v in m["mentions_est"]]},
            "s": {"names": s["ticker"].tolist(), "vals": [round(float(v), 4) for v in s["sentiment"].fillna(0)],
                  "range": [-smax, smax]},
            "daily": daily,
            "oos": {"x": oos["pred_sent"].round(5).tolist() if len(oos) else [],
                    "y": oos["target"].round(5).tolist() if len(oos) else [],
                    "t": (oos["ticker"] + " " + oos["date"].dt.strftime("%m-%d")).tolist() if len(oos) else []},
        }
        met = d["metrics"]
        met_html = ("<table><tr><th class=l>Model</th><th>n</th><th>MAE</th><th>RMSE</th><th>Direction hit</th></tr>" +
                    "".join(f"<tr><td>{_e(r.model)}</td><td>{r.n}</td><td>{r._3:.2f}%</td><td>{r._4:.2f}%</td>"
                            f"<td>{'–' if pd.isna(r.hit_rate) else f'{r.hit_rate:.0%}'}</td></tr>"
                            for r in met.itertuples()) + "</table>") if len(met) else \
            "<div class=note>Not enough sessions with social data for walk-forward validation yet.</div>"
        srcs = ", ".join(f"{k}: {v:,}" for k, v in d["posts_by_source"].items()) or "none"
        warn = ""
        missing = [x for x in d["sources"] if x not in d["posts_by_source"]]
        if missing:
            warn = (f"<div class=warn>No posts from <b>{', '.join(missing)}</b> this run"
                    + (" (needs APIFY_TOKEN: these sites are scraped with Apify's hosted browsers)."
                       if result["fetch_mode"] != "apify" else " (check the Apify run log).")
                    + " Rankings and forecasts for affected tickers rely on the remaining sources.</div>")
        sections.append(f"""
<h2>{ex} <span class=sub style="font-size:14px;font-weight:400">· sources: {', '.join(d['sources'])} · posts {srcs}</span></h2>
{warn}
<div class=card><h3>Ranking: social mentions → sentiment → direction</h3>{_ranking_table(cards, cur)}
<div class=note style="margin-top:6px">Est. mentions = scraped posts scaled by the posting rate where the board was
sampled rather than fully crawled. Holders = share of Naver posts from brokerage-verified holders (KRX only).</div></div>
<div class=grid2>
 <div class=card><h3>Social mentions, last {result['lookback']} days</h3><div id="m_{ex}" class=chart>{no_data if empty else ''}</div></div>
 <div class=card><h3>Net sentiment (social 70% + news 30%)</h3><div id="s_{ex}" class=chart>{no_data if empty else ''}</div></div>
</div>
<div class=grid2>
 <div class=card><h3>Daily engagement-weighted sentiment, per session</h3><div id="d_{ex}" class=chart>{no_data if empty else ''}</div></div>
 <div class=card><h3>Walk-forward check: predicted vs actual next-day return</h3>
  <div id="o_{ex}" class=chart>{'' if len(oos) else '<div class=note>No out-of-sample points yet.</div>'}</div></div>
</div>
<div class=card><h3>Out-of-sample accuracy (walk-forward, each prediction fit only on data before it)</h3>{met_html}
<div class=note style="margin-top:6px">Random walk = tomorrow's close equals today's. With ~5 test sessions per ticker
these numbers are indicative, not statistically significant; `python run.py check` grows the live track record.</div></div>
<div class=grid3>{''.join(_ticker_card(r, cur) for r in cards.itertuples())}</div>""")

    now = result["now"]
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>HK &amp; KR Social Sentiment Report</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script><style>{CSS}</style></head>
<body><div class="viz-root"><button class=toggle onclick="toggleTheme()">Light / dark</button>
<h1>Social Sentiment → n+1 Price Report</h1>
<div class=sub>Run {run_id} · window {result['window_start']:%Y-%m-%d %H:%M} → {now:%Y-%m-%d %H:%M} UTC ·
scraping: {result['fetch_mode']} · sentiment engine: {result['engine']} · not investment advice</div>
{''.join(sections)}
<div class="card note">Method: posts are aligned to price bars by UTC timestamp. A post counts toward the first session whose close
(HKEX 08:10 UTC, KRX 06:30 UTC) is at or after it. The n+1 model is a technical Ridge fitted on 2 years of bars plus
a heavily regularised sentiment overlay fitted on the residuals inside the scrape window. Positions need the model
and the crowd to agree and the edge to clear 0.25σ. Stops and targets come from swing-pivot support and resistance.</div>
</div><script>const DATA={json.dumps(data, ensure_ascii=False)};{JS}</script></body></html>"""
    path = REPORT_DIR / f"report_{run_id}.html"
    path.write_text(page, encoding="utf-8")
    (REPORT_DIR / "latest.html").write_text(page, encoding="utf-8")
    return str(path)
