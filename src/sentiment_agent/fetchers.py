"""Batch JSON fetchers.

All Korean board scraping is expressed as *batches of URLs*: the sampler in
`sources/korea.py` decides which pages it needs, and a fetcher returns their
JSON bodies. Two interchangeable backends:

* ApifyCheerioFetcher - runs the official `apify/cheerio-scraper` actor with the
  batch as startUrls (Apify proxy, retries, cloud egress). This is the default.
* DirectFetcher       - plain `requests`, polite rate limit. For local development
  without an Apify token. Same URLs, same parsing.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import timedelta
from decimal import Decimal
from typing import Any

import requests

from .config import ACTOR_CHEERIO, Settings

log = logging.getLogger(__name__)

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/130.0 Safari/537.36")

# Runs inside Apify's cheerio-scraper. It only returns the JSON body; all parsing is in Python.
PAGE_FUNCTION = r"""
async function pageFunction(context) {
    const { request, body, json } = context;
    let data = json;
    if (!data) {
        const txt = Buffer.isBuffer(body) ? body.toString('utf8') : String(body);
        try { data = JSON.parse(txt); } catch (e) { data = { _parseError: String(e), _raw: txt.slice(0, 500) }; }
    }
    return { url: request.url, key: request.userData.key, data };
}
"""


class FetchError(RuntimeError):
    pass


class DirectFetcher:
    name = "direct"

    def __init__(self, delay_s: float = 0.6):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": UA, "Accept": "application/json"})
        self.delay_s = delay_s

    def fetch(self, reqs: list[dict]) -> dict[str, Any]:
        """reqs: [{key, url, headers?}] -> {key: json}"""
        out: dict[str, Any] = {}
        for r in reqs:
            for attempt in range(3):
                try:
                    resp = self.s.get(r["url"], headers=r.get("headers"), timeout=20)
                    resp.raise_for_status()
                    out[r["key"]] = resp.json()
                    break
                except (requests.RequestException, ValueError) as e:
                    log.warning("direct fetch failed (%s/3) %s: %s", attempt + 1, r["url"], e)
                    time.sleep(1.5 * (attempt + 1))
            time.sleep(self.delay_s)
        return out


class ApifyCheerioFetcher:
    name = "apify"

    def __init__(self, settings: Settings):
        from apify_client import ApifyClient

        if not settings.apify_token:
            raise FetchError("APIFY_TOKEN is not set")
        self.client = ApifyClient(settings.apify_token)
        self.runs: list[dict] = []   # run ids, for reproducibility / the README

    def fetch(self, reqs: list[dict]) -> dict[str, Any]:
        if not reqs:
            return {}
        run_input = {
            "startUrls": [
                {"url": r["url"], "headers": r.get("headers", {}), "userData": {"key": r["key"]},
                 "uniqueKey": r["key"]}
                for r in reqs
            ],
            "pageFunction": PAGE_FUNCTION,
            "additionalMimeTypes": ["application/json", "text/plain"],
            "proxyConfiguration": {"useApifyProxy": True},
            "maxConcurrency": 10,
            "maxRequestRetries": 3,
            "ignoreSslErrors": False,
        }
        run = self.client.actor(ACTOR_CHEERIO).call(
            run_input=run_input, memory_mbytes=1024, run_timeout=timedelta(minutes=10), logger=None
        )
        run_id, ds_id, status = _run_fields(run)
        self.runs.append({"actor": ACTOR_CHEERIO, "run_id": run_id, "status": status, "requests": len(reqs)})
        if not ds_id:
            raise FetchError(f"cheerio-scraper run {run_id} returned no dataset (status={status})")
        out = {}
        for item in self.client.dataset(ds_id).iterate_items():
            if item.get("key") and isinstance(item.get("data"), (dict, list)):
                out[item["key"]] = item["data"]
        log.info("apify cheerio run %s: %d/%d pages", run_id, len(out), len(reqs))
        return out


def _run_fields(run: Any) -> tuple[str | None, str | None, str | None]:
    """apify-client v3 returns a pydantic Run model; older versions return a dict."""
    if run is None:
        return None, None, None
    if isinstance(run, dict):
        return run.get("id"), run.get("defaultDatasetId"), run.get("status")
    return (getattr(run, "id", None), getattr(run, "default_dataset_id", None),
            str(getattr(run, "status", "")))


def make_fetcher(settings: Settings):
    mode = settings.resolved_fetch_mode()
    if mode == "apify":
        return ApifyCheerioFetcher(settings)
    return DirectFetcher()


def run_store_actor(settings: Settings, actor_id: str, run_input: dict, label: str) -> tuple[list[dict], dict]:
    """Run a pay-per-event Store actor with a hard spend cap and return its dataset items."""
    from apify_client import ApifyClient

    client = ApifyClient(settings.apify_token)
    run = client.actor(actor_id).call(
        run_input=run_input,
        max_total_charge_usd=Decimal(str(settings.max_charge_usd)),
        run_timeout=timedelta(minutes=15),
        logger=None,
    )
    run_id, ds_id, status = _run_fields(run)
    meta = {"actor": actor_id, "run_id": run_id, "status": status, "label": label,
            "input": json.loads(json.dumps(run_input, default=str))}
    if not ds_id:
        return [], meta
    items = list(client.dataset(ds_id).iterate_items())
    meta["items"] = len(items)
    log.info("%s (%s) run %s -> %d items", label, actor_id, run_id, len(items))
    return items, meta
