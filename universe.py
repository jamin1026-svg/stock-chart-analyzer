from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np

from krx_lookup import iter_kr_growth_candidates, iter_kr_quality_listings
from us_lookup import iter_nasdaq_growth_candidates, iter_nasdaq_quality_listings

DOMESTIC_MARKETS = ("KOSPI", "KOSDAQ")
OVERSEAS_MARKETS = ("NASDAQ",)
ALL_SCREENER_MARKETS = DOMESTIC_MARKETS + OVERSEAS_MARKETS

# 동전주: 한국 종가 1,000원 미만 · 미국 1달러 미만 (이상만 스캔)
MIN_PRICE_KRW = 1000.0
MIN_PRICE_USD = 1.0

# 초보용 우량주 스크리너: 지역별 30 + 성장잠재 20
QUALITY_COUNT_PER_REGION = 30
GROWTH_POTENTIAL_COUNT_PER_REGION = 20
GROWTH_CANDIDATE_POOL = 80  # 스크리닝 후보 (작을수록 빠름)
GROWTH_SCREEN_WORKERS = 8

QUALITY_CRITERIA_DOMESTIC = (
    "① **시가총액 상위 30** (KOSPI·KOSDAQ 통합) "
    "② **성장 잠재 우량주 20** — 시총 31~80위 중 매출·부채·R&D·**ROE·PER·배당** 등 "
    "펀더멘털 잠재력 상위 · ETF·스팩·동전주 제외"
)
QUALITY_CRITERIA_OVERSEAS = (
    "① **S&P500∩나스닥 메가캡 상위 30** "
    "② **성장 잠재 20** — 대형주 풀 31위~ 중 펀더멘털 잠재력 상위 · 동전주 제외"
)


def is_penny_stock_price(close: float, *, region: str) -> bool:
    """동전주 여부 (True면 제외 대상)."""
    if not np.isfinite(close) or close <= 0:
        return True
    if region == "국내":
        return close < MIN_PRICE_KRW
    return close < MIN_PRICE_USD


def region_label(market: str) -> str:
    return "국내" if market in DOMESTIC_MARKETS else "해외"


_UNIVERSE_CACHE_DIR = Path(__file__).resolve().parent / ".screener_cache"


def _universe_cache_path(
    *,
    include_domestic: bool,
    include_overseas: bool,
    count_per_region: int,
    growth_count: int,
    growth_pool: int,
) -> Path:
    key = (
        f"universe_{date.today().isoformat()}"
        f"_d{int(include_domestic)}_o{int(include_overseas)}"
        f"_q{count_per_region}_g{growth_count}_p{growth_pool}.json"
    )
    return _UNIVERSE_CACHE_DIR / key


def _strip_universe_for_cache(rows: list[dict]) -> list[dict]:
    out: list[dict] = []
    for row in rows:
        clean = {k: v for k, v in row.items() if k != "_fund_snapshot"}
        out.append(clean)
    return out


def _growth_count_by_region(rows: list[dict]) -> dict[str, int]:
    counts = {"국내": 0, "해외": 0}
    for row in rows:
        if row.get("tier") != "growth_potential":
            continue
        region = str(row.get("region", ""))
        if region in counts:
            counts[region] += 1
    return counts


def _universe_meets_expectations(
    rows: list[dict],
    *,
    count_per_region: int,
    growth_count: int,
    include_domestic: bool,
    include_overseas: bool,
) -> bool:
    """성장 잠재 포함 시 실제로 뽑혔는지 검증 (불완전 캐시 방지)."""
    if not rows:
        return False
    growth_by_region = _growth_count_by_region(rows)
    if include_domestic:
        kr_n = sum(1 for r in rows if r.get("region") == "국내" and r.get("tier") == "quality")
        if kr_n < count_per_region:
            return False
        if growth_count > 0 and growth_by_region["국내"] == 0:
            return False
    if include_overseas:
        us_n = sum(1 for r in rows if r.get("region") == "해외" and r.get("tier") == "quality")
        if us_n < count_per_region:
            return False
        if growth_count > 0 and growth_by_region["해외"] == 0:
            return False
    return True


def build_quality_universe(
    *,
    include_domestic: bool = True,
    include_overseas: bool = True,
    count_per_region: int = QUALITY_COUNT_PER_REGION,
    include_growth_potential: bool = True,
    growth_count: int = GROWTH_POTENTIAL_COUNT_PER_REGION,
    growth_pool: int = GROWTH_CANDIDATE_POOL,
    fund_workers: int = GROWTH_SCREEN_WORKERS,
    use_universe_cache: bool = True,
) -> list[dict]:
    """우량주 + 성장 잠재 우량주 풀 (기본 국내 50 + 해외 50 = 100종목)."""
    from fundamentals import pick_growth_potential_listings

    n = max(1, int(count_per_region))
    g = max(0, int(growth_count)) if include_growth_potential else 0
    pool = max(g * 3, int(growth_pool))

    cache_path = _universe_cache_path(
        include_domestic=include_domestic,
        include_overseas=include_overseas,
        count_per_region=n,
        growth_count=g,
        growth_pool=pool,
    )
    if use_universe_cache and cache_path.is_file():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(data, list) and _universe_meets_expectations(
                data,
                count_per_region=n,
                growth_count=g,
                include_domestic=include_domestic,
                include_overseas=include_overseas,
            ):
                return data
        except Exception:
            pass

    out: list[dict] = []

    if include_domestic:
        quality_kr = iter_kr_quality_listings(count=n)
        out.extend(quality_kr)
        if g > 0:
            exclude = {str(x["ticker"]) for x in quality_kr}
            candidates = iter_kr_growth_candidates(skip=n, pool=pool)
            out.extend(
                pick_growth_potential_listings(
                    candidates,
                    count=g,
                    exclude_tickers=exclude,
                    workers=fund_workers,
                    fast=True,
                )
            )

    if include_overseas:
        quality_us = iter_nasdaq_quality_listings(count=n)
        out.extend(quality_us)
        if g > 0:
            exclude = {str(x["ticker"]) for x in quality_us}
            candidates = iter_nasdaq_growth_candidates(skip=n, pool=pool)
            out.extend(
                pick_growth_potential_listings(
                    candidates,
                    count=g,
                    exclude_tickers=exclude,
                    workers=fund_workers,
                    fast=True,
                )
            )

    if use_universe_cache and out and _universe_meets_expectations(
        out,
        count_per_region=n,
        growth_count=g,
        include_domestic=include_domestic,
        include_overseas=include_overseas,
    ):
        try:
            _UNIVERSE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(_strip_universe_for_cache(out), ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass
    return out
