from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd

_FDR_US_KEY = "NASDAQ"

# 스크리너 상위 노출 우선 (시총 메가캡·MAG7)
_US_MEGA_PRIORITY: tuple[str, ...] = (
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "META",
    "GOOGL",
    "GOOG",
    "TSLA",
    "AVGO",
    "COST",
    "NFLX",
    "AMD",
    "PEP",
    "CSCO",
    "ADBE",
    "QCOM",
    "INTC",
    "CMCSA",
    "AMGN",
    "ISRG",
)

_EXCLUDE_NAME_RE = re.compile(
    r"acquisition|unit|warrant|rights|preferred|depositary|etf|etn|fund",
    re.IGNORECASE,
)


def _normalize_yahoo_symbol(symbol: str) -> str:
    s = str(symbol).strip().upper()
    if "." in s:
        s = s.replace(".", "-")
    return s


def is_tradeable_nasdaq_symbol(symbol: str) -> bool:
    """일반 주식 위주 심볼만 통과."""
    s = _normalize_yahoo_symbol(symbol)
    if not s or len(s) > 5:
        return False
    if not re.fullmatch(r"[A-Z][A-Z0-9-]*", s):
        return False
    if len(s) >= 4 and s.endswith("U"):
        return False
    if s.endswith(("W", "WS", "PR", "RT")):
        return False
    return True


@lru_cache(maxsize=1)
def _load_nasdaq_listing() -> pd.DataFrame:
    import FinanceDataReader as fdr

    df = fdr.StockListing(_FDR_US_KEY)
    df = df.copy()
    df["Symbol"] = df["Symbol"].astype(str).str.strip()
    if "Name" not in df.columns:
        df["Name"] = df["Symbol"]
    df["Name"] = df["Name"].astype(str)
    df["yahoo_symbol"] = df["Symbol"].map(_normalize_yahoo_symbol)
    return df


@lru_cache(maxsize=1)
def _load_sp500_listing() -> pd.DataFrame:
    import FinanceDataReader as fdr

    df = fdr.StockListing("S&P500")
    df = df.copy()
    df["Symbol"] = df["Symbol"].astype(str).str.strip()
    df["yahoo_symbol"] = df["Symbol"].map(_normalize_yahoo_symbol)
    if "Name" not in df.columns:
        df["Name"] = df["Symbol"]
    return df


@lru_cache(maxsize=1)
def _nasdaq_symbol_set() -> set[str]:
    return set(_load_nasdaq_listing()["yahoo_symbol"].tolist())


def nasdaq_large_cap_symbols() -> list[str]:
    """나스닥 S&P500 대형주 — 메가캡 우선, 나머지는 S&P 목록 순."""
    nasdaq_set = _nasdaq_symbol_set()
    sp = _load_sp500_listing()
    sp_syms: list[str] = []
    seen: set[str] = set()
    for sym in sp["yahoo_symbol"]:
        s = str(sym)
        if s in nasdaq_set and s not in seen and is_tradeable_nasdaq_symbol(s):
            seen.add(s)
            sp_syms.append(s)

    out: list[str] = []
    for s in _US_MEGA_PRIORITY:
        if s in seen and s not in out:
            out.append(s)
    for s in sp_syms:
        if s not in out:
            out.append(s)
    return out


def iter_nasdaq_growth_candidates(*, skip: int = 30, pool: int = 120) -> list[dict]:
    """대형주 풀 skip 이후 pool개 — 성장 잠재 스크리닝 후보."""
    skip_n = max(0, int(skip))
    cap = max(1, int(pool))
    nasdaq_df = _load_nasdaq_listing()
    name_by_sym = dict(zip(nasdaq_df["yahoo_symbol"], nasdaq_df["Name"]))
    syms = nasdaq_large_cap_symbols()[skip_n : skip_n + cap]
    rows: list[dict] = []
    for sym in syms:
        rows.append(
            {
                "ticker": sym,
                "code": sym,
                "name": str(name_by_sym.get(sym, sym)),
                "market": "NASDAQ",
                "region": "해외",
                "marcap": None,
            }
        )
    return rows


def iter_nasdaq_quality_listings(*, count: int = 30) -> list[dict]:
    """
    해외 우량주 풀: **S&P500 ∩ 나스닥** 대형주 중 메가캡 우선 상위 count종목.
    """
    cap = max(1, int(count))
    nasdaq_df = _load_nasdaq_listing()
    name_by_sym = dict(zip(nasdaq_df["yahoo_symbol"], nasdaq_df["Name"]))
    rows: list[dict] = []
    for i, sym in enumerate(nasdaq_large_cap_symbols()[:cap]):
        rows.append(
            {
                "ticker": sym,
                "code": sym,
                "name": str(name_by_sym.get(sym, sym)),
                "market": "NASDAQ",
                "region": "해외",
                "marcap": None,
                "tier": "quality",
                "marcap_rank": i + 1,
            }
        )
    return rows


def iter_nasdaq_listings(
    *,
    limit: int | None = None,
    exclude_special: bool = True,
    exclude_penny: bool = True,
    min_price_usd: float | None = None,
) -> list[dict]:
    """
    나스닥 스크리너 유니버스.

    **심볼 알파벳 순 상위 N개는 대형주가 빠지는 버그**가 있어,
    기본은 **S&P500 ∩ 나스닥** 대형주 전종목을 쓰고, limit이 더 크면
    나머지를 일반 나스닥 종목으로 채운다.
    """
    del exclude_penny, min_price_usd

    nasdaq_df = _load_nasdaq_listing()
    name_by_sym = dict(zip(nasdaq_df["yahoo_symbol"], nasdaq_df["Name"]))

    leader_syms = nasdaq_large_cap_symbols()
    rows: list[dict] = []
    seen: set[str] = set()

    def _append(sym: str) -> None:
        if sym in seen:
            return
        seen.add(sym)
        rows.append(
            {
                "ticker": sym,
                "code": sym,
                "name": str(name_by_sym.get(sym, sym)),
                "market": "NASDAQ",
                "region": "해외",
                "marcap": None,
                "tier": "large_cap",
            }
        )

    for sym in leader_syms:
        _append(sym)

    cap = limit if limit is not None and limit > 0 else len(leader_syms)
    if len(rows) < cap:
        extra = nasdaq_df.copy()
        if exclude_special:
            mask = extra["yahoo_symbol"].map(is_tradeable_nasdaq_symbol)
            mask &= ~extra["Name"].str.contains(_EXCLUDE_NAME_RE, na=False)
            extra = extra[mask]
        for sym in extra["yahoo_symbol"]:
            if len(rows) >= cap:
                break
            s = str(sym)
            if s not in seen:
                _append(s)
                rows[-1]["tier"] = "broad"

    return rows[:cap] if cap else rows


def nasdaq_large_cap_ticker_set() -> set[str]:
    return set(nasdaq_large_cap_symbols())
