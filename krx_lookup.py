from __future__ import annotations

import re
from datetime import datetime, timedelta
from functools import lru_cache

import pandas as pd

_PERIOD_LOOKBACK_DAYS: dict[str, int] = {
    "1mo": 31,
    "3mo": 92,
    "6mo": 183,
    "1y": 365,
    "2y": 730,
    "5y": 1825,
    "max": 365 * 30,
}

# 공식 종목명과 다른 줄임말·통칭
_KR_NAME_ALIASES: dict[str, str] = {
    "삼전": "005930",
    "삼성전자": "005930",
    "하이닉스": "000660",
    "sk하이닉스": "000660",
    "skhynix": "000660",
    "현차": "005380",
    "네이버": "035420",
    "naver": "035420",
    "카카오": "035720",
    "크래프톤": "259960",
    "krafton": "259960",
    "lg엔솔": "373220",
    "lg에너지솔루션": "373220",
    "포스코": "005490",
    "posco": "005490",
}


def normalize_name_key(text: str) -> str:
    """종목명 비교용 정규화."""
    cleaned = re.sub(r"[^0-9a-zA-Z가-힣]", "", text.strip())
    return cleaned.lower()


def _yahoo_suffix(market: str) -> str:
    return ".KS" if str(market).upper() == "KOSPI" else ".KQ"


@lru_cache(maxsize=1)
def _load_krx_listing() -> pd.DataFrame:
    """KRX 전 종목 목록(코드·이름·시장)을 로드한다."""
    import FinanceDataReader as fdr

    df = fdr.StockListing("KRX")
    df = df.copy()
    df["Code"] = df["Code"].astype(str).str.zfill(6)
    df["Name"] = df["Name"].astype(str)
    df["Market"] = df["Market"].astype(str)
    df["name_key"] = df["Name"].map(normalize_name_key)
    df["yahoo_ticker"] = df["Code"] + df["Market"].map(_yahoo_suffix)
    return df


def iter_kr_listings(
    market: str | None = None,
    *,
    limit: int | None = None,
    exclude_etf: bool = True,
    exclude_penny: bool = True,
    min_price_krw: float | None = None,
    min_marcap: float = 0.0,
    min_listing_volume: float = 0.0,
) -> list[dict]:
    """
    KRX 상장 종목 목록 (시가총액 내림차순).

    market: 'KOSPI', 'KOSDAQ', None/'KRX'(코스피+코스닥만)
    """
    df = _load_krx_listing()
    df = df[df["Market"].isin(["KOSPI", "KOSDAQ"])]

    if market and market.upper() not in ("ALL", "KRX", "KR", "DOMESTIC"):
        df = df[df["Market"].str.upper() == market.upper()]

    if exclude_etf:
        etf_mask = df["Name"].str.contains(
            r"ETF|ETN|리츠|REIT|스팩|SPAC|인버스|레버리지",
            case=False,
            regex=True,
            na=False,
        )
        df = df[~etf_mask]

    if min_marcap > 0 and "Marcap" in df.columns:
        df = df[df["Marcap"].fillna(0) >= min_marcap]
    if min_listing_volume > 0 and "Volume" in df.columns:
        df = df[df["Volume"].fillna(0) >= min_listing_volume]

    if exclude_penny and "Close" in df.columns:
        from universe import MIN_PRICE_KRW

        floor = MIN_PRICE_KRW if min_price_krw is None else float(min_price_krw)
        df = df[df["Close"].fillna(0) >= floor]

    if "Marcap" in df.columns:
        df = df.sort_values("Marcap", ascending=False)
    else:
        df = df.sort_values("Name")

    if limit is not None and limit > 0:
        df = df.head(int(limit))

    rows: list[dict] = []
    for _, row in df.iterrows():
        rows.append(
            {
                "ticker": str(row["yahoo_ticker"]),
                "code": str(row["Code"]),
                "name": str(row["Name"]),
                "market": str(row["Market"]),
                "region": "국내",
                "marcap": float(row["Marcap"]) if pd.notna(row["Marcap"]) else None,
            }
        )
    return rows


def iter_kr_growth_candidates(*, skip: int = 30, pool: int = 120) -> list[dict]:
    """시총 상위 skip 이후 pool개 — 성장 잠재 우량주 스크리닝 후보."""
    skip_n = max(0, int(skip))
    cap = max(1, int(pool))
    rows = iter_kr_listings(
        None,
        limit=skip_n + cap,
        exclude_etf=True,
        exclude_penny=True,
    )
    return rows[skip_n : skip_n + cap]


def iter_kr_quality_listings(*, count: int = 30) -> list[dict]:
    """
    국내 우량주 풀: KOSPI·KOSDAQ 통합 **시가총액 상위** count종목.
    ETF·스팩·동전주 제외.
    """
    rows = iter_kr_listings(
        None,
        limit=max(1, int(count)),
        exclude_etf=True,
        exclude_penny=True,
    )
    for i, row in enumerate(rows):
        row["tier"] = "quality"
        row["marcap_rank"] = i + 1
    return rows


def kr_marcap_leader_tickers(
    *,
    kospi: int = 30,
    kosdaq: int = 20,
) -> list[str]:
    """시가총액 상위 코스피·코스닥 티커 (스크리너 대형주 우선 노출용)."""
    tickers: list[str] = []
    seen: set[str] = set()
    for market, cap in (("KOSPI", kospi), ("KOSDAQ", kosdaq)):
        for row in iter_kr_listings(market, limit=cap, exclude_penny=True, exclude_etf=True):
            t = str(row["ticker"])
            if t not in seen:
                seen.add(t)
                tickers.append(t)
    return tickers


def search_kr_tickers_by_name(query: str, *, limit: int = 15) -> list[dict]:
    """
    한글/영문 종목명으로 Yahoo 티커 후보를 검색한다.

    Returns:
        [{"ticker", "name", "market", "score"}, ...] 점수 내림차순
    """
    key = normalize_name_key(query)
    if not key:
        return []

    results: list[dict] = []
    seen: set[str] = set()

    def _add(code: str, name: str, market: str, score: int) -> None:
        ticker = f"{code}{_yahoo_suffix(market)}"
        if ticker in seen:
            return
        seen.add(ticker)
        results.append(
            {"ticker": ticker, "name": name, "market": market, "score": score, "code": code}
        )

    # 1) 줄임말 별칭
    alias_code = _KR_NAME_ALIASES.get(key)
    if alias_code:
        df = _load_krx_listing()
        hit = df[df["Code"] == alias_code]
        if not hit.empty:
            row = hit.iloc[0]
            _add(row["Code"], row["Name"], row["Market"], 120)

    # 2) KRX 전체 종목 매칭
    df = _load_krx_listing()
    for _, row in df.iterrows():
        name_key = row["name_key"]
        if not name_key:
            continue

        score = 0
        if name_key == key:
            score = 100
        elif name_key.startswith(key):
            score = 85
        elif key.startswith(name_key):
            score = 80
        elif key in name_key:
            # 짧은 이름 우선 (예: '한화' 검색 시 이름이 짧을수록 관련도↑)
            score = 70 - min(len(name_key) - len(key), 30)
        elif name_key in key:
            score = 55

        if score > 0:
            _add(row["Code"], row["Name"], row["Market"], score)

    results.sort(key=lambda x: (-x["score"], len(x["name"]), x["name"]))
    return results[:limit]


def best_kr_ticker(query: str) -> tuple[str | None, list[dict]]:
    """가장 적합한 티커 1개와 전체 후보 목록을 반환한다."""
    candidates = search_kr_tickers_by_name(query)
    if not candidates:
        return None, []
    return candidates[0]["ticker"], candidates


def name_for_ticker(ticker: str) -> str | None:
    """Yahoo 티커(예: 005930.KS)에 대응하는 한국 종목명."""
    code = ticker.split(".")[0].zfill(6)
    df = _load_krx_listing()
    hit = df[df["Code"] == code]
    if hit.empty:
        return None
    return str(hit.iloc[0]["Name"])


def is_kr_yahoo_ticker(ticker: str) -> bool:
    """코스피/코스닥 Yahoo 티커 형식인지 확인한다."""
    t = (ticker or "").upper()
    return t.endswith(".KS") or t.endswith(".KQ")


def kr_code_from_yahoo_ticker(ticker: str) -> str:
    """005930.KS → 005930"""
    return ticker.split(".")[0].zfill(6)


def _period_to_date_range(period: str) -> tuple[str, str]:
    """yfinance period 문자열을 FDR 조회용 시작·종료일로 변환한다."""
    end = datetime.now()
    days = _PERIOD_LOOKBACK_DAYS.get(period, 365)
    start = end - timedelta(days=days)
    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")


def fetch_kr_daily_ohlcv(ticker: str, period: str) -> pd.DataFrame:
    """
    KRX 일봉 OHLCV (FinanceDataReader).
    Yahoo보다 한국 종목 종가·시고저가가 정확하다.
    """
    if not is_kr_yahoo_ticker(ticker):
        return pd.DataFrame()

    import FinanceDataReader as fdr

    code = kr_code_from_yahoo_ticker(ticker)
    start, end = _period_to_date_range(period)
    try:
        raw = fdr.DataReader(code, start, end)
    except Exception:
        return pd.DataFrame()

    if raw is None or raw.empty:
        return pd.DataFrame()

    df = raw.copy()
    df.index = pd.to_datetime(df.index)
    rename = {c: c.capitalize() for c in df.columns}
    df = df.rename(columns=rename)

    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    if "Close" not in keep:
        return pd.DataFrame()

    out = df[keep].astype(float)
    return out.sort_index()
