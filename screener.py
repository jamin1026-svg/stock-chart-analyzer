from __future__ import annotations

import json
import pickle
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Callable

import pandas as pd
import yfinance as yf

from krx_lookup import fetch_kr_daily_ohlcv, is_kr_yahoo_ticker
from main import SIGNAL_ENGINE_VERSION, analyze_signals, combine_analysis, score_to_recommendation
from fundamentals import analyze_fundamentals, fetch_fundamental_snapshot_fast
from universe import (
    GROWTH_POTENTIAL_COUNT_PER_REGION,
    QUALITY_COUNT_PER_REGION,
    build_quality_universe,
    is_penny_stock_price,
    region_label,
)

# WEAK_BUY 이상 (main.score_to_recommendation: 1점~)
MIN_WEAK_BUY_SCORE = 1

RECOMMENDATION_RANK: dict[str, int] = {
    "STRONG_BUY": 5,
    "BUY": 4,
    "WEAK_BUY": 3,
    "HOLD": 2,
    "WEAK_SELL": 1,
    "SELL": 0,
    "STRONG_SELL": -1,
}

RESULTS_DIR = Path(__file__).resolve().parent / "results"
CACHE_DIR = Path(__file__).resolve().parent / ".screener_cache"

KR_WORKERS_DEFAULT = 16
US_BATCH_SIZE_DEFAULT = 80
FUND_WORKERS_DEFAULT = 12
US_EVAL_WORKERS_DEFAULT = 12
MIN_BARS_DEFAULT = 65
DEFAULT_TOP_PER_REGION = 30
@dataclass
class ScanHit:
    ticker: str
    code: str
    name: str
    market: str
    region: str
    close: float
    signal_score: int
    forward_score: int
    recommendation: str
    forward_recommendation: str
    reasons: str
    scanned_at: str
    marcap_rank: int | None = None
    tier: str | None = None
    technical_score: int | None = None
    fundamental_score: int | None = None
    combined_score: int | None = None
    fundamental_recommendation: str | None = None
    potential_tags: str | None = None

    def sort_key(self) -> tuple:
        primary = self.combined_score if self.combined_score is not None else self.signal_score
        tier_rank = 0 if self.tier == "quality" else 1
        return (
            -RECOMMENDATION_RANK.get(self.recommendation, 0),
            -primary,
            -self.technical_score if self.technical_score is not None else -self.signal_score,
            tier_rank,
            self.marcap_rank if self.marcap_rank is not None else 9999,
            self.name,
        )


ProgressCallback = Callable[[int, int, str], None]


def finalize_quality_hits(hits: list[ScanHit]) -> list[ScanHit]:
    """우량주·성장잠재 풀 결과를 지역별 종합(기술+펀더) 점수 순으로 정렬."""
    domestic = sorted((h for h in hits if h.region == "국내"), key=lambda h: h.sort_key())
    overseas = sorted((h for h in hits if h.region == "해외"), key=lambda h: h.sort_key())
    return domestic + overseas


def _today_key() -> str:
    return date.today().isoformat()


def _fund_cache_path(ticker: str) -> Path:
    safe = ticker.replace("/", "_").replace("\\", "_")
    return CACHE_DIR / f"fund_{safe}_{_today_key()}.pkl"


def _load_cached_fundamentals(ticker: str) -> dict | None:
    path = _fund_cache_path(ticker)
    if not path.is_file():
        return None
    try:
        with path.open("rb") as f:
            data = pickle.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _save_cached_fundamentals(ticker: str, data: dict) -> None:
    if not data.get("data_available"):
        return
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with _fund_cache_path(ticker).open("wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        pass


def _fetch_fundamentals(
    ticker: str,
    *,
    use_cache: bool = True,
    snapshot: dict | None = None,
    fast: bool = True,
) -> dict:
    if snapshot is None:
        if use_cache:
            cached = _load_cached_fundamentals(ticker)
            if cached is not None:
                return cached
        if fast:
            snapshot = fetch_fundamental_snapshot_fast(ticker)
            result = analyze_fundamentals(ticker, snapshot=snapshot)
        else:
            result = analyze_fundamentals(ticker)
    else:
        result = analyze_fundamentals(ticker, snapshot=snapshot)
    if use_cache:
        _save_cached_fundamentals(ticker, result)
    return result


def _prefetch_fundamentals(
    tickers: list[str],
    *,
    use_cache: bool = True,
    workers: int = FUND_WORKERS_DEFAULT,
    fast: bool = True,
) -> None:
    """스캔 전 펀더멘털 일괄 선조회 (캐시 미스만 네트워크)."""
    missing = [t for t in tickers if not (use_cache and _load_cached_fundamentals(t) is not None)]
    if not missing:
        return
    w = max(1, min(int(workers), 32))

    def _one(ticker: str) -> None:
        try:
            _fetch_fundamentals(ticker, use_cache=use_cache, fast=fast)
        except Exception:
            pass

    with ThreadPoolExecutor(max_workers=w) as pool:
        list(pool.map(_one, missing))


def _cache_path(ticker: str, period: str) -> Path:
    safe = ticker.replace("/", "_").replace("\\", "_")
    return CACHE_DIR / f"{safe}_{period}_{_today_key()}.pkl"


def _load_cached_ohlcv(ticker: str, period: str) -> pd.DataFrame | None:
    path = _cache_path(ticker, period)
    if not path.is_file():
        return None
    try:
        with path.open("rb") as f:
            df = pickle.load(f)
        return df if isinstance(df, pd.DataFrame) and not df.empty else None
    except Exception:
        return None


def _save_cached_ohlcv(ticker: str, period: str, df: pd.DataFrame) -> None:
    if df.empty:
        return
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with _cache_path(ticker, period).open("wb") as f:
            pickle.dump(df, f, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        pass


def _standardize_yahoo_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [c[0] if isinstance(c, tuple) else c for c in out.columns]
    rename = {c: c.capitalize() for c in out.columns}
    out = out.rename(columns=rename)
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in out.columns]
    if "Close" not in keep:
        return pd.DataFrame()
    return out[keep].astype(float).dropna(subset=["Close"]).sort_index()


def ohlcv_to_signal_input(df: pd.DataFrame) -> pd.DataFrame | None:
    """analyze_signals 입력 형식으로 변환."""
    std = _standardize_yahoo_df(df)
    if std.empty or len(std) < MIN_BARS_DEFAULT:
        return None
    vol = std["Volume"] if "Volume" in std.columns else pd.Series(0.0, index=std.index)
    return pd.DataFrame(
        {
            "open": std["Open"].astype(float),
            "high": std["High"].astype(float),
            "low": std["Low"].astype(float),
            "close": std["Close"].astype(float),
            "volume": vol.astype(float).fillna(0.0),
        },
        index=std.index,
    )


def _fetch_ohlcv(ticker: str, period: str, *, use_cache: bool = True) -> pd.DataFrame:
    if use_cache:
        cached = _load_cached_ohlcv(ticker, period)
        if cached is not None:
            return cached

    if is_kr_yahoo_ticker(ticker):
        df = fetch_kr_daily_ohlcv(ticker, period)
    else:
        raw = yf.download(
            tickers=ticker,
            period=period,
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=False,
        )
        df = _standardize_yahoo_df(raw)

    if use_cache and not df.empty:
        _save_cached_ohlcv(ticker, period, df)
    return df


def _yf_batch_download(symbols: list[str], period: str) -> dict[str, pd.DataFrame]:
    """미국 종목 배치 다운로드 (요청 수 최소화)."""
    if not symbols:
        return {}
    if len(symbols) == 1:
        sym = symbols[0]
        return {sym: _fetch_ohlcv(sym, period)}

    joined = " ".join(symbols)
    try:
        raw = yf.download(
            tickers=joined,
            period=period,
            interval="1d",
            auto_adjust=False,
            group_by="ticker",
            progress=False,
            threads=True,
        )
    except Exception:
        raw = pd.DataFrame()

    out: dict[str, pd.DataFrame] = {}
    if raw is None or raw.empty:
        return out

    if len(symbols) == 1 or not isinstance(raw.columns, pd.MultiIndex):
        out[symbols[0]] = _standardize_yahoo_df(raw)
        return out

    for sym in symbols:
        try:
            sub = raw[sym].dropna(how="all")
        except (KeyError, TypeError):
            continue
        std = _standardize_yahoo_df(sub)
        if not std.empty:
            if _load_cached_ohlcv(sym, period) is None:
                _save_cached_ohlcv(sym, period, std)
            out[sym] = std
    return out


def _evaluate_one(
    meta: dict,
    ohlcv: pd.DataFrame,
    *,
    period: str,
    sma_fast: int,
    sma_slow: int,
    min_score: int,
    exclude_penny: bool = True,
    require_min_score: bool = False,
    include_fundamentals: bool = True,
    use_cache: bool = True,
) -> ScanHit | None:
    std = _standardize_yahoo_df(ohlcv)
    if std.empty:
        return None
    last_close = float(std["Close"].iloc[-1])
    region = str(meta.get("region") or region_label(str(meta.get("market") or "")))
    if exclude_penny and is_penny_stock_price(last_close, region=region):
        return None

    signal_df = ohlcv_to_signal_input(ohlcv)
    if signal_df is None or len(signal_df) < MIN_BARS_DEFAULT:
        return None

    try:
        sig = analyze_signals(signal_df, sma_fast=sma_fast, sma_slow=sma_slow)
    except Exception:
        return None

    tech_score = int(sig["signal_score"])
    fund_result: dict | None = None
    combined: dict

    if include_fundamentals:
        ticker = str(meta["ticker"])
        preload = meta.get("_fund_snapshot")
        fund_result = _fetch_fundamentals(
            ticker, use_cache=use_cache, snapshot=preload, fast=True
        )
        combined = combine_analysis(sig, fund_result)
        display_score = int(combined["combined_score"])
        recommendation = str(combined["recommendation"])
        fund_score = combined.get("fundamental_score")
        fund_rec = combined.get("fundamental_recommendation")
        summary_parts = list(combined.get("reasons") or [])
        if fund_result and fund_result.get("reasons"):
            fund_bits = " · ".join(str(r) for r in fund_result["reasons"][:3])
            if fund_bits:
                summary_parts.append(f"[펀더] {fund_bits}")
        summary = " | ".join(summary_parts[:2])
    else:
        display_score = tech_score
        recommendation = str(sig["recommendation"])
        fund_score = None
        fund_rec = None
        reasons = sig.get("reasons") or []
        summary = " | ".join(str(r) for r in reasons[:4])
        if len(reasons) > 4:
            summary += f" …(+{len(reasons) - 4})"

    if require_min_score and display_score < min_score:
        return None

    if include_fundamentals and not summary:
        reasons = sig.get("reasons") or []
        summary = " | ".join(str(r) for r in reasons[:3])

    pot_tags = meta.get("potential_tags")
    if isinstance(pot_tags, list):
        pot_tags = " · ".join(str(t) for t in pot_tags)

    return ScanHit(
        ticker=str(meta["ticker"]),
        code=str(meta.get("code") or meta["ticker"]),
        name=str(meta.get("name") or meta["ticker"]),
        market=str(meta.get("market") or ""),
        region=str(meta.get("region") or region_label(str(meta.get("market") or ""))),
        close=float(sig["close"]),
        signal_score=display_score,
        forward_score=int(sig.get("forward_score", 0)),
        recommendation=recommendation,
        forward_recommendation=str(sig.get("forward_recommendation", "HOLD")),
        reasons=summary,
        scanned_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        marcap_rank=meta.get("marcap_rank"),
        tier=meta.get("tier"),
        technical_score=tech_score,
        fundamental_score=int(fund_score) if fund_score is not None else None,
        combined_score=display_score,
        fundamental_recommendation=fund_rec,
        potential_tags=pot_tags if pot_tags else None,
    )


def _scan_kr_meta(
    meta: dict,
    *,
    period: str,
    sma_fast: int,
    sma_slow: int,
    min_score: int,
    use_cache: bool,
    exclude_penny: bool = True,
    require_min_score: bool = False,
    include_fundamentals: bool = True,
) -> ScanHit | None:
    ticker = str(meta["ticker"])
    df = _fetch_ohlcv(ticker, period, use_cache=use_cache)
    return _evaluate_one(
        meta,
        df,
        period=period,
        sma_fast=sma_fast,
        sma_slow=sma_slow,
        min_score=min_score,
        exclude_penny=exclude_penny,
        require_min_score=require_min_score,
        include_fundamentals=include_fundamentals,
        use_cache=use_cache,
    )


def scan_quality_universe(
    *,
    period: str = "1y",
    sma_fast: int = 20,
    sma_slow: int = 60,
    include_domestic: bool = True,
    include_overseas: bool = True,
    count_per_region: int = QUALITY_COUNT_PER_REGION,
    include_growth_potential: bool = True,
    growth_count: int = GROWTH_POTENTIAL_COUNT_PER_REGION,
    kr_workers: int = KR_WORKERS_DEFAULT,
    us_batch_size: int = US_BATCH_SIZE_DEFAULT,
    use_cache: bool = True,
    exclude_penny: bool = True,
    include_fundamentals: bool = True,
    progress: ProgressCallback | None = None,
) -> tuple[list[ScanHit], int]:
    """
    우량주 + 성장잠재 풀 스캔 → 기술·펀더멘털 종합 점수 순 정렬.

    Returns:
        (지역별 정렬 결과, 스캔 성공 종목 수)
    """
    universe = build_quality_universe(
        include_domestic=include_domestic,
        include_overseas=include_overseas,
        count_per_region=count_per_region,
        include_growth_potential=include_growth_potential,
        growth_count=growth_count,
        use_universe_cache=use_cache,
    )
    return _scan_universe_list(
        universe,
        period=period,
        sma_fast=sma_fast,
        sma_slow=sma_slow,
        min_score=MIN_WEAK_BUY_SCORE,
        kr_workers=kr_workers,
        us_batch_size=us_batch_size,
        use_cache=use_cache,
        exclude_penny=exclude_penny,
        require_min_score=False,
        include_fundamentals=include_fundamentals,
        finalize=finalize_quality_hits,
        progress=progress,
    )


def scan_universe(
    markets: list[str] | None = None,
    *,
    period: str = "1y",
    sma_fast: int = 20,
    sma_slow: int = 60,
    min_score: int = MIN_WEAK_BUY_SCORE,
    include_domestic: bool = True,
    include_overseas: bool = True,
    count_per_region: int = QUALITY_COUNT_PER_REGION,
    kr_workers: int = KR_WORKERS_DEFAULT,
    us_batch_size: int = US_BATCH_SIZE_DEFAULT,
    use_cache: bool = True,
    exclude_penny: bool = True,
    top_per_region: int = DEFAULT_TOP_PER_REGION,
    progress: ProgressCallback | None = None,
) -> tuple[list[ScanHit], int]:
    """
    우량주 풀 스캔 (기본). 국내·해외 각 count_per_region종목 → 시그널 점수 순.
    """
    del markets, min_score, top_per_region
    return scan_quality_universe(
        period=period,
        sma_fast=sma_fast,
        sma_slow=sma_slow,
        include_domestic=include_domestic,
        include_overseas=include_overseas,
        count_per_region=count_per_region,
        kr_workers=kr_workers,
        us_batch_size=us_batch_size,
        use_cache=use_cache,
        exclude_penny=exclude_penny,
        progress=progress,
    )


def _scan_universe_list(
    universe: list[dict],
    *,
    period: str,
    sma_fast: int,
    sma_slow: int,
    min_score: int,
    kr_workers: int,
    us_batch_size: int,
    use_cache: bool,
    exclude_penny: bool,
    require_min_score: bool,
    include_fundamentals: bool,
    finalize: Callable[[list[ScanHit]], list[ScanHit]],
    progress: ProgressCallback | None,
) -> tuple[list[ScanHit], int]:
    total = len(universe)
    if total == 0:
        return [], 0

    hits: list[ScanHit] = []
    done = 0

    def _tick(msg: str) -> None:
        nonlocal done
        done += 1
        if progress:
            progress(done, total, msg)

    kr_items = [m for m in universe if is_kr_yahoo_ticker(str(m["ticker"]))]
    us_items = [m for m in universe if not is_kr_yahoo_ticker(str(m["ticker"]))]

    if include_fundamentals:
        all_tickers = [str(m["ticker"]) for m in universe]
        _prefetch_fundamentals(
            all_tickers,
            use_cache=use_cache,
            workers=FUND_WORKERS_DEFAULT,
            fast=True,
        )

    workers = max(1, min(int(kr_workers), 32))
    if kr_items:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _scan_kr_meta,
                    meta,
                    period=period,
                    sma_fast=sma_fast,
                    sma_slow=sma_slow,
                    min_score=min_score,
                    use_cache=use_cache,
                    exclude_penny=exclude_penny,
                    require_min_score=require_min_score,
                    include_fundamentals=include_fundamentals,
                ): meta
                for meta in kr_items
            }
            for fut in as_completed(futures):
                meta = futures[fut]
                try:
                    hit = fut.result()
                    if hit:
                        hits.append(hit)
                except Exception:
                    pass
                _tick(str(meta.get("name", meta["ticker"])))

    batch_size = max(10, int(us_batch_size))
    us_workers = max(1, min(US_EVAL_WORKERS_DEFAULT, 24))
    for i in range(0, len(us_items), batch_size):
        batch = us_items[i : i + batch_size]
        symbols = [str(m["ticker"]) for m in batch]
        frames = _yf_batch_download(symbols, period)

        def _eval_us(meta: dict) -> ScanHit | None:
            sym = str(meta["ticker"])
            df = frames.get(sym)
            if df is None or df.empty:
                df = _fetch_ohlcv(sym, period, use_cache=use_cache)
            return _evaluate_one(
                meta,
                df,
                period=period,
                sma_fast=sma_fast,
                sma_slow=sma_slow,
                min_score=min_score,
                exclude_penny=exclude_penny,
                require_min_score=require_min_score,
                include_fundamentals=include_fundamentals,
                use_cache=use_cache,
            )

        with ThreadPoolExecutor(max_workers=min(us_workers, len(batch))) as pool:
            futures = {pool.submit(_eval_us, meta): meta for meta in batch}
            for fut in as_completed(futures):
                meta = futures[fut]
                try:
                    hit = fut.result()
                    if hit:
                        hits.append(hit)
                except Exception:
                    pass
                _tick(str(meta.get("name", meta["ticker"])))

    scanned = len(hits)
    return finalize(hits), scanned


def hits_to_dataframe(hits: list[ScanHit]) -> pd.DataFrame:
    if not hits:
        return pd.DataFrame(
            columns=[
                "region",
                "market",
                "marcap_rank",
                "name",
                "ticker",
                "combined_score",
                "technical_score",
                "fundamental_score",
                "signal_score",
                "recommendation",
                "forward_score",
                "forward_recommendation",
                "reasons",
                "scanned_at",
            ]
        )
    rows = [asdict(h) for h in hits]
    df = pd.DataFrame(rows)
    cols = [
        "region",
        "market",
        "marcap_rank",
        "name",
        "ticker",
        "combined_score",
        "technical_score",
        "fundamental_score",
        "signal_score",
        "recommendation",
        "forward_score",
        "forward_recommendation",
        "reasons",
        "scanned_at",
    ]
    return df[[c for c in cols if c in df.columns]]


def save_results(
    hits: list[ScanHit],
    *,
    period: str,
    scanned_count: int | None = None,
    count_per_region: int = QUALITY_COUNT_PER_REGION,
) -> tuple[Path, Path]:
    """CSV·JSON 메타 저장."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = hits_to_dataframe(hits)
    csv_path = RESULTS_DIR / "signal_screener_latest.csv"
    json_path = RESULTS_DIR / "signal_screener_latest.json"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    from universe import QUALITY_CRITERIA_DOMESTIC, QUALITY_CRITERIA_OVERSEAS, GROWTH_POTENTIAL_COUNT_PER_REGION

    meta = {
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "engine_version": SIGNAL_ENGINE_VERSION,
        "mode": "quality+growth_potential",
        "count_per_region": count_per_region,
        "growth_potential_count": GROWTH_POTENTIAL_COUNT_PER_REGION,
        "scoring": "combined = round(0.5 * technical + 0.5 * fundamental)",
        "criteria_domestic": QUALITY_CRITERIA_DOMESTIC,
        "criteria_overseas": QUALITY_CRITERIA_OVERSEAS,
        "period": period,
        "scanned_count": scanned_count,
        "count": len(hits),
        "csv": str(csv_path),
    }
    json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return csv_path, json_path


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="우량주 기술적 시그널 스크리너")
    parser.add_argument("--period", default="1y")
    parser.add_argument("--count", type=int, default=QUALITY_COUNT_PER_REGION, help="지역별 우량주 수")
    parser.add_argument("--workers", type=int, default=KR_WORKERS_DEFAULT)
    parser.add_argument("--no-domestic", action="store_true")
    parser.add_argument("--no-overseas", action="store_true")
    parser.add_argument("--no-growth", action="store_true", help="성장 잠재 종목 제외")
    parser.add_argument(
        "--growth-count",
        type=int,
        default=GROWTH_POTENTIAL_COUNT_PER_REGION,
        help="지역별 성장 잠재 종목 수",
    )
    args = parser.parse_args()

    def _prog(done: int, total: int, name: str) -> None:
        if done % 10 == 0 or done == total:
            print(f"[{done}/{total}] {name}")

    print(f"우량주 스캔 · 지역별 {args.count}종 · period={args.period}")
    hits, scanned = scan_quality_universe(
        period=args.period,
        include_domestic=not args.no_domestic,
        include_overseas=not args.no_overseas,
        count_per_region=args.count,
        include_growth_potential=not args.no_growth,
        growth_count=args.growth_count,
        kr_workers=args.workers,
        progress=_prog,
    )
    csv_path, _ = save_results(
        hits,
        period=args.period,
        scanned_count=scanned,
        count_per_region=args.count,
    )
    print(f"완료: 스캔 {scanned}종 → 표시 {len(hits)}종 → {csv_path}")


if __name__ == "__main__":
    main()
