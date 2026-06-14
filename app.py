from __future__ import annotations

import re
from dataclasses import dataclass
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from fundamentals import FUNDAMENTAL_SCORING_CRITERIA, analyze_fundamentals
from krx_lookup import (
    fetch_kr_daily_ohlcv,
    is_kr_yahoo_ticker,
    name_for_ticker,
    normalize_name_key,
    search_kr_tickers_by_name,
)
import importlib

import main as _main_module
from main import (
    SIGNAL_ENGINE_VERSION,
    TECHNICAL_SCORING_CRITERIA,
    analyze_signals,
    combine_analysis,
)
from watchlist import (
    add_item as watchlist_add_item,
    load_watchlist,
    query_for_item,
    remove_item as watchlist_remove_item,
)


def _normalize_input(text: str) -> str:
    return " ".join(text.strip().split())


def _classify_query(query: str) -> str:
    is_ticker = bool(
        re.fullmatch(r"[A-Za-z]{1,10}([.-][A-Za-z0-9]{1,10})?", query)
        or re.fullmatch(r"\d{6}(\.(KS|KQ))?", query, flags=re.IGNORECASE)
    )
    return "ticker" if is_ticker else "name"


def _is_kr_numeric_code(query: str) -> bool:
    return bool(re.fullmatch(r"\d{6}", query))


def _normalize_name_key(text: str) -> str:
    """한글 종목명 비교용 정규화(공백/특수문자 제거, 소문자화)."""
    return normalize_name_key(text)


def _kr_tickers_from_krx(query: str) -> list[str]:
    """KRX 전 종목 목록에서 한글 종목명으로 티커 후보를 찾는다."""
    return [item["ticker"] for item in search_kr_tickers_by_name(query)]


def _search_ticker_by_name(query: str) -> list[str]:
    """
    종목명으로 티커 후보를 검색한다.
    1) KRX 전 종목(FinanceDataReader)  2) Yahoo Search
    """
    candidates: list[str] = []
    for ticker in _kr_tickers_from_krx(query):
        if ticker not in candidates:
            candidates.append(ticker)

    try:
        search = yf.Search(query=query, max_results=12, news_count=0)
        quotes = getattr(search, "quotes", []) or []
    except Exception:
        return candidates

    q_key = _normalize_name_key(query)
    preferred: list[str] = []
    others: list[str] = []

    for item in quotes:
        symbol = str(item.get("symbol", "")).strip()
        if not symbol:
            continue

        shortname = _normalize_name_key(str(item.get("shortname", "")))
        longname = _normalize_name_key(str(item.get("longname", "")))
        exch = str(item.get("exchange", "")).upper()
        kr_market = symbol.endswith(".KS") or symbol.endswith(".KQ") or exch in {"KSC", "KOE", "KOSDAQ", "KOSPI"}
        name_match = q_key and (q_key in shortname or q_key in longname or shortname in q_key)

        if kr_market or name_match:
            preferred.append(symbol)
        else:
            others.append(symbol)

    for sym in preferred + others:
        if sym not in candidates:
            candidates.append(sym)
    return candidates


@dataclass(frozen=True)
class AnalysisConfig:
    period: str
    interval: str
    sma_fast: int
    sma_slow: int
    ema_fast: int
    ema_slow: int
    rsi_window: int
    show_volume: bool


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    macd_line = _ema(close, fast) - _ema(close, slow)
    signal_line = _ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


# yfinance에서 허용되는 기간·간격 조합 (간격이 짧을수록 조회 가능 기간이 짧음)
_PERIOD_INTERVAL_OPTIONS: dict[str, list[str]] = {
    "1mo": ["1d", "1h", "30m", "15m", "5m"],
    "3mo": ["1d", "1h", "30m", "15m"],
    "6mo": ["1d", "1h", "30m"],
    "1y": ["1d", "1h"],
    "2y": ["1d"],
    "5y": ["1d"],
    "max": ["1d"],
}

_MIN_BARS_FOR_ANALYSIS = 30

_OPTION_HELP: dict[str, str] = {
    "period": (
        "**기간(period)**는 차트에 가져올 **과거 데이터 범위**입니다. "
        "길수록 장기 추세(EMA200 등)가 안정적이고, 짧으면 최근 흐름에 더 민감합니다. "
        "종합 추천의 기술적 점수도 이 구간의 가격·거래량으로 계산됩니다."
    ),
    "interval": (
        "**간격(interval)**는 봉(캔들) 하나가 나타내는 **시간 단위**입니다. "
        "`1d`는 일봉, `1h`는 1시간봉입니다. "
        "기간이 길면 `1d`만 선택 가능합니다(데이터 제공 한계). "
        "간격이 바뀌면 RSI·MACD·추천 점수도 달라질 수 있습니다."
    ),
    "sma": (
        "**SMA(단순이동평균)**는 최근 N일 종가의 평균선입니다. "
        "**빠름**(숫자 작음, 예: 20)은 단기 추세, **느림**(예: 60)은 중기 추세를 봅니다. "
        "차트에 두 선을 그려 단기·중기 방향이 같은지 비교합니다. **빠름 < 느림**이 일반적입니다."
    ),
    "ema": (
        "**EMA(지수이동평균)**는 최근 가격에 더 큰 비중을 둔 평균선입니다. "
        "여기서 설정한 **빠름·느림**은 차트 EMA와 **MACD 계산**에 쓰입니다 "
        "(기본 12·26). 단기 EMA가 장기 EMA 위면 상승 모멘텀으로 해석하는 경우가 많습니다."
    ),
    "rsi": (
        "**RSI 기간**은 RSI 지표를 계산할 때 보는 **과거 봉 개수**입니다(기본 14). "
        "숫자가 작으면 최근 변동에 민감하고, 크면 완만해집니다. "
        "70 이상 과열·30 이하 침체 등 **간단 해석**에 반영됩니다."
    ),
    "volume": "**거래량 표시**는 차트 아래 거래량 막대를 보여 줄지 선택합니다.",
}


def allowed_intervals_for_period(period: str) -> list[str]:
    return list(_PERIOD_INTERVAL_OPTIONS.get(period, ["1d"]))


def validate_period_interval(period: str, interval: str) -> str | None:
    """기간·간격 조합이 유효하지 않으면 안내 문구를 반환한다."""
    allowed = allowed_intervals_for_period(period)
    if interval not in allowed:
        return (
            f"선택한 **기간 `{period}`** 에는 **간격 `{interval}`** 을 사용할 수 없습니다. "
            f"가능한 간격: {', '.join(f'`{x}`' for x in allowed)}"
        )
    return None


def _fetch_ohlcv_yahoo(ticker: str, period: str, interval: str) -> pd.DataFrame:
    """Yahoo Finance OHLCV (해외·한국 시간봉 등)."""
    df = yf.download(
        tickers=ticker,
        period=period,
        interval=interval,
        auto_adjust=False,
        group_by="column",
        progress=False,
        threads=True,
    )
    if df is None or df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    df = df.rename(columns={c: c.capitalize() for c in df.columns})
    keep = [c for c in ["Open", "High", "Low", "Close", "Adj Close", "Volume"] if c in df.columns]
    df = df[keep].copy()
    df.index = pd.to_datetime(df.index)
    return df


@st.cache_data(show_spinner=False, ttl=60 * 10)
def fetch_ohlcv(ticker: str, period: str, interval: str) -> pd.DataFrame:
    """
    OHLCV 조회.
    한국 종목 + 일봉(1d)은 KRX(FinanceDataReader), 그 외는 Yahoo.
    """
    if interval == "1d" and is_kr_yahoo_ticker(ticker):
        df = fetch_kr_daily_ohlcv(ticker, period)
        if not df.empty:
            return df
    return _fetch_ohlcv_yahoo(ticker, period, interval)


def _probe_ticker_has_data(ticker: str) -> bool:
    """티커 자체가 유효한지(기간·간격과 무관) 짧은 일봉으로 확인한다."""
    probe = fetch_ohlcv(ticker=ticker, period="1mo", interval="1d")
    return probe is not None and not probe.empty


def _resolve_ticker(query: str, kind: str) -> tuple[str | None, list[str]]:
    """
    티커 심볼만 변환한다. OHLCV 조회는 하지 않는다.
    Returns: (ticker, candidates_tried)
    """
    tried: list[str] = []
    if kind == "ticker":
        raw = query.upper()
        candidates = [raw]
        if _is_kr_numeric_code(raw):
            candidates = [f"{raw}.KS", f"{raw}.KQ", raw]
        for ticker in candidates:
            tried.append(ticker)
            if _probe_ticker_has_data(ticker):
                return ticker, tried
        return None, tried

    candidates = _search_ticker_by_name(query)
    for ticker in candidates:
        tried.append(ticker)
        if _probe_ticker_has_data(ticker):
            return ticker, tried
    return None, tried


def _fetch_ohlcv_for_analysis(
    ticker: str, period: str, interval: str
) -> tuple[pd.DataFrame, str | None]:
    """
    설정한 기간·간격으로 OHLCV를 가져온다.
    Returns: (dataframe, error_message)
    """
    combo_err = validate_period_interval(period, interval)
    if combo_err:
        return pd.DataFrame(), combo_err

    df = fetch_ohlcv(ticker=ticker, period=period, interval=interval)
    if not df.empty:
        if len(df) < _MIN_BARS_FOR_ANALYSIS:
            return (
                df,
                f"데이터가 **{len(df)}개**뿐입니다. 지표·추천 계산에는 최소 {_MIN_BARS_FOR_ANALYSIS}개 이상이 "
                f"필요합니다. **기간을 늘리거나** 간격을 `1d`로 바꿔 보세요.",
            )
        return df, None

    if _probe_ticker_has_data(ticker):
        allowed = ", ".join(f"`{x}`" for x in allowed_intervals_for_period(period))
        return (
            pd.DataFrame(),
            f"티커 `{ticker}` 는 찾았지만, **기간 `{period}` + 간격 `{interval}`** 조합으로는 "
            f"가격 데이터를 가져오지 못했습니다. 간격을 {allowed} 중 하나로 바꾸거나 기간을 조정해 보세요.",
        )

    return pd.DataFrame(), "입력한 종목의 가격 데이터를 Yahoo에서 가져오지 못했습니다."


def build_candlestick(df: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="OHLC",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Price",
        xaxis_rangeslider_visible=False,
        height=520,
        margin=dict(l=10, r=10, t=60, b=10),
    )
    return fig


def _recommendation_badge_html(recommendation: str) -> str:
    """추천 등급별 색상 뱃지 HTML 생성."""
    palette = {
        "STRONG_BUY": ("#0f5132", "#d1e7dd"),
        "BUY": ("#0b6b3a", "#d8f3dc"),
        "WEAK_BUY": ("#1e7e34", "#e9f7ef"),
        "HOLD": ("#664d03", "#fff3cd"),
        "WEAK_SELL": ("#842029", "#f8d7da"),
        "SELL": ("#842029", "#f1aeb5"),
        "STRONG_SELL": ("#58151c", "#ea868f"),
    }
    text_color, bg_color = palette.get(recommendation, ("#0d1b2a", "#e9ecef"))
    return (
        "<div style='display:inline-block; padding:8px 14px; border-radius:999px; "
        f"font-weight:700; color:{text_color}; background:{bg_color}; "
        "border:1px solid rgba(0,0,0,0.08); letter-spacing:0.3px;'>"
        f"{recommendation}"
        "</div>"
    )


def _score_badge_html(score: int) -> str:
    """점수 구간별 색상 뱃지 HTML 생성."""
    if score >= 4:
        text_color, bg_color = "#0f5132", "#d1e7dd"
    elif score >= 1:
        text_color, bg_color = "#1e7e34", "#e9f7ef"
    elif score == 0:
        text_color, bg_color = "#664d03", "#fff3cd"
    elif score >= -3:
        text_color, bg_color = "#842029", "#f8d7da"
    else:
        text_color, bg_color = "#58151c", "#ea868f"

    sign = f"+{score}" if score > 0 else str(score)
    return (
        "<div style='display:inline-block; padding:8px 14px; border-radius:999px; "
        f"font-weight:700; color:{text_color}; background:{bg_color}; "
        "border:1px solid rgba(0,0,0,0.08); letter-spacing:0.3px;'>"
        f"{sign}"
        "</div>"
    )


def _signal_cards_html(recommendation: str, score: int) -> str:
    """추천/점수를 한 줄 카드 형태로 렌더링."""
    rec_badge = _recommendation_badge_html(recommendation)
    score_badge = _score_badge_html(score)
    return (
        "<div style='display:flex; gap:12px; flex-wrap:wrap; margin:6px 0 10px 0;'>"
        "<div style='padding:12px 14px; border-radius:12px; border:1px solid rgba(127,127,127,0.28); "
        "background:rgba(127,127,127,0.08); min-width:220px; backdrop-filter:saturate(120%);'>"
        "<div style='font-size:12px; color:var(--text-color, #6b7280); opacity:0.75; margin-bottom:6px;'>Recommendation</div>"
        f"{rec_badge}"
        "</div>"
        "<div style='padding:12px 14px; border-radius:12px; border:1px solid rgba(127,127,127,0.28); "
        "background:rgba(127,127,127,0.08); min-width:180px; backdrop-filter:saturate(120%);'>"
        "<div style='font-size:12px; color:var(--text-color, #6b7280); opacity:0.75; margin-bottom:6px;'>Signal Score</div>"
        f"{score_badge}"
        "</div>"
        "</div>"
    )


def _currency_unit_for_ticker(ticker: str) -> str:
    """티커 형태로 통화 단위를 추정한다."""
    t = (ticker or "").upper()
    if t.endswith(".KS") or t.endswith(".KQ"):
        return "KRW"
    return "USD"


def _format_price_by_unit(price: float | None, unit: str) -> str:
    """가격에 통화 단위를 붙여 포맷한다."""
    if price is None or not np.isfinite(price):
        return "N/A"
    if unit == "KRW":
        return f"{price:,.0f}원"
    return f"${price:,.2f}"


def _format_change_by_unit(change: float, unit: str) -> str:
    """전일 대비 변동액 포맷."""
    if unit == "KRW":
        return f"{change:+,.0f}"
    return f"{change:+.2f}"


# 분석 문장(정확 일치) → 용어 설명 + 해석 (일반인용)
_SIGNAL_EXPLANATIONS: dict[str, str] = {
    "강한 상승 배열: close > EMA20 > EMA50 > EMA200": (
        "**close(종가)**는 그날 장이 끝났을 때의 주가이고, "
        "**EMA(지수이동평균)**는 최근 가격에 더 큰 비중을 두어 계산한 ‘평균 가격선’입니다. "
        "EMA20·50·200은 각각 약 20일·50일·200일 흐름을 봅니다. "
        "그래서 이 문장은 ‘지금 주가가 단기·중기·장기 평균선보다 모두 위에 있고, "
        "평균선도 위→아래로 잘 정렬되어 있다’는 뜻이며, "
        "오르는 추세가 단계적으로 정리된 상태로 해석할 수 있습니다."
    ),
    "강한 하락 배열: close < EMA20 < EMA50 < EMA200": (
        "**close**는 현재 마감 가격이고, **EMA**는 최근 흐름을 반영한 평균 가격선입니다. "
        "EMA20·50·200은 단기·중기·장기 평균을 의미합니다. "
        "그래서 이 문장은 ‘주가가 세 평균선보다 모두 아래에 있고, 평균선도 아래로 정렬되어 있다’는 뜻이며, "
        "하락 추세가 비교적 뚜렷하게 이어지는 편이라고 볼 수 있습니다."
    ),
    "EMA20이 최근 3구간 연속 상승": (
        "**EMA20**은 최근 약 20일 가격 흐름을 반영한 단기 평균선입니다. "
        "‘3구간 연속 상승’은 이 선이 3번 연속 올랐다는 뜻입니다. "
        "그래서 단기적으로 상승 기운이 이어지고 있다는 신호로 해석할 수 있습니다."
    ),
    "EMA20이 최근 3구간 연속 하락": (
        "**EMA20**은 최근 약 20일 가격 흐름을 반영한 단기 평균선입니다. "
        "‘3구간 연속 하락’은 이 선이 3번 연속 내렸다는 뜻입니다. "
        "그래서 단기적으로 약세가 이어지고 있다는 신호로 해석할 수 있습니다."
    ),
    "ADX>=25 +DI 우위: 상승 추세 강함": (
        "**ADX**는 추세가 ‘얼마나 강한지’를 0~100으로 보는 지표이고, 보통 25 이상이면 추세가 있다고 봅니다. "
        "**+DI**는 매수(상승) 쪽 힘, **-DI**는 매도(하락) 쪽 힘을 나타냅니다. "
        "그래서 ADX가 25 이상이면서 +DI가 -DI보다 크다는 것은 "
        "‘상승 방향으로 힘이 실린 추세가 강하다’는 뜻으로 해석할 수 있습니다."
    ),
    "ADX>=25 -DI 우위: 하락 추세 강함": (
        "**ADX**는 추세 강도를, **+DI / -DI**는 각각 매수·매도 쪽 힘을 봅니다. "
        "ADX가 25 이상이면 ‘한쪽으로 움직이는 시장’에 가깝다는 뜻입니다. "
        "그래서 이때 -DI가 +DI보다 크면 ‘하락 쪽 힘이 더 강한 추세’로 해석할 수 있습니다."
    ),
    "MACD가 시그널 위 + 히스토그램 양수": (
        "**MACD**는 단기 EMA와 장기 EMA의 차이로 ‘추세의 방향·속도’를 보는 지표이고, "
        "**시그널**은 MACD의 평균선(기준선)입니다. "
        "**히스토그램**은 MACD와 시그널의 차이로, 상승·하락 힘이 커지는지 약해지는지를 봅니다. "
        "그래서 MACD가 시그널 위이고 히스토그램이 양수(+)이면 "
        "‘상승 쪽 힘이 기준선보다 강하고, 더 커지는 중’이라는 뜻입니다."
    ),
    "MACD가 시그널 아래 + 히스토그램 음수": (
        "**MACD**는 추세 방향을, **시그널**은 그 추세의 기준선을, "
        "**히스토그램**은 상승·하락 힘의 크기 변화를 봅니다. "
        "그래서 MACD가 시그널 아래이고 히스토그램이 음수(-)이면 "
        "‘하락 쪽 힘이 더 강하고, 더 커지는 중’이라는 뜻입니다."
    ),
    "MACD 골든크로스 발생": (
        "**MACD**는 단기·장기 추세 차이를 보는 선이고, **시그널**은 그 선의 평균(기준선)입니다. "
        "**골든크로스**는 MACD 선이 시그널을 아래에서 위로 ‘막 교차’한 상황을 말합니다. "
        "그래서 흔히 ‘하락 기운에서 상승 기운으로 바뀔 수 있다’는 신호로 해석하지만, "
        "항상 주가가 오르는 것은 아닙니다."
    ),
    "MACD 데드크로스 발생": (
        "**MACD**와 **시그널**의 관계로 추세 전환을 봅니다. "
        "**데드크로스**는 MACD 선이 시그널을 위에서 아래로 ‘막 교차’한 상황입니다. "
        "그래서 흔히 ‘상승 기운이 약해지거나 하락 쪽으로 기울 수 있다’는 신호로 해석하지만, "
        "항상 주가가 내리는 것은 아닙니다."
    ),
    "RSI 55~75: 우호적인 강세 모멘텀": (
        "**RSI(상대강도지수)**는 최근에 가격이 얼마나 빠르게 올랐는지·내렸는지를 0~100으로 보는 지표입니다. "
        "보통 50 근처는 중립, 70 이상은 과열, 30 이하는 침체로 봅니다. "
        "그래서 RSI가 55~75이면 ‘상승 힘이 있는 편’이라는 뜻이지만, "
        "이미 많이 오른 뒤일 수도 있어 무조건 매수 신호는 아닙니다."
    ),
    "RSI 25~45: 약세 모멘텀": (
        "**RSI**는 최근 가격 움직임의 ‘힘’을 숫자로 보여 주는 지표입니다. "
        "그래서 RSI가 25~45이면 ‘최근에 가격이 약하거나 내려가는 힘이 있다’는 뜻으로, "
        "단기적으로는 약세 쪽 신호로 해석할 수 있습니다."
    ),
    "OBV가 20기간 평균 위: 수급 우위": (
        "**OBV(거래량 균형)**는 ‘오르는 날 거래량은 더하고, 내리는 날은 빼서’ "
        "매수·매도 쪽 거래량이 어디에 실리는지 누적해 보는 지표입니다. "
        "‘20기간 평균’은 최근 20일 OBV의 평균선입니다. "
        "그래서 OBV가 그 평균보다 위에 있으면 ‘매수 관심(수급)이 평소보다 강하다’고 볼 수 있습니다."
    ),
    "20기간 고점 돌파 + 거래량 급증": (
        "**20기간 고점**은 최근 20일 중 가장 높았던 가격이고, "
        "**돌파**는 그 가격을 위로 뚫고 올라선 것입니다. "
        "**거래량 급증**은 그날 거래량이 최근 20일 평균의 1.5배 이상이라는 뜻입니다. "
        "그래서 ‘많은 사람이 관심을 보이며 가격이 저항을 뚫었다’는 신호로, "
        "상승이 이어질 수 있다고 자주 해석합니다."
    ),
    "20기간 저점 이탈 + 거래량 급증": (
        "**20기간 저점**은 최근 20일 중 가장 낮았던 가격이고, "
        "**이탈**은 그 가격 아래로 내려간 것입니다. "
        "거래량이 함께 크게 늘면 매도 압력도 커졌다는 뜻입니다. "
        "그래서 추가 하락 위험이 커질 수 있다는 신호로 자주 봅니다."
    ),
    "RSI>=80: 과열(과매수) 경고": (
        "**RSI**는 가격이 최근에 얼마나 빠르게 움직였는지를 보는 지표입니다. "
        "80 이상이면 **과열(과매수)** 구간으로, ‘너무 빨리 올라 쉬어 갈 수 있다’는 뜻입니다. "
        "그래서 단기 조정(가격 하락)이 나올 수 있으니 추격 매수는 조심하는 편이 좋습니다."
    ),
    "RSI<=20: 과매도 경고": (
        "**RSI**가 20 이하이면 **과매도** 구간으로, ‘너무 빨리 내려 반등 여지가 있다’고도 봅니다. "
        "그래서 반등 가능성은 있지만, 하락이 이어질 수도 있어 성급한 판단은 피하는 편이 좋습니다."
    ),
    "볼린저 밴드 폭 급확대: 변동성 확대 구간": (
        "**볼린저 밴드**는 가격 평균을 중심으로 위·아래에 ‘정상적인 움직임 범위’를 그린 선이고, "
        "**밴드 폭**은 그 범위가 얼마나 넓은지(변동성)를 뜻합니다. "
        "‘급확대’는 평소보다 훨씬 넓어졌다는 뜻입니다. "
        "그래서 가격이 크게 흔들리는 구간이므로, 수익 기회와 손실 위험이 함께 커질 수 있습니다."
    ),
    "명확한 신호가 부족합니다.": (
        "여기서 **신호**란 이동평균·RSI·MACD 등 지표가 주는 매수·매도 방향 힌트를 말합니다. "
        "그래서 지표들이 서로 다른 방향을 가리키거나 근거가 적다는 뜻이며, "
        "지금은 관망하거나 추가 확인이 필요한 상태로 볼 수 있습니다."
    ),
    "특별한 경고 없음": (
        "**경고**는 과열(RSI 높음), 급변동(볼린저 밴드 확대)처럼 손실 위험이 커질 수 있는 신호를 말합니다. "
        "그래서 현재 기준으로 눈에 띄는 위험 신호는 없다는 뜻입니다."
    ),
    "RSI가 70 이상 → 과열(과매수) 구간일 수 있음": (
        "**RSI**는 최근 상승·하락 속도를 0~100으로 보는 지표이고, "
        "70 이상이면 보통 **과매수(과열)** 로 ‘너무 많이 올랐다’고 봅니다. "
        "그래서 조정이 올 수 있어 신규 매수는 신중히 보는 편이 좋습니다."
    ),
    "RSI가 30 이하 → 침체(과매도) 구간일 수 있음": (
        "**RSI**가 30 이하이면 **과매도(침체)** 로 ‘너무 많이 내렸다’고 봅니다. "
        "그래서 반등 여지는 있으나, 추가 하락 가능성도 함께 염두에 두는 것이 좋습니다."
    ),
    "MACD가 시그널 위 → 모멘텀 개선 신호일 수 있음": (
        "**MACD**는 단기·장기 추세 차이를, **시그널**은 그 차이의 기준선을 뜻합니다. "
        "**모멘텀**은 가격이 움직이는 ‘힘·속도’를 말합니다. "
        "그래서 MACD가 시그널 위에 있으면 ‘상승 쪽 힘이 강해지는 중’일 수 있다는 신호로 자주 봅니다."
    ),
    "MACD가 시그널 아래 → 모멘텀 둔화 신호일 수 있음": (
        "**MACD**가 **시그널** 아래에 있으면 단기 추세 힘이 약해지거나 "
        "하락 쪽으로 기울 수 있다는 뜻입니다. "
        "그래서 상승 탄력이 둔화될 수 있다는 신호로 자주 해석합니다."
    ),
    "지표 계산을 위한 데이터가 아직 부족합니다. 기간을 늘려보세요.": (
        "**지표**는 RSI·이동평균처럼 과거 가격·거래량으로 계산하는 보조 도구이고, "
        "일정 개수의 과거 데이터가 있어야 정확히 나옵니다. "
        "그래서 차트 기간이 짧으면 계산이 불안정하므로, "
        "옵션에서 **period(기간)** 을 1년 이상으로 늘려 다시 분석해 보세요."
    ),
}

_RECOMMENDATION_EXPLANATIONS: dict[str, str] = {
    "STRONG_BUY": (
        "**signal_score(신호 점수)**는 여러 지표를 합쳐 매수·매도 방향을 숫자로 만든 값이고, "
        "**STRONG_BUY**는 그중 가장 강한 매수 쪽 등급입니다. "
        "그래서 여러 지표가 상승 쪽으로 맞물렸다는 뜻이지만, 100% 수익을 보장하지는 않습니다."
    ),
    "BUY": (
        "**BUY**는 신호 점수가 매수 쪽으로 유리한 등급입니다. "
        "그래서 전반적으로 매수에 도움이 되는 신호가 더 많다는 뜻입니다."
    ),
    "WEAK_BUY": (
        "**WEAK_BUY**는 약한 매수 의견으로, 방향은 매수 쪽이지만 확신은 낮은 편입니다. "
        "그래서 추가 확인 없이 크게 매수하기보다는 신중히 보는 편이 좋습니다."
    ),
    "HOLD": (
        "**HOLD**는 ‘관망·지켜보기’ 등급으로, 매수·매도 신호가 서로 엇갈리거나 약할 때 씁니다. "
        "그래서 지금은 포지션을 크게 늘리거나 줄이기보다 기다리는 쪽에 가깝다는 뜻입니다."
    ),
    "WEAK_SELL": (
        "**WEAK_SELL**은 약한 매도(약세) 의견으로, 하락 쪽 신호가 조금 더 많지만 확신은 낮습니다. "
        "그래서 무조건 팔아야 한다는 뜻은 아닙니다."
    ),
    "SELL": (
        "**SELL**은 매도·하락 쪽 신호가 더 많은 등급입니다. "
        "그래서 보유 중이라면 리스크를 줄이는 방안을 검토해 볼 수 있는 수준입니다."
    ),
    "STRONG_SELL": (
        "**STRONG_SELL**은 가장 강한 매도(약세) 등급입니다. "
        "그래서 여러 지표가 하락 쪽으로 맞물렸다는 뜻이지만, 역시 100% 하락을 보장하지는 않습니다."
    ),
}

_RISK_LINE_EXPLANATIONS: dict[str, str] = {
    "Long 손절가": (
        "**Long(롱)**은 주가 오름에 베팅하는 매수 포지션이고, "
        "**손절가(Stop Loss)**는 손실이 커지기 전에 팔아 손실을 제한하려는 가격입니다. "
        "**ATR**은 하루 평균 가격 변동폭으로, 변동이 큰 종목일수록 손절·목표가 간격도 넓게 잡습니다. "
        "그래서 이 가격은 ‘매수 후 ATR의 2배만큼 내려가면 손절을 고려’하는 참고선입니다."
    ),
    "Long 목표가": (
        "**목표가(Take Profit)**는 목표 수익에 도달했을 때 일부·전량 매도를 고려하는 가격입니다. "
        "**ATR** 기준으로 현재가 위에 3배만큼 잡았습니다. "
        "그래서 ‘이 근처에서 익절을 검토해 볼 수 있다’는 참고 가격입니다."
    ),
    "Short 손절가": (
        "**Short(숏)**은 주가 하락에 베팅하는 포지션(공매도 등)이고, "
        "**손절가**는 예상과 반대로 가격이 올라 손실이 커지기 전에 정리하는 가격입니다. "
        "그래서 숏 포지션일 때 가격이 올라가면 손실을 막기 위한 참고선입니다."
    ),
    "Short 목표가": (
        "**Short** 포지션의 **목표가**는 가격이 내려갔을 때 수익을 실현하려는 참고 가격입니다. "
        "ATR의 3배 아래로 잡았으며, ‘하락 베팅 시 이 근처에서 정리’를 생각할 때 씁니다."
    ),
}


def _lookup_signal_explanation(text: str) -> str | None:
    """분석 문장에 맞는 쉬운 설명을 찾는다."""
    if text in _SIGNAL_EXPLANATIONS:
        return _SIGNAL_EXPLANATIONS[text]

    sma_bull = re.fullmatch(r"SMA(\d+) > SMA(\d+) → 단기 추세가 상대적으로 강한 편", text)
    if sma_bull:
        fast, slow = sma_bull.group(1), sma_bull.group(2)
        return (
            f"**SMA(단순이동평균)**는 최근 {fast}일·{slow}일 종가의 평균을 선으로 그린 것입니다. "
            f"숫자가 작을수록(예: SMA{fast}) 더 단기 흐름을, 클수록(예: SMA{slow}) 더 장기 흐름을 봅니다. "
            f"그래서 SMA{fast} > SMA{slow}이면 ‘단기 평균 가격이 장기 평균보다 위’라는 뜻이며, "
            "단기적으로 오르는 흐름이 상대적으로 강하다고 해석할 수 있습니다."
        )

    sma_bear = re.fullmatch(r"SMA(\d+) < SMA(\d+) → 단기 추세가 상대적으로 약한 편", text)
    if sma_bear:
        fast, slow = sma_bear.group(1), sma_bear.group(2)
        return (
            f"**SMA**는 일정 기간 종가의 평균선으로, SMA{fast}는 약 {fast}일, SMA{slow}는 약 {slow}일 흐름입니다. "
            f"그래서 SMA{fast} < SMA{slow}이면 ‘단기 평균이 장기 평균보다 아래’라는 뜻이며, "
            "단기적으로 내리는 흐름이 상대적으로 강하다고 해석할 수 있습니다."
        )

    if text.startswith("SMA20이 SMA60") or text.startswith("EMA20이 EMA50") or "돌파 구간 접근" in text:
        return (
            "단기 이동평균선이 장기선 **아래**에 있지만, 두 선 사이 **간격이 줄고** 단기선이 **올라가는** 패턴입니다. "
            "곧 단기선이 장기선을 **위로 뚫는(골든크로스)** 상황이 올 수 있다고 보고 가점합니다."
        )
    if "골든크로스 직후" in text or "데드크로스 직후" in text:
        return (
            "이동평균선이 **최근 며칠 안에** 교차한 뒤, 아직 두 선이 **가깝게** 붙어 있는 구간입니다. "
            "추세가 막 바뀌었을 수 있어 이후 방향을 지켜볼 때 참고합니다."
        )
    if "돌파 임박" in text or "이탈 임박" in text:
        return (
            "20일 **최고가·최저가**에 가격이 거의 닿았고, 거래량·가격이 같은 방향으로 움직이는 패턴입니다. "
            "곧 저항/지지를 **뚫을 수 있다**고 보고 가점·감점합니다."
        )
    if "MACD 골든크로스 임박" in text or "MACD 데드크로스 임박" in text:
        return (
            "MACD 선이 시그널선에 **아직 닿기 전**이지만, 간격이 줄며 MACD가 상승(또는 하락)하는 흐름입니다. "
            "곧 **골든/데드크로스**가 날 수 있다고 봅니다."
        )
    if "RSI 50선" in text:
        return "RSI가 **50 근처**에서 위·아래로 넘어가기 직전입니다. 중립에서 강세/약세로 기울 수 있는 구간입니다."
    if "눌림 후 반등" in text or "지지선" in text:
        return (
            "중기·장기 상승 추세 안에서 가격이 **단기 이동평균선 근처**까지 내려온 뒤 다시 올라가는 패턴입니다. "
            "눌림목 후 **추세 지속** 가능성을 봅니다."
        )
    if "가속 국면" in text:
        return "단기선과 장기선 사이 **간격이 넓어지는** 중이라, 상승 추세가 **가속**되는 국면으로 볼 수 있습니다."
    if "반등 실패" in text:
        return (
            "하락 추세에서 가격이 **단기 이동평균선(저항)** 까지 올라왔다가 다시 밀리는 패턴입니다. "
            "추가 하락 우려로 감점합니다."
        )
    if "볼린저" in text:
        return (
            "**볼린저 밴드**는 가격이 움직이는 통계적 범위입니다. "
            "밴드가 **좁아지면(수축)** 곧 큰 움직임이 올 수 있고, **하단 근처에서 반등**하면 지지로 볼 수 있습니다."
        )
    if "ADX" in text or "+DI" in text:
        return (
            "**ADX**는 추세의 강도, **+DI/-DI**는 상승·하락 압력을 봅니다. "
            "ADX가 오르고 +DI가 강해지면 추세가 막 살아나는 구간, +DI가 -DI를 넘기 직전이면 매수세 전환 신호로 봅니다."
        )
    if "OBV" in text:
        return (
            "**OBV**는 거래량을 누적해 ‘돈이 들어오는지’ 보는 지표입니다. "
            "가격은 거의 안 움직이는데 OBV만 오르면 **조용한 매집** 가능성으로 가점합니다."
        )
    if "EMA200" in text:
        return "**EMA200**은 약 1년 흐름에 가까운 장기선입니다. 여기를 **지지·저항**으로 테스트·돌파할 때 방향 전환·추세 연장 신호로 봅니다."
    if "장악형" in text or "해머" in text or "유성형" in text:
        return (
            "최근 1~2봉 **캔들 모양**으로 매수·매도 세력의 우위를 봅니다. "
            "장악형은 전일을 감싸 반전, 해머는 아래 꼬리로 지지, 유성형은 윗꼬리로 저항 거부를 의미합니다."
        )
    if "스윙 구조" in text:
        return "최근 **저점이 높아지거나 고점이 낮아지는**지로 상승·하락 **파동 구조**가 이어지는지 봅니다."
    if "다이버전스" in text:
        return (
            "**다이버전스**는 가격과 RSI가 **다른 방향**으로 움직일 때입니다. "
            "가격은 약한데 RSI가 올라가면 반등 준비, 가격은 강한데 RSI가 꺾이면 조정·하락 둔화 신호로 봅니다."
        )
    if "ATR 수축" in text:
        return "**ATR**은 하루(봉) 변동폭 크기입니다. 변동이 줄었다가 다시 커지며 양봉이면 **변동성 돌파 상승**으로 볼 수 있습니다."
    if "히스토그램 음수" in text:
        return "MACD가 아직 약세여도 **하락 속도가 느려지는** 구간으로, 반등·전환을 준비하는 신호로 봅니다."

    if text.startswith("[기술]") or text.startswith("[펀더멘털]"):
        return (
            "**기술적 점수**는 차트·거래량 지표만으로, **펀더멘털 점수**는 매출·이익·재무건전성·밸류에이션으로 각각 계산합니다. "
            "그래서 이 줄은 두 점수를 나란히 보여 주며, 아래 **종합 점수**는 둘을 반반 반영(또는 재무 데이터 없을 때는 기술만)해 만듭니다."
        )

    if " YoY " in text:
        label = text.split(" YoY ")[0]
        return (
            f"**{label}**은 회사 실적 항목이고, **YoY(Year over Year)** 는 전년 같은 기간 대비 몇 % 변했는지를 뜻합니다. "
            f"그래서 이 문장은 ‘{label}이 전년보다 얼마나 늘거나 줄었는지’를 보고, "
            "성장이면 가점·큰 감소면 감점·경고로 반영했다는 뜻입니다."
        )

    if text.startswith("EPS 성장"):
        return (
            "**EPS(주당순이익)**는 발행 주식 1주당 벌어들인 이익입니다. "
            "그래서 EPS 성장률이 높으면 이익이 늘고 있다는 뜻으로 가점, "
            "크게 줄면 감점·경고로 반영합니다."
        )

    if "Forward EPS" in text or "Trailing EPS" in text:
        return (
            "**Trailing EPS**는 최근 12개월 실적 기준 주당이익이고, "
            "**Forward EPS**는 앞으로 12개월 예상 주당이익입니다. "
            "그래서 Forward가 Trailing보다 크면 ‘앞으로 실적이 좋아질 것으로 기대’한다는 신호로 봅니다."
        )

    if text.startswith("영업이익률"):
        return (
            "**영업이익률**은 매출 중 본업에서 남는 이익의 비율(%)입니다. "
            "그래서 높을수록 본업 수익성이 좋고, 0% 아래면 본업 적자라는 뜻입니다."
        )

    if text.startswith("ROE "):
        return (
            "**ROE(자기자본이익률)**는 주주 돈으로 얼마나 효율적으로 이익을 냈는지 보는 지표(%)입니다. "
            "그래서 ROE가 높으면 경영 효율이 좋은 편, 너무 낮으면 수익성이 약한 편으로 봅니다."
        )

    if "부채비율(D/E)" in text:
        return (
            "**부채비율(D/E)**는 부채를 자기자본으로 나눈 값으로, 숫자가 클수록 빚 부담이 큽니다. "
            "그래서 너무 높으면 금리·경기 악화 시 부담이 커질 수 있어 감점·경고로 반영합니다."
        )

    if text.startswith("유동비율"):
        return (
            "**유동비율**은 단기 부채를 갚을 수 있는 단기 자산 비율입니다. "
            "1 미만이면 단기 자금 압박이 있을 수 있어 주의, 1.5 이상이면 여유가 있는 편입니다."
        )

    if "잉여현금흐름(FCF)" in text or "FCF" in text:
        return (
            "**FCF(잉여현금흐름)**는 회사가 투자·운영 후 실제로 남는 현금입니다. "
            "그래서 양수면 배당·성장투자 여력이 있고, 음수면 현금이 부족할 수 있어 주의합니다."
        )

    if text.startswith("PER "):
        return (
            "**PER(주가수익비율)**는 주가를 주당순이익(EPS)으로 나눈 값으로, "
            "‘이익 대비 주가가 비싼지·싼지’를 봅니다. "
            "그래서 너무 높으면 고평가 우려, 적정 구간이면 부담이 덜하다고 봅니다."
        )

    if text.startswith("PEG "):
        return (
            "**PEG**는 PER을 이익 성장률로 나눈 값으로, "
            "‘성장 대비 가격이 비싼지’를 봅니다. "
            "그래서 1 근처면 성장 대비 가격이 합리적인 편, 2.5 초과면 부담이 큰 편으로 봅니다."
        )

    if text.startswith("PBR "):
        return (
            "**PBR(주가순자산비율)**는 주가를 주당순자산(BPS)으로 나눈 값입니다. "
            "그래서 낮으면 자산가치 대비 주가가 싼 편, 너무 높으면 기대가 크게 반영된 편으로 봅니다."
        )

    return None


def _history_to_dataframe(history: dict[str, list[tuple[str, float]]]) -> pd.DataFrame:
    """연간/분기 실적 추이를 표 형태로 변환한다."""
    rows: list[dict] = []
    for metric, periods in history.items():
        for period, value in periods:
            rows.append({"구분": metric, "기간": period, "금액": value, "금액(표시)": _fmt_large_static(value)})
    return pd.DataFrame(rows)


def _fmt_large_static(value: float) -> str:
    abs_v = abs(value)
    if abs_v >= 1e12:
        return f"{value / 1e12:.2f}조"
    if abs_v >= 1e8:
        return f"{value / 1e8:.2f}억"
    if abs_v >= 1e6:
        return f"{value / 1e6:.2f}M"
    return f"{value:,.0f}"


def _render_fundamental_report(fundamental_result: dict) -> None:
    """펀더멘털 해석 본문(실적 추이 + 영역별 분석)을 렌더링한다."""
    report = fundamental_result.get("report")
    if not report:
        st.warning("펀더멘털 해석을 생성할 데이터가 부족합니다.", icon="⚠️")
        return

    st.markdown(report["overview"])
    st.markdown(f"**종합 소견:** {report['verdict']}")

    annual = report.get("annual_history") or {}
    if annual and any(annual.values()):
        st.markdown("##### 연간 실적 추이 (매출·영업이익·순이익)")
        hist_df = _history_to_dataframe(annual)
        if not hist_df.empty:
            st.dataframe(
                hist_df.pivot_table(index="기간", columns="구분", values="금액(표시)", aggfunc="first"),
                use_container_width=True,
            )
            fig = go.Figure()
            for metric in hist_df["구분"].unique():
                sub = hist_df[hist_df["구분"] == metric].sort_values("기간")
                fig.add_trace(
                    go.Bar(
                        x=sub["기간"],
                        y=sub["금액"],
                        name=metric,
                    )
                )
            fig.update_layout(
                barmode="group",
                height=360,
                margin=dict(l=10, r=10, t=40, b=10),
                yaxis_title="금액",
            )
            st.plotly_chart(fig, use_container_width=True)

    quarterly = report.get("quarterly_history") or {}
    if quarterly and any(quarterly.values()):
        with st.expander("분기 실적 추이 보기", expanded=False):
            q_df = _history_to_dataframe(quarterly)
            if not q_df.empty:
                st.dataframe(
                    q_df.pivot_table(index="기간", columns="구분", values="금액(표시)", aggfunc="first"),
                    use_container_width=True,
                )

    st.markdown("##### 영역별 상세 해석")
    for section in report.get("sections", []):
        st.markdown(f"**{section['title']}**")
        st.caption(section["summary"])
        for detail in section.get("details", []):
            st.markdown(f"- {detail}")

    metrics = fundamental_result.get("metrics") or {}
    if metrics:
        with st.expander("주요 지표 숫자 한눈에 보기", expanded=False):
            st.dataframe(
                pd.DataFrame([{"지표": k, "값": v} for k, v in metrics.items()]),
                use_container_width=True,
                hide_index=True,
            )


def _render_recommendation_block(
    title: str,
    recommendation: str,
    score: int,
    reasons: list[str],
    cautions: list[str],
    *,
    empty_reason_msg: str = "명확한 신호가 부족합니다.",
) -> None:
    """추천 카드 + 근거·주의사항 블록을 렌더링한다."""
    st.markdown(f"#### {title}")
    st.markdown(
        _signal_cards_html(recommendation=recommendation, score=score),
        unsafe_allow_html=True,
    )
    if recommendation in _RECOMMENDATION_EXPLANATIONS:
        with st.expander("추천 등급이 무슨 뜻인가요?", expanded=False):
            st.write(_RECOMMENDATION_EXPLANATIONS[recommendation])

    st.markdown("**근거**")
    if reasons:
        for reason in reasons:
            _render_analysis_line(reason)
    else:
        _render_analysis_line(empty_reason_msg)

    if cautions:
        st.markdown("**주의사항**")
        for caution in cautions:
            _render_analysis_line(caution)


def _render_analysis_line(text: str, *, expander_label: str = "쉬운 설명 보기") -> None:
    """분석 한 줄 + 접을 수 있는 설명란을 렌더링한다."""
    st.markdown(f"- {text}")
    explanation = _lookup_signal_explanation(text)
    if explanation:
        with st.expander(expander_label, expanded=False):
            st.write(explanation)


def _watchlist_display_name(ticker: str) -> str:
    """관심종목 저장용 표시 이름."""
    if is_kr_yahoo_ticker(ticker):
        return name_for_ticker(ticker) or ticker
    return ticker


def _try_watchlist_add(query: str, kind: str | None, *, ticker: str | None = None) -> tuple[bool, str]:
    """티커를 해석해 관심종목에 추가한다."""
    if ticker:
        label = _watchlist_display_name(ticker)
        return watchlist_add_item(ticker=ticker, name=label, query=query or label)
    if not query:
        return False, "종목을 먼저 입력하세요."
    with st.spinner("종목 확인 중..."):
        resolved, _ = _resolve_ticker(query=query, kind=kind or "name")
    if resolved is None:
        return False, "종목을 찾지 못해 관심종목에 넣지 못했습니다."
    label = _watchlist_display_name(resolved)
    return watchlist_add_item(ticker=resolved, name=label, query=query)


def _render_watchlist_sidebar(
    query: str,
    kind: str | None,
    *,
    active_ticker: str | None = None,
) -> None:
    """사이드바: 관심종목 목록·추가·삭제·빠른 열기."""
    st.sidebar.markdown("### ⭐ 관심종목")
    st.sidebar.caption("브라우저를 닫아도 `watchlist.json`에 저장됩니다.")

    if st.session_state.pop("_wl_add_from_input", False):
        ok, msg = _try_watchlist_add(query, kind)
        if ok:
            st.sidebar.success(msg)
        else:
            st.sidebar.warning(msg)

    if active_ticker and st.session_state.pop("_wl_add_from_active", False):
        ok, msg = _try_watchlist_add(query, kind, ticker=active_ticker)
        if ok:
            st.sidebar.success(msg)
        else:
            st.sidebar.warning(msg)

    add_disabled = not query and not active_ticker
    if st.sidebar.button(
        "입력 종목 추가",
        use_container_width=True,
        disabled=not query,
        help="위 검색창에 적은 종목을 관심종목에 저장합니다.",
    ):
        st.session_state["_wl_add_from_input"] = True
        st.rerun()

    if active_ticker:
        active_label = _watchlist_display_name(active_ticker)
        if st.sidebar.button(
            f"「{active_label}」 추가",
            use_container_width=True,
            help="지금 분석 중인 종목을 관심종목에 저장합니다.",
        ):
            st.session_state["_wl_add_from_active"] = True
            st.rerun()

    st.sidebar.divider()
    items = load_watchlist()
    if not items:
        st.sidebar.info("저장된 관심종목이 없습니다.")
        return

    st.sidebar.caption(f"총 **{len(items)}**개")
    for idx, item in enumerate(items):
        ticker = str(item.get("ticker", ""))
        name = (item.get("name") or "").strip() or ticker

        st.sidebar.markdown(f"**{idx + 1}. {name}**")
        st.sidebar.caption(ticker)
        c_open, c_run, c_del = st.sidebar.columns([1, 1, 1])
        with c_open:
            if st.button("열기", key=f"wl_open_{ticker}", use_container_width=True):
                st.session_state["stock_query"] = query_for_item(item)
                st.rerun()
        with c_run:
            if st.button("분석", key=f"wl_run_{ticker}", use_container_width=True):
                st.session_state["stock_query"] = query_for_item(item)
                st.session_state["_force_analyze"] = True
                st.rerun()
        with c_del:
            if st.button("삭제", key=f"wl_del_{ticker}", use_container_width=True):
                st.session_state["_wl_remove_ticker"] = ticker
                st.rerun()

    remove_ticker = st.session_state.pop("_wl_remove_ticker", None)
    if remove_ticker:
        ok, msg = watchlist_remove_item(remove_ticker)
        if ok:
            st.sidebar.success(msg)
        else:
            st.sidebar.warning(msg)
        st.rerun()


st.set_page_config(page_title="주식 종합 분석기", page_icon="📈", layout="centered")
st.title("주식 종합 분석기")
st.caption(
    "차트(기술적 분석)와 재무·실적(펀더멘털)을 함께 반영해 매수·매도 의견을 제시합니다. "
    "왼쪽 사이드바 **「매수 시그널 스크리너」** 에서 코스피·코스닥·나스닥 전종목 스캔도 할 수 있습니다."
)

if st.session_state.get("_signal_engine_version") != SIGNAL_ENGINE_VERSION:
    st.session_state["_signal_engine_version"] = SIGNAL_ENGINE_VERSION
    if st.session_state.get("analysis_result"):
        st.session_state.pop("analysis_result", None)

if "stock_query" not in st.session_state:
    st.session_state["stock_query"] = ""

st.text_input(
    "주식 이름 또는 티커",
    placeholder="예: AAPL, TSLA, 삼성전자, 005930.KS",
    key="stock_query",
)

query = _normalize_input(st.session_state.get("stock_query", ""))
kind = _classify_query(query) if query else None

_active_ticker = (
    st.session_state.get("analysis_result", {}).get("ticker")
    if st.session_state.get("analysis_result", {}).get("query") == query
    else None
)
_render_watchlist_sidebar(query, kind, active_ticker=_active_ticker)


def _config_fingerprint(cfg: AnalysisConfig, query_text: str) -> str:
    return (
        f"{query_text}|{cfg.period}|{cfg.interval}|{cfg.sma_fast}|{cfg.sma_slow}|"
        f"{cfg.ema_fast}|{cfg.ema_slow}|{cfg.rsi_window}|{cfg.show_volume}"
    )


with st.expander("옵션", expanded=False):
    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        period = st.selectbox(
            "기간(period)",
            list(_PERIOD_INTERVAL_OPTIONS.keys()),
            index=3,
            key="opt_period",
        )
        with st.expander("기간이란?", expanded=False):
            st.markdown(_OPTION_HELP["period"])
    with c2:
        interval_choices = allowed_intervals_for_period(period)
        if st.session_state.get("opt_interval") not in interval_choices:
            st.session_state["opt_interval"] = interval_choices[0]
        interval = st.selectbox(
            "간격(interval)",
            interval_choices,
            key="opt_interval",
        )
        with st.expander("간격이란?", expanded=False):
            st.markdown(_OPTION_HELP["interval"])
    with c3:
        show_volume = st.checkbox("거래량 표시", value=True, key="opt_show_volume")
        with st.expander("거래량 표시란?", expanded=False):
            st.markdown(_OPTION_HELP["volume"])

    d1, d2, d3 = st.columns([1, 1, 1])
    with d1:
        sma_fast = st.number_input("SMA 빠름", min_value=2, max_value=200, value=20, step=1, key="opt_sma_fast")
        ema_fast = st.number_input("EMA 빠름", min_value=2, max_value=200, value=12, step=1, key="opt_ema_fast")
        with st.expander("SMA / EMA 빠름·느림이란?", expanded=False):
            st.markdown(_OPTION_HELP["sma"])
            st.markdown(_OPTION_HELP["ema"])
    with d2:
        sma_slow = st.number_input("SMA 느림", min_value=2, max_value=400, value=60, step=1, key="opt_sma_slow")
        ema_slow = st.number_input("EMA 느림", min_value=2, max_value=400, value=26, step=1, key="opt_ema_slow")
    with d3:
        rsi_window = st.number_input("RSI 기간", min_value=2, max_value=100, value=14, step=1, key="opt_rsi")
        with st.expander("RSI 기간이란?", expanded=False):
            st.markdown(_OPTION_HELP["rsi"])

    if int(sma_fast) >= int(sma_slow):
        st.warning("SMA 빠름은 SMA 느림보다 **작은 숫자**로 두는 것이 일반적입니다(예: 20 / 60).", icon="ℹ️")
    if int(ema_fast) >= int(ema_slow):
        st.warning("EMA 빠름은 EMA 느림보다 **작은 숫자**로 두는 것이 일반적입니다(예: 12 / 26).", icon="ℹ️")

config = AnalysisConfig(
    period=period,
    interval=interval,
    sma_fast=int(sma_fast),
    sma_slow=int(sma_slow),
    ema_fast=int(ema_fast),
    ema_slow=int(ema_slow),
    rsi_window=int(rsi_window),
    show_volume=bool(show_volume),
)

force_analyze = bool(st.session_state.pop("_force_analyze", False))

col1, col2, col3 = st.columns([1, 1, 2], vertical_alignment="center")
with col1:
    submitted = st.button("분석하기", type="primary", use_container_width=True, disabled=not query)
with col2:
    add_main_disabled = not query and not _active_ticker
    if st.button(
        "⭐ 관심종목 추가",
        use_container_width=True,
        disabled=add_main_disabled,
        help="입력한 종목 또는 방금 분석한 종목을 저장합니다.",
    ):
        if _active_ticker:
            st.session_state["_wl_add_from_active"] = True
        else:
            st.session_state["_wl_add_from_input"] = True
        st.rerun()
with col3:
    if kind:
        st.info(f"자동 판별: **{kind}**", icon="🔎")

submitted = submitted or force_analyze

# 종목 입력이 바뀌면 이전 분석 결과 초기화
if (
    st.session_state.get("analysis_result")
    and query
    and st.session_state["analysis_result"].get("query") != query
):
    st.session_state.pop("analysis_result", None)

# 옵션만 바꾸고 버튼을 안 눌렀을 때: 이전 결과 유지 + 안내
if (
    not submitted
    and st.session_state.get("analysis_result")
    and st.session_state.get("analysis_result", {}).get("query") == query
    and st.session_state.get("analysis_result", {}).get("fingerprint")
    != _config_fingerprint(config, query)
):
    st.info("기간·간격·지표 설정이 변경되었습니다. **분석하기**를 다시 눌러 새 설정으로 분석하세요.", icon="ℹ️")

if submitted and query:
    with st.spinner("종목을 찾는 중..."):
        ticker, tried = _resolve_ticker(query=query, kind=kind or "name")

    if ticker is None:
        st.error("종목명/티커를 찾지 못했습니다. 철자를 확인하거나 티커(예: `005930.KS`)로 입력해 보세요.", icon="❌")
        if kind == "name":
            suggestions = search_kr_tickers_by_name(query, limit=10)
            if suggestions:
                st.markdown("**KRX 종목명 검색 결과 (비슷한 종목)**")
                for item in suggestions:
                    st.write(f"- **{item['name']}** → `{item['ticker']}` ({item['market']})")
        st.session_state.pop("analysis_result", None)
        st.stop()

    with st.spinner(f"`{ticker}` 가격 데이터 조회 중 ({config.period}, {config.interval})..."):
        df, fetch_err = _fetch_ohlcv_for_analysis(ticker, config.period, config.interval)

    if fetch_err or df.empty:
        st.error(fetch_err or "가격 데이터를 가져오지 못했습니다.", icon="❌")
        st.caption(f"조회 시도 티커: `{ticker}` · 기간 `{config.period}` · 간격 `{config.interval}`")
        st.session_state.pop("analysis_result", None)
        st.stop()

    close = df["Close"].astype(float)
    work = df.copy()
    work["SMA_FAST"] = close.rolling(window=config.sma_fast).mean()
    work["SMA_SLOW"] = close.rolling(window=config.sma_slow).mean()
    work["EMA_FAST"] = _ema(close, config.ema_fast)
    work["EMA_SLOW"] = _ema(close, config.ema_slow)
    work["RSI"] = _rsi(close, window=config.rsi_window)
    macd_line, signal_line, hist = _macd(close, fast=config.ema_fast, slow=config.ema_slow, signal=9)
    work["MACD"] = macd_line
    work["MACD_SIGNAL"] = signal_line
    work["MACD_HIST"] = hist

    signal_input_df = pd.DataFrame(
        {
            "open": work["Open"].astype(float),
            "high": work["High"].astype(float),
            "low": work["Low"].astype(float),
            "close": work["Close"].astype(float),
            "volume": work["Volume"].astype(float) if "Volume" in work.columns else 0.0,
        },
        index=work.index,
    )

    signal_result: dict | None = None
    signal_error: str | None = None
    fundamental_result: dict | None = None
    combined_result: dict | None = None
    try:
        importlib.reload(_main_module)
        from main import analyze_signals as _analyze_signals, combine_analysis as _combine_analysis

        signal_result = _analyze_signals(
            signal_input_df,
            sma_fast=config.sma_fast,
            sma_slow=config.sma_slow,
        )
    except Exception as exc:
        signal_error = str(exc)

    if signal_result is not None:
        with st.spinner("재무·실적 데이터를 가져오는 중..."):
            fundamental_result = analyze_fundamentals(ticker)
        combined_result = _combine_analysis(signal_result, fundamental_result)

    st.session_state["analysis_result"] = {
        "query": query,
        "kind": kind,
        "ticker": ticker,
        "df": work,
        "config": config,
        "fingerprint": _config_fingerprint(config, query),
        "engine_version": SIGNAL_ENGINE_VERSION,
        "signal_result": signal_result,
        "signal_error": signal_error,
        "fundamental_result": fundamental_result,
        "combined_result": combined_result,
    }

_result = st.session_state.get("analysis_result")
if _result and _result.get("query") == query:
    if _result.get("engine_version") != SIGNAL_ENGINE_VERSION:
        st.session_state.pop("analysis_result", None)
        st.stop()
    ticker = _result["ticker"]
    df = _result["df"]
    config = _result["config"]
    kind = _result.get("kind") or kind
    signal_result = _result.get("signal_result")
    signal_error = _result.get("signal_error")
    fundamental_result = _result.get("fundamental_result")
    combined_result = _result.get("combined_result")

    price_source = (
        "KRX 일봉 (FinanceDataReader)"
        if config.interval == "1d" and is_kr_yahoo_ticker(ticker)
        else "Yahoo Finance"
    )
    st.caption(
        f"분석 조건: **기간 `{config.period}`** · **간격 `{config.interval}`** · "
        f"데이터 **{len(df)}**개 봉 · SMA{config.sma_fast}/{config.sma_slow} · "
        f"EMA{config.ema_fast}/{config.ema_slow} · RSI{config.rsi_window} · "
        f"가격 출처 **{price_source}**"
    )
    if is_kr_yahoo_ticker(ticker) and config.interval != "1d":
        st.caption(
            "한국 종목 **시간봉**은 Yahoo 기준입니다. 표시 종가는 **해당 봉의 종가**이며, "
            "네이버·KRX **당일 일봉 종가**와 숫자가 다를 수 있습니다. 일봉 종가 비교는 **간격 `1d`** 로 보세요."
        )

    if kind == "name":
        matched = name_for_ticker(ticker) or ticker
        msg_col, btn_col = st.columns([4, 1])
        with msg_col:
            st.success(f"**{matched}** → 티커 `{ticker}` 로 조회했습니다.", icon="✅")
        with btn_col:
            if st.button("⭐ 추가", key="wl_add_inline", use_container_width=True):
                ok, msg = _try_watchlist_add(query, kind, ticker=ticker)
                if ok:
                    st.success(msg, icon="✅")
                else:
                    st.warning(msg, icon="⚠️")
        alts = search_kr_tickers_by_name(query, limit=5)
        if len(alts) > 1:
            others = [f"{a['name']} (`{a['ticker']}`)" for a in alts[1:4]]
            st.caption("비슷한 다른 종목: " + " · ".join(others))
    else:
        label = _watchlist_display_name(ticker)
        cap_col, cap_btn = st.columns([4, 1])
        with cap_col:
            st.caption(f"조회 종목: **{label}** · `{ticker}`")
        with cap_btn:
            if st.button("⭐ 추가", key="wl_add_inline_ticker", use_container_width=True):
                ok, msg = _try_watchlist_add(query, kind, ticker=ticker)
                if ok:
                    st.success(msg, icon="✅")
                else:
                    st.warning(msg, icon="⚠️")

    st.subheader(f"{ticker} 차트")
    fig = build_candlestick(df, title=f"{ticker} ({config.period}, {config.interval})")
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA_FAST"], name=f"SMA{config.sma_fast}", line=dict(width=1)))
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA_SLOW"], name=f"SMA{config.sma_slow}", line=dict(width=1)))
    fig.add_trace(go.Scatter(x=df.index, y=df["EMA_FAST"], name=f"EMA{config.ema_fast}", line=dict(width=1, dash="dot")))
    fig.add_trace(go.Scatter(x=df.index, y=df["EMA_SLOW"], name=f"EMA{config.ema_slow}", line=dict(width=1, dash="dot")))
    st.plotly_chart(fig, use_container_width=True)

    if config.show_volume and "Volume" in df.columns:
        v = go.Figure()
        v.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume"))
        v.update_layout(height=240, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(v, use_container_width=True)

    a1, a2, a3 = st.columns([1, 1, 1])
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else last
    unit = _currency_unit_for_ticker(ticker)
    last_close = float(last["Close"])
    prev_close = float(prev["Close"])
    change = last_close - prev_close
    change_pct = (change / prev_close) * 100 if prev_close else 0.0
    close_label = "종가" if config.interval == "1d" else f"종가 ({config.interval} 봉)"
    a1.metric(
        close_label,
        _format_price_by_unit(last_close, unit),
        f"{_format_change_by_unit(change, unit)} ({change_pct:+.2f}%)",
    )
    a2.metric("RSI", f"{float(last['RSI']):.2f}" if pd.notna(last["RSI"]) else "N/A")
    a3.metric("MACD Hist", f"{float(last['MACD_HIST']):.4f}" if pd.notna(last["MACD_HIST"]) else "N/A")

    st.subheader("펀더멘털 분석 (재무·실적)")
    if fundamental_result and fundamental_result.get("data_available") and fundamental_result.get("report"):
        _render_fundamental_report(fundamental_result)
        with st.expander("펀더멘털 점수·매매 의견 (참고)", expanded=False):
            _render_recommendation_block(
                title="펀더멘털 점수 요약",
                recommendation=fundamental_result["recommendation"],
                score=int(fundamental_result["fundamental_score"]),
                reasons=fundamental_result["reasons"],
                cautions=fundamental_result["cautions"],
                empty_reason_msg="펀더멘털 점수 근거가 부족합니다.",
            )
    elif fundamental_result:
        st.warning(
            "재무제표·EPS·PER 등 데이터를 충분히 가져오지 못했습니다. "
            "한국 종목은 공시 시차·yfinance 제한으로 일부만 표시될 수 있습니다.",
            icon="⚠️",
        )
        if fundamental_result.get("cautions"):
            for caution in fundamental_result["cautions"]:
                st.write(f"- {caution}")

    with st.expander("매수·매도 추천은 어떤 기준인가요?", expanded=False):
        st.markdown("### 종합 추천")
        st.write(
            "기술적 분석(차트)과 펀더멘털 분석(재무·실적) 점수를 **각 50%** 반영해 "
            "**종합 점수(combined_score)** 를 만든 뒤, 아래 구간으로 등급을 정합니다. "
            "재무 데이터가 없으면 기술적 분석만 100% 사용합니다."
        )
        st.markdown(TECHNICAL_SCORING_CRITERIA)
        st.markdown(FUNDAMENTAL_SCORING_CRITERIA)
        st.caption("※ 자동 분석 결과이며 투자 자문이 아닙니다. 최종 판단은 본인 책임입니다.")

    st.subheader("종합 매매 추천")
    if signal_error:
        st.warning(f"추천 엔진 계산 실패: {signal_error}", icon="⚠️")
    elif combined_result is not None and signal_result is not None:
        st.info(combined_result["weight_note"], icon="⚖️")
        fwd = int(signal_result.get("forward_score", 0))
        fwd_rec = signal_result.get("forward_recommendation", "HOLD")
        sma_f = signal_result.get("sma_fast", config.sma_fast)
        sma_s = signal_result.get("sma_slow", config.sma_slow)
        st.caption(
            f"차트 SMA **{sma_f}/{sma_s}** 기준 · 이동평균·돌파 **전환·모멘텀** 점수 **{fwd:+d}** "
            f"→ 단기 전망 등급 **{fwd_rec}** (종합 등급과 다를 수 있음)"
        )
        _render_recommendation_block(
            title="종합 (기술 + 펀더멘털)",
            recommendation=combined_result["recommendation"],
            score=int(combined_result["combined_score"]),
            reasons=combined_result["reasons"],
            cautions=combined_result["cautions"],
            empty_reason_msg="종합 근거가 부족합니다.",
        )

        with st.expander("기술적 분석 상세", expanded=False):
            _render_recommendation_block(
                title="기술적 (차트·거래량)",
                recommendation=signal_result["recommendation"],
                score=int(signal_result["signal_score"]),
                reasons=signal_result["reasons"],
                cautions=signal_result["cautions"],
            )

        st.markdown("**리스크 관리 제안 (차트·ATR 기준)**")
        unit = _currency_unit_for_ticker(ticker)
        risk_lines = [
            ("Long 손절가", _format_price_by_unit(combined_result["suggested_stop_loss_long"], unit)),
            ("Long 목표가", _format_price_by_unit(combined_result["suggested_take_profit_long"], unit)),
            ("Short 손절가", _format_price_by_unit(combined_result["suggested_stop_loss_short"], unit)),
            ("Short 목표가", _format_price_by_unit(combined_result["suggested_take_profit_short"], unit)),
        ]
        for label, price_text in risk_lines:
            st.markdown(f"- **{label}**: `{price_text}`")
            if label in _RISK_LINE_EXPLANATIONS:
                with st.expander("쉬운 설명 보기", expanded=False):
                    st.write(_RISK_LINE_EXPLANATIONS[label])

    st.subheader("간단 해석(규칙 기반)")
    notes: list[str] = []
    if pd.notna(last["RSI"]):
        if float(last["RSI"]) >= 70:
            notes.append("RSI가 70 이상 → 과열(과매수) 구간일 수 있음")
        elif float(last["RSI"]) <= 30:
            notes.append("RSI가 30 이하 → 침체(과매도) 구간일 수 있음")
    if pd.notna(last["SMA_FAST"]) and pd.notna(last["SMA_SLOW"]):
        if float(last["SMA_FAST"]) > float(last["SMA_SLOW"]):
            notes.append(f"SMA{config.sma_fast} > SMA{config.sma_slow} → 단기 추세가 상대적으로 강한 편")
        else:
            notes.append(f"SMA{config.sma_fast} < SMA{config.sma_slow} → 단기 추세가 상대적으로 약한 편")
    if pd.notna(last["MACD"]) and pd.notna(last["MACD_SIGNAL"]):
        if float(last["MACD"]) > float(last["MACD_SIGNAL"]):
            notes.append("MACD가 시그널 위 → 모멘텀 개선 신호일 수 있음")
        else:
            notes.append("MACD가 시그널 아래 → 모멘텀 둔화 신호일 수 있음")

    if notes:
        for n in notes:
            _render_analysis_line(n)
    else:
        _render_analysis_line("지표 계산을 위한 데이터가 아직 부족합니다. 기간을 늘려보세요.")

    with st.expander("원본 데이터(최근 30개)", expanded=False):
        st.dataframe(df.tail(30))

