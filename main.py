from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]

# app.py와 맞춰야 함 — 바뀌면 화면에 저장된 예전 분석 결과를 버림
SIGNAL_ENGINE_VERSION = "2026-06-predict-v6"


def _add_reason(reasons: list[str], text: str) -> None:
    """중복 없이 근거 문장을 추가한다."""
    if text not in reasons:
        reasons.append(text)


def validate_ohlcv(df: pd.DataFrame, *, min_rows: int = 30) -> None:
    """입력 DataFrame이 OHLCV 규격을 만족하는지 검증한다."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("입력은 pandas DataFrame이어야 합니다.")
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"필수 컬럼 누락: {missing}. 필요한 컬럼: {REQUIRED_COLUMNS}")
    if len(df) < min_rows:
        raise ValueError(f"지표 계산을 위해 최소 {min_rows}개 이상의 행이 필요합니다.")


def ema(series: pd.Series, period: int) -> pd.Series:
    """EMA 계산."""
    return series.ewm(span=period, adjust=False).mean()


def sma(series: pd.Series, period: int) -> pd.Series:
    """SMA(단순이동평균) 계산."""
    return series.rolling(period).mean()


def _approaching_bullish_ma_cross(
    fast: pd.Series,
    slow: pd.Series,
    *,
    lookback: int = 5,
    max_gap_pct: float = 4.0,
) -> tuple[bool, float | None]:
    """
    단기 이평이 장기 이평 아래이지만 간격이 좁아지며 상향 돌파가 임박한 패턴.
    Returns: (해당 여부, 장기선 대비 간격 %)
    """
    need = lookback + 3
    if len(fast) < need or len(slow) < need:
        return False, None

    f_now = float(fast.iloc[-1])
    s_now = float(slow.iloc[-1])
    if not np.isfinite(f_now) or not np.isfinite(s_now) or s_now <= 0:
        return False, None
    if f_now >= s_now:
        return False, None

    gap_now = (s_now - f_now) / s_now * 100.0
    if gap_now > max_gap_pct:
        return False, None

    f_lb = float(fast.iloc[-1 - lookback])
    s_lb = float(slow.iloc[-1 - lookback])
    if not np.isfinite(f_lb) or not np.isfinite(s_lb) or s_lb <= 0:
        return False, None
    gap_lb = (s_lb - f_lb) / s_lb * 100.0
    if gap_now >= gap_lb:
        return False, None

    if not (float(fast.iloc[-1]) > float(fast.iloc[-2])):
        return False, None

    return True, gap_now


def _approaching_bearish_ma_cross(
    fast: pd.Series,
    slow: pd.Series,
    *,
    lookback: int = 5,
    max_gap_pct: float = 4.0,
) -> tuple[bool, float | None]:
    """단기 이평이 장기 이평 위이지만 간격이 좁아지며 하향 이탈이 임박한 패턴."""
    need = lookback + 3
    if len(fast) < need or len(slow) < need:
        return False, None

    f_now = float(fast.iloc[-1])
    s_now = float(slow.iloc[-1])
    if not np.isfinite(f_now) or not np.isfinite(s_now) or s_now <= 0:
        return False, None
    if f_now <= s_now:
        return False, None

    gap_now = (f_now - s_now) / s_now * 100.0
    if gap_now > max_gap_pct:
        return False, None

    f_lb = float(fast.iloc[-1 - lookback])
    s_lb = float(slow.iloc[-1 - lookback])
    if not np.isfinite(f_lb) or not np.isfinite(s_lb) or s_lb <= 0:
        return False, None
    gap_lb = (f_lb - s_lb) / s_lb * 100.0
    if gap_now >= gap_lb:
        return False, None

    if not (float(fast.iloc[-1]) < float(fast.iloc[-2])):
        return False, None

    return True, gap_now


def _recent_ma_cross_up(fast: pd.Series, slow: pd.Series, *, within_bars: int = 8) -> bool:
    """최근 N봉 이내 단기선이 장기선을 상향 돌파했는지."""
    n = min(within_bars + 1, len(fast) - 1)
    for i in range(1, n + 1):
        f_now, s_now = float(fast.iloc[-i]), float(slow.iloc[-i])
        f_prev, s_prev = float(fast.iloc[-i - 1]), float(slow.iloc[-i - 1])
        if all(np.isfinite([f_now, s_now, f_prev, s_prev])) and f_prev <= s_prev < f_now:
            return True
    return False


def _recent_ma_cross_down(fast: pd.Series, slow: pd.Series, *, within_bars: int = 8) -> bool:
    """최근 N봉 이내 단기선이 장기선을 하향 이탈했는지."""
    n = min(within_bars + 1, len(fast) - 1)
    for i in range(1, n + 1):
        f_now, s_now = float(fast.iloc[-i]), float(slow.iloc[-i])
        f_prev, s_prev = float(fast.iloc[-i - 1]), float(slow.iloc[-i - 1])
        if all(np.isfinite([f_now, s_now, f_prev, s_prev])) and f_prev >= s_prev > f_now:
            return True
    return False


def _candle_bullish_engulfing(cur: pd.Series, prev: pd.Series) -> bool:
    """전일 음봉·당일 양봉, 당일 몸통이 전일을 감싸는 패턴."""
    o0, c0 = float(cur["open"]), float(cur["close"])
    o1, c1 = float(prev["open"]), float(prev["close"])
    if not all(np.isfinite([o0, c0, o1, c1])):
        return False
    return c1 < o1 and c0 > o0 and c0 >= o1 and o0 <= c1


def _candle_bearish_engulfing(cur: pd.Series, prev: pd.Series) -> bool:
    o0, c0 = float(cur["open"]), float(cur["close"])
    o1, c1 = float(prev["open"]), float(prev["close"])
    if not all(np.isfinite([o0, c0, o1, c1])):
        return False
    return c1 > o1 and c0 < o0 and c0 <= o1 and o0 >= c1


def _candle_hammer(cur: pd.Series) -> bool:
    """긴 아래꼬리(지지 반등 캔들)."""
    o, h, l, c = float(cur["open"]), float(cur["high"]), float(cur["low"]), float(cur["close"])
    if not all(np.isfinite([o, h, l, c])) or h <= l:
        return False
    body = abs(c - o)
    lower = min(o, c) - l
    upper = h - max(o, c)
    if body <= 0:
        return False
    return lower >= 2.0 * body and upper <= body * 1.2 and c >= (o + l) / 2


def _candle_shooting_star(cur: pd.Series) -> bool:
    """긴 윗꼬리(저항 거부 캔들)."""
    o, h, l, c = float(cur["open"]), float(cur["high"]), float(cur["low"]), float(cur["close"])
    if not all(np.isfinite([o, h, l, c])) or h <= l:
        return False
    body = abs(c - o)
    upper = h - max(o, c)
    lower = min(o, c) - l
    if body <= 0:
        return False
    return upper >= 2.0 * body and lower <= body * 1.2 and c <= (h + min(o, c)) / 2


def _higher_lows(lows: pd.Series, *, spans: tuple[int, ...] = (3, 6, 9)) -> bool:
    """저점이 단계적으로 높아지는지(상승 스윙)."""
    if len(lows) <= max(spans):
        return False
    vals = [float(lows.iloc[-s]) for s in spans]
    return all(np.isfinite(v) for v in vals) and vals[0] > vals[1] > vals[2]


def _lower_highs(highs: pd.Series, *, spans: tuple[int, ...] = (3, 6, 9)) -> bool:
    vals = [float(highs.iloc[-s]) for s in spans]
    return all(np.isfinite(v) for v in vals) and vals[0] < vals[1] < vals[2]


def _rsi_bullish_divergence(data: pd.DataFrame, *, lookback: int = 14) -> bool:
    """가격 저점은 비슷·약간 낮은데 RSI 저점은 높아지는 완화 다이버전스."""
    if len(data) < lookback + 2:
        return False
    window = data.iloc[-lookback:]
    lows = window["low"].astype(float)
    rsis = window["rsi14"].astype(float)
    if lows.isna().any() or rsis.isna().any():
        return False
    i1 = int(lows.idxmin() if hasattr(lows.idxmin(), "__int__") else lows.values.argmin())
    # compare first half min vs second half min
    mid = len(window) // 2
    low_first = float(lows.iloc[:mid].min())
    low_second = float(lows.iloc[mid:].min())
    rsi_first = float(rsis.iloc[:mid].min())
    rsi_second = float(rsis.iloc[mid:].min())
    if not all(np.isfinite([low_first, low_second, rsi_first, rsi_second])):
        return False
    return low_second <= low_first * 1.01 and rsi_second > rsi_first + 3.0


def _rsi_bearish_divergence(data: pd.DataFrame, *, lookback: int = 14) -> bool:
    """가격 고점은 비슷·약간 높은데 RSI 고점은 낮아지는 완화 다이버전스."""
    if len(data) < lookback + 2:
        return False
    window = data.iloc[-lookback:]
    highs = window["high"].astype(float)
    rsis = window["rsi14"].astype(float)
    if highs.isna().any() or rsis.isna().any():
        return False
    mid = len(window) // 2
    high_first = float(highs.iloc[:mid].max())
    high_second = float(highs.iloc[mid:].max())
    rsi_first = float(rsis.iloc[:mid].max())
    rsi_second = float(rsis.iloc[mid:].max())
    if not all(np.isfinite([high_first, high_second, rsi_first, rsi_second])):
        return False
    return high_second >= high_first * 0.99 and rsi_second < rsi_first - 3.0


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """RSI(와일더 방식) 계산."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD 라인/시그널/히스토그램 계산."""
    macd_line = ema(series, fast) - ema(series, slow)
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def true_range(df: pd.DataFrame) -> pd.Series:
    """True Range 계산."""
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """ATR 계산."""
    tr = true_range(df)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def adx_di(df: pd.DataFrame, period: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    """ADX, +DI, -DI 계산."""
    high_diff = df["high"].diff()
    low_diff = -df["low"].diff()

    plus_dm = np.where((high_diff > low_diff) & (high_diff > 0), high_diff, 0.0)
    minus_dm = np.where((low_diff > high_diff) & (low_diff > 0), low_diff, 0.0)

    tr = true_range(df)
    atr_value = tr.ewm(alpha=1 / period, adjust=False).mean()

    plus_dm_smooth = pd.Series(plus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean()
    minus_dm_smooth = pd.Series(minus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean()

    plus_di = 100 * (plus_dm_smooth / atr_value.replace(0, np.nan))
    minus_di = 100 * (minus_dm_smooth / atr_value.replace(0, np.nan))

    dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    adx_value = dx.ewm(alpha=1 / period, adjust=False).mean()
    return adx_value, plus_di, minus_di


def bollinger_bands(series: pd.Series, period: int = 20, std_mult: float = 2.0) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """볼린저 밴드 상단/중앙/하단 및 밴드폭 계산."""
    mid = series.rolling(period).mean()
    std = series.rolling(period).std(ddof=0)
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    width = ((upper - lower) / mid.replace(0, np.nan)) * 100
    return upper, mid, lower, width


def obv(df: pd.DataFrame) -> pd.Series:
    """OBV 계산."""
    direction = np.sign(df["close"].diff().fillna(0.0))
    signed_volume = direction * df["volume"]
    return signed_volume.cumsum()


def add_indicators(df: pd.DataFrame, *, sma_fast: int = 20, sma_slow: int = 60) -> pd.DataFrame:
    """요구된 모든 보조지표를 DataFrame에 추가."""
    out = df.copy()
    out["sma_fast"] = sma(out["close"], sma_fast)
    out["sma_slow"] = sma(out["close"], sma_slow)
    out["ema20"] = ema(out["close"], 20)
    out["ema50"] = ema(out["close"], 50)
    out["ema200"] = ema(out["close"], 200)
    out["rsi14"] = rsi(out["close"], 14)

    out["macd"], out["macd_signal"], out["macd_hist"] = macd(out["close"], 12, 26, 9)
    out["atr14"] = atr(out, 14)
    out["adx14"], out["plus_di14"], out["minus_di14"] = adx_di(out, 14)
    out["bb_upper"], out["bb_mid"], out["bb_lower"], out["bb_width"] = bollinger_bands(out["close"], 20, 2.0)
    out["obv"] = obv(out)
    out["obv_ma20"] = out["obv"].rolling(20).mean()

    out["high_20"] = out["high"].rolling(20).max().shift(1)
    out["low_20"] = out["low"].rolling(20).min().shift(1)
    out["volume_ma20"] = out["volume"].rolling(20).mean()
    out["bb_width_ma20"] = out["bb_width"].rolling(20).mean()
    return out


def score_to_recommendation(score: int) -> str:
    """최종 점수를 추천 구간 문자열로 변환."""
    if score >= 7:
        return "STRONG_BUY"
    if score >= 4:
        return "BUY"
    if score >= 1:
        return "WEAK_BUY"
    if score == 0:
        return "HOLD"
    if -3 <= score <= -1:
        return "WEAK_SELL"
    if -6 <= score <= -4:
        return "SELL"
    return "STRONG_SELL"


def analyze_signals(
    df: pd.DataFrame,
    *,
    sma_fast: int = 20,
    sma_slow: int = 60,
) -> dict:
    """
    최신 데이터 1개 행 기준으로 매수/매도/관망 추천을 생성한다.
    sma_fast·sma_slow는 차트 옵션과 맞춘 단기·장기 SMA 기간이다.

    Returns:
        {
          close, signal_score, recommendation, forward_score, forward_recommendation,
          reasons, cautions, sma_fast, sma_slow, ...
        }
    """
    sma_fast = max(2, int(sma_fast))
    sma_slow = max(sma_fast + 1, int(sma_slow))
    validate_ohlcv(df, min_rows=max(30, sma_slow + 5))
    data = add_indicators(df, sma_fast=sma_fast, sma_slow=sma_slow)
    latest = data.iloc[-1]
    prev = data.iloc[-2]
    prev2 = data.iloc[-3]

    score = 0
    forward_score = 0
    reasons: list[str] = []
    cautions: list[str] = []

    def _add_forward(points: int, text: str) -> None:
        nonlocal score, forward_score
        score += points
        forward_score += points
        _add_reason(reasons, text)

    # 1) 추세
    if latest["close"] > latest["ema20"] > latest["ema50"] > latest["ema200"]:
        score += 3
        reasons.append("강한 상승 배열: close > EMA20 > EMA50 > EMA200")
    elif latest["close"] < latest["ema20"] < latest["ema50"] < latest["ema200"]:
        score -= 3
        reasons.append("강한 하락 배열: close < EMA20 < EMA50 < EMA200")

    # 2) EMA20 기울기 (최근 3구간)
    if latest["ema20"] > prev["ema20"] > prev2["ema20"]:
        score += 1
        reasons.append("EMA20이 최근 3구간 연속 상승")
    elif latest["ema20"] < prev["ema20"] < prev2["ema20"]:
        score -= 1
        reasons.append("EMA20이 최근 3구간 연속 하락")

    # 3) 추세 강도 (ADX + DI)
    if latest["adx14"] >= 25 and latest["plus_di14"] > latest["minus_di14"]:
        score += 2
        reasons.append("ADX>=25 +DI 우위: 상승 추세 강함")
    elif latest["adx14"] >= 25 and latest["plus_di14"] < latest["minus_di14"]:
        score -= 2
        reasons.append("ADX>=25 -DI 우위: 하락 추세 강함")

    # 4) 모멘텀 (MACD)
    if latest["macd"] > latest["macd_signal"] and latest["macd_hist"] > 0:
        score += 1
        reasons.append("MACD가 시그널 위 + 히스토그램 양수")
    elif latest["macd"] < latest["macd_signal"] and latest["macd_hist"] < 0:
        score -= 1
        reasons.append("MACD가 시그널 아래 + 히스토그램 음수")

    prev_diff = prev["macd"] - prev["macd_signal"]
    now_diff = latest["macd"] - latest["macd_signal"]
    if prev_diff <= 0 < now_diff:
        score += 1
        reasons.append("MACD 골든크로스 발생")
    elif prev_diff >= 0 > now_diff:
        score -= 1
        reasons.append("MACD 데드크로스 발생")

    # 5) RSI
    if 55 <= latest["rsi14"] <= 75:
        score += 1
        reasons.append("RSI 55~75: 우호적인 강세 모멘텀")
    elif 25 <= latest["rsi14"] <= 45:
        score -= 1
        reasons.append("RSI 25~45: 약세 모멘텀")
    if latest["rsi14"] >= 80:
        cautions.append("RSI>=80: 과열(과매수) 경고")
    if latest["rsi14"] <= 20:
        cautions.append("RSI<=20: 과매도 경고")

    # 6) 거래량/수급
    if latest["obv"] > latest["obv_ma20"]:
        score += 1
        reasons.append("OBV가 20기간 평균 위: 수급 우위")

    breakout_up = latest["close"] > latest["high_20"]
    breakout_dn = latest["close"] < latest["low_20"]
    volume_spike = latest["volume"] >= 1.5 * latest["volume_ma20"]

    if breakout_up and volume_spike:
        score += 2
        reasons.append("20기간 고점 돌파 + 거래량 급증")
    if breakout_dn and volume_spike:
        score -= 2
        reasons.append("20기간 저점 이탈 + 거래량 급증")

    # 7) 변동성 경고
    if pd.notna(latest["bb_width_ma20"]) and latest["bb_width"] > 1.5 * latest["bb_width_ma20"]:
        cautions.append("볼린저 밴드 폭 급확대: 변동성 확대 구간")

    # 8) 전환·돌파 임박·눌림목 (차트 SMA 기간과 동일, 가중 +2)
    close_px = float(latest["close"])
    sf = float(latest["sma_fast"])
    ss = float(latest["sma_slow"])
    ema20 = float(latest["ema20"])
    ema50 = float(latest["ema50"])
    sf_series, ss_series = data["sma_fast"], data["sma_slow"]

    if sf > ss and _recent_ma_cross_up(sf_series, ss_series, within_bars=8):
        gap_up = (sf - ss) / ss * 100.0 if ss > 0 else np.nan
        if np.isfinite(gap_up) and gap_up <= 5.0:
            _add_forward(2, f"SMA{sma_fast}·{sma_slow} 골든크로스 직후 (간격 {gap_up:.1f}%, 추세 전환 초기)")

    if sf < ss and _recent_ma_cross_down(sf_series, ss_series, within_bars=8):
        gap_dn = (ss - sf) / ss * 100.0 if ss > 0 else np.nan
        if np.isfinite(gap_dn) and gap_dn <= 5.0:
            _add_forward(-2, f"SMA{sma_fast}·{sma_slow} 데드크로스 직후 (간격 {gap_dn:.1f}%, 하락 전환 초기)")

    bullish_sma, sma_gap = _approaching_bullish_ma_cross(sf_series, ss_series)
    if bullish_sma and sma_gap is not None:
        _add_forward(
            2,
            f"SMA{sma_fast}이 SMA{sma_slow} 상향 돌파 구간 접근 (간격 {sma_gap:.1f}%, 단기선 상승·간격 축소)",
        )

    bearish_sma, _ = _approaching_bearish_ma_cross(sf_series, ss_series)
    if bearish_sma:
        _add_forward(-2, f"SMA{sma_fast}이 SMA{sma_slow} 하향 이탈 구간 접근 (단기선 하락·간격 축소)")

    if ema20 > ema50 and _recent_ma_cross_up(data["ema20"], data["ema50"], within_bars=8):
        gap_ema = (ema20 - ema50) / ema50 * 100.0 if ema50 > 0 else np.nan
        if np.isfinite(gap_ema) and gap_ema <= 5.0:
            _add_forward(1, f"EMA20·50 골든크로스 직후 (간격 {gap_ema:.1f}%, 추세 전환 초기)")

    if ema20 < ema50 and _recent_ma_cross_down(data["ema20"], data["ema50"], within_bars=8):
        gap_ema_dn = (ema50 - ema20) / ema50 * 100.0 if ema50 > 0 else np.nan
        if np.isfinite(gap_ema_dn) and gap_ema_dn <= 5.0:
            _add_forward(-1, f"EMA20·50 데드크로스 직후 (간격 {gap_ema_dn:.1f}%, 하락 전환 초기)")

    bullish_ema, ema_gap = _approaching_bullish_ma_cross(data["ema20"], data["ema50"])
    if bullish_ema and ema_gap is not None:
        _add_forward(
            1,
            f"EMA20이 EMA50 상향 돌파 구간 접근 (간격 {ema_gap:.1f}%, 단기선 상승·간격 축소)",
        )

    bearish_ema, _ = _approaching_bearish_ma_cross(data["ema20"], data["ema50"])
    if bearish_ema:
        _add_forward(-1, "EMA20이 EMA50 하향 이탈 구간 접근 (단기선 하락·간격 축소)")

    macd_diff = float(latest["macd"] - latest["macd_signal"])
    macd_diff_prev = float(prev["macd"] - prev["macd_signal"])
    macd_diff_prev2 = float(prev2["macd"] - prev2["macd_signal"])
    macd_already_bull = latest["macd"] > latest["macd_signal"]
    macd_cross_up = prev_diff <= 0 < macd_diff
    if (
        not macd_already_bull
        and not macd_cross_up
        and macd_diff < 0
        and macd_diff > macd_diff_prev > macd_diff_prev2
    ):
        _add_forward(2, "MACD 골든크로스 임박 (시그널과의 간격 축소·MACD 상승)")

    macd_already_bear = latest["macd"] < latest["macd_signal"]
    macd_cross_dn = prev_diff >= 0 > macd_diff
    if (
        not macd_already_bear
        and not macd_cross_dn
        and macd_diff > 0
        and macd_diff < macd_diff_prev < macd_diff_prev2
    ):
        _add_forward(-2, "MACD 데드크로스 임박 (시그널과의 간격 축소·MACD 하락)")

    if pd.notna(latest["high_20"]) and latest["high_20"] > 0:
        dist_high_pct = (float(latest["high_20"]) - close_px) / float(latest["high_20"]) * 100.0
        if (
            0 < dist_high_pct <= 1.5
            and not breakout_up
            and close_px > float(prev["close"])
            and float(latest["volume"]) >= float(prev["volume"])
        ):
            _add_forward(
                2,
                f"20일 고점 돌파 임박 (고점까지 {dist_high_pct:.1f}%, 가격·거래량 동반 상승)",
            )
        elif (
            1.5 < dist_high_pct <= 3.0
            and not breakout_up
            and close_px > ss
            and close_px > float(prev["close"])
            and float(latest["volume"]) > float(prev["volume"])
        ):
            _add_forward(
                1,
                f"20일 고점 근접 ({dist_high_pct:.1f}%)·거래량 증가 (돌파 시도)",
            )

    if pd.notna(latest["low_20"]) and latest["low_20"] > 0:
        dist_low_pct = (close_px - float(latest["low_20"])) / float(latest["low_20"]) * 100.0
        if (
            0 < dist_low_pct <= 1.5
            and not breakout_dn
            and close_px < float(prev["close"])
            and float(latest["volume"]) >= float(prev["volume"])
        ):
            _add_forward(
                -2,
                f"20일 저점 이탈 임박 (저점까지 {dist_low_pct:.1f}%, 가격·거래량 동반 하락)",
            )

    rsi_vals = [float(prev2["rsi14"]), float(prev["rsi14"]), float(latest["rsi14"])]
    if all(np.isfinite(v) for v in rsi_vals):
        if 42 <= rsi_vals[0] < 50 and rsi_vals[1] > rsi_vals[0] and rsi_vals[2] > rsi_vals[1]:
            _add_forward(1, "RSI 50선 상향 돌파 임박 (중립→강세 전환 흐름)")
        if 50 < rsi_vals[0] <= 58 and rsi_vals[1] < rsi_vals[0] and rsi_vals[2] < rsi_vals[1]:
            _add_forward(-1, "RSI 50선 하향 이탈 임박 (강세→약세 전환 흐름)")

    if np.isfinite(sf) and np.isfinite(ss) and sf > 0 and ss > 0 and close_px > ss and sf > ss:
        dist_sf = (close_px - sf) / sf * 100.0
        if 0 <= dist_sf <= 1.5 and close_px > float(prev["close"]):
            rsi_v = float(latest["rsi14"])
            if np.isfinite(rsi_v) and 38 <= rsi_v <= 62:
                _add_forward(2, f"SMA{sma_fast} 지지선 부근 눌림 후 반등 흐름 (상승 추세 유지)")

        if ss * 0.985 <= close_px <= ss * 1.02 and close_px > float(prev["close"]):
            _add_forward(1, f"SMA{sma_slow} 중기 지지선 테스트 후 반등 가능")

        sma_gaps: list[float] = []
        for i in range(3):
            f_i = float(data.iloc[-1 - i]["sma_fast"])
            s_i = float(data.iloc[-1 - i]["sma_slow"])
            if s_i > 0 and np.isfinite(f_i):
                sma_gaps.append((f_i - s_i) / s_i * 100.0)
        if len(sma_gaps) == 3 and sma_gaps[0] > sma_gaps[1] > sma_gaps[2]:
            _add_forward(1, f"SMA{sma_fast}·{sma_slow} 상승 추세 간격 확대 (가속 국면)")

        if all(float(sf_series.iloc[-k]) > float(sf_series.iloc[-k - 1]) for k in range(1, 4)):
            if all(float(ss_series.iloc[-k]) >= float(ss_series.iloc[-k - 1]) for k in range(1, 3)):
                _add_forward(2, f"SMA{sma_fast}·{sma_slow} 단·장기선 우상향 지속 (추세 연장)")

    if np.isfinite(sf) and sf > 0 and close_px < sf < ss:
        dist_below = (sf - close_px) / sf * 100.0
        if 0 <= dist_below <= 1.5 and close_px < float(prev["close"]):
            _add_forward(-2, f"SMA{sma_fast} 저항선 부근 반등 실패 (하락 추세 지속 우려)")

    if (
        np.isfinite(ema20)
        and ema20 > 0
        and close_px > ema50
        and ema20 * 0.985 <= close_px <= ema20 * 1.015
        and close_px > float(prev["close"])
        and ema20 > ema50
    ):
        _add_forward(1, "EMA20 단기 지지선 부근 눌림 후 반등 흐름")

    if (
        float(latest["macd_hist"]) > float(prev["macd_hist"]) > float(prev2["macd_hist"])
        and close_px > ema50
    ):
        _add_forward(1, "MACD 히스토그램 3봉 연속 확대 (상승 모멘텀 강화)")

    if (
        float(latest["macd_hist"]) < 0
        and float(latest["macd_hist"]) > float(prev["macd_hist"]) > float(prev2["macd_hist"])
        and np.isfinite(sf)
        and close_px > sf
    ):
        _add_forward(1, "MACD 히스토그램 음수 구간 축소 (하락 모멘텀 둔화·반등 준비)")

    if pd.notna(latest["bb_width_ma20"]) and float(latest["bb_width_ma20"]) > 0:
        bb_w = float(latest["bb_width"])
        bb_w_ma = float(latest["bb_width_ma20"])
        bb_mid = float(latest["bb_mid"])
        if bb_w < 0.75 * bb_w_ma and np.isfinite(bb_mid):
            if close_px > bb_mid and close_px > float(prev["close"]):
                _add_forward(1, "볼린저 밴드 수축 후 중심선 상향 (변동성 돌파·상승 준비)")
            elif close_px < bb_mid and close_px < float(prev["close"]):
                _add_forward(-1, "볼린저 밴드 수축 후 중심선 하향 (변동성 돌파·하락 준비)")

    bb_lower = float(latest["bb_lower"])
    if np.isfinite(bb_lower) and bb_lower > 0 and sf > ss:
        dist_bb_low = (close_px - bb_lower) / bb_lower * 100.0
        if 0 <= dist_bb_low <= 1.5 and close_px > float(prev["close"]):
            _add_forward(1, "볼린저 하단 밴드 지지 반등 (과매도 구간 회복)")

    adx_now = float(latest["adx14"])
    adx_prev_v = float(prev["adx14"])
    plus_di = float(latest["plus_di14"])
    minus_di = float(latest["minus_di14"])
    if all(np.isfinite([adx_now, adx_prev_v, plus_di, minus_di])):
        if adx_now < 28 and adx_now > adx_prev_v > float(prev2["adx14"]) and plus_di > minus_di:
            _add_forward(1, "ADX 상승 전환·+DI 강화 (추세 형성 초기)")
        bull_di, di_gap = _approaching_bullish_ma_cross(
            data["plus_di14"], data["minus_di14"], max_gap_pct=10.0
        )
        if bull_di and di_gap is not None:
            _add_forward(1, f"+DI가 -DI 상향 돌파 임박 (간격 {di_gap:.1f}%, 매수세 전환)")
        bear_di, _ = _approaching_bearish_ma_cross(data["plus_di14"], data["minus_di14"], max_gap_pct=10.0)
        if bear_di:
            _add_forward(-1, "+DI가 -DI 하향 이탈 임박 (매도세 전환)")

    if len(data) >= 6:
        base_close = float(data.iloc[-6]["close"])
        if base_close > 0 and np.isfinite(base_close):
            price_chg_pct = abs(close_px / base_close - 1.0) * 100.0
            obv_rising = all(
                float(data.iloc[-k]["obv"]) > float(data.iloc[-k - 1]["obv"]) for k in range(1, 4)
            )
            if price_chg_pct < 2.0 and obv_rising and sf > ss:
                _add_forward(1, "가격 횡보·OBV 연속 상승 (매집·수급 축적 신호)")

    ema200 = float(latest["ema200"])
    if np.isfinite(ema200) and ema200 > 0:
        dist200 = (ema200 - close_px) / ema200 * 100.0
        if 0 < dist200 <= 2.5 and close_px > float(prev["close"]) and sf > ss:
            _add_forward(1, "EMA200 장기 저항선 접근·상승 시도 (돌파 시도)")
        if close_px > ema200 and ema200 * 0.985 <= close_px <= ema200 * 1.02 and close_px > float(prev["close"]):
            _add_forward(1, "EMA200 장기 지지선 테스트 후 반등")

    if _candle_bullish_engulfing(latest, prev):
        _add_forward(1, "양봉 장악형 캔들 (매수 세력 우위 전환)")
    if _candle_bearish_engulfing(latest, prev):
        _add_forward(-1, "음봉 장악형 캔들 (매도 세력 우위 전환)")
    if _candle_hammer(latest) and (sf > ss or close_px > float(prev["close"])):
        _add_forward(1, "해머 캔들·하단 꼬리 (지지 반등 신호)")
    if _candle_shooting_star(latest) and (sf < ss or close_px < float(prev["close"])):
        _add_forward(-1, "유성형 캔들·상단 꼬리 (저항 거부 신호)")

    if _higher_lows(data["low"]):
        _add_forward(1, "저점 연속 상승 (상승 스윙 구조)")
    if _lower_highs(data["high"]):
        _add_forward(-1, "고점 연속 하락 (하락 스윙 구조)")

    if _rsi_bullish_divergence(data):
        _add_forward(2, "RSI 상승 다이버전스 (가격 약세·모멘텀 회복)")
    if _rsi_bearish_divergence(data):
        _add_forward(-2, "RSI 하락 다이버전스 (가격 강세·모멘텀 둔화)")

    atr_vals = [float(latest["atr14"]), float(prev["atr14"]), float(prev2["atr14"])]
    if all(np.isfinite(v) and v > 0 for v in atr_vals) and atr_vals[2] > atr_vals[1] > atr_vals[0]:
        bar_range = float(latest["high"]) - float(latest["low"])
        if bar_range >= 1.15 * atr_vals[0] and close_px > float(latest["open"]) and close_px > sf:
            _add_forward(1, "ATR 수축 후 확대·양봉 (변동성 돌파 상승)")

    recommendation = score_to_recommendation(score)
    forward_recommendation = score_to_recommendation(forward_score)
    close_price = float(latest["close"])
    atr_value = float(latest["atr14"]) if pd.notna(latest["atr14"]) else np.nan

    result = {
        "close": close_price,
        "signal_score": int(score),
        "recommendation": recommendation,
        "forward_score": int(forward_score),
        "forward_recommendation": forward_recommendation,
        "reasons": reasons,
        "cautions": cautions,
        "analysis_type": "technical",
        "sma_fast": sma_fast,
        "sma_slow": sma_slow,
        "engine_version": SIGNAL_ENGINE_VERSION,
        "suggested_stop_loss_long": float(close_price - 2 * atr_value) if np.isfinite(atr_value) else None,
        "suggested_take_profit_long": float(close_price + 3 * atr_value) if np.isfinite(atr_value) else None,
        "suggested_stop_loss_short": float(close_price + 2 * atr_value) if np.isfinite(atr_value) else None,
        "suggested_take_profit_short": float(close_price - 3 * atr_value) if np.isfinite(atr_value) else None,
    }
    return result


TECHNICAL_SCORING_CRITERIA = """
**기술적 분석 점수**는 최신 봉 1개를 기준으로 아래 규칙을 더하고 뺀 **signal_score**입니다.

| 항목 | 조건 (요약) | 점수 |
|------|-------------|------|
| 추세 배열 | 종가 > EMA20 > EMA50 > EMA200 (또는 반대) | +3 / -3 |
| EMA20 기울기 | 최근 3구간 연속 상승/하락 | +1 / -1 |
| ADX + DI | ADX≥25 이면서 +DI 우위(또는 -DI 우위) | +2 / -2 |
| MACD | 시그널 위·히스토그램 양수(또는 반대) | +1 / -1 |
| MACD 교차 | 골든크로스 / 데드크로스 (막 발생) | +1 / -1 |
| RSI | 55~75 강세(25~45 약세), 80↑·20↓는 경고만 | +1 / -1 |
| OBV | 20일 평균 위 | +1 |
| 돌파+거래량 | 20일 고/저점 돌파 + 거래량 1.5배↑ | +2 / -2 |
| SMA·EMA 교차 | 돌파 임박·교차 직후·하향 이탈 임박 | +1 / -1 |
| MACD 전환 | 골든/데드크로스 임박 (간격 축소) | +1 / -1 |
| 고/저점 | 20일 고/저점 1.5% 이내 + 가격·거래량 동반 | +1 / -1 |
| RSI 50선 | 50선 돌파·이탈 임박 (3봉 흐름) | +1 / -1 |
| 눌림·지지 | SMA20/SMA60/EMA20 지지 부근 반등, 추세 가속 | +1 |
| 저항 실패 | SMA20 저항 부근 반등 실패 | -1 |
| 볼린저 | 밴드 수축·하단 지지 반등·중심선 방향 | ±1 |
| ADX·DI | ADX 각성, +DI/-DI 돌파 임박 | ±1 |
| OBV·EMA200 | 횡보 매집, 장기선 돌파·지지 | ±1 |
| 캔들·스윙 | 장악형·해머·유성, 고저점 구조 | ±1~2 |
| RSI·ATR | 다이버전스, ATR 수축 후 돌파 | ±1~2 |

**등급 변환:** 7↑ STRONG_BUY · 4~6 BUY · 1~3 WEAK_BUY · 0 HOLD · -1~-3 WEAK_SELL · -4~-6 SELL · -7↓ STRONG_SELL
"""


def combine_analysis(technical: dict, fundamental: dict | None) -> dict:
    """
    기술적·펀더멘털 점수를 합쳐 종합 추천을 만든다.
    펀더멘털 데이터가 없으면 기술적 분석만 사용한다.
    """
    tech_score = int(technical["signal_score"])
    fund_available = bool(fundamental and fundamental.get("data_available"))
    fund_score = int(fundamental["fundamental_score"]) if fund_available else 0

    if fund_available:
        combined_score = int(round(0.5 * tech_score + 0.5 * fund_score))
        weight_note = "종합 = 기술적 50% + 펀더멘털 50%"
    else:
        combined_score = tech_score
        weight_note = "펀더멘털 데이터 부족 → 기술적 분석 100%"

    combined_reasons: list[str] = []
    combined_cautions: list[str] = list(technical.get("cautions", []))

    if fund_available and fundamental:
        combined_cautions.extend(fundamental.get("cautions", []))
        fwd = int(technical.get("forward_score", 0))
        fwd_rec = technical.get("forward_recommendation", "HOLD")
        combined_reasons.append(
            f"[기술] 점수 {tech_score:+d} → {technical['recommendation']} "
            f"(전환·모멘텀 {fwd:+d} → {fwd_rec}) "
            f"/ [펀더멘털] 점수 {fund_score:+d} → {fundamental['recommendation']}"
        )
    else:
        fwd = int(technical.get("forward_score", 0))
        fwd_rec = technical.get("forward_recommendation", "HOLD")
        combined_reasons.append(
            f"[기술] 점수 {tech_score:+d} → {technical['recommendation']} "
            f"(이평·돌파 전환·모멘텀 {fwd:+d}점 → 전망 {fwd_rec})"
        )

    recommendation = score_to_recommendation(combined_score)

    return {
        "combined_score": combined_score,
        "recommendation": recommendation,
        "technical_score": tech_score,
        "fundamental_score": fund_score if fund_available else None,
        "technical_recommendation": technical["recommendation"],
        "fundamental_recommendation": fundamental["recommendation"] if fund_available and fundamental else None,
        "weight_note": weight_note,
        "fundamental_available": fund_available,
        "reasons": combined_reasons,
        "cautions": list(dict.fromkeys(combined_cautions)),
        "close": technical.get("close"),
        "suggested_stop_loss_long": technical.get("suggested_stop_loss_long"),
        "suggested_take_profit_long": technical.get("suggested_take_profit_long"),
        "suggested_stop_loss_short": technical.get("suggested_stop_loss_short"),
        "suggested_take_profit_short": technical.get("suggested_take_profit_short"),
    }


def _create_sample_ohlcv(rows: int = 260) -> pd.DataFrame:
    """실행 데모용 가짜 OHLCV 데이터 생성."""
    rng = np.random.default_rng(7)
    returns = rng.normal(0.0006, 0.015, rows)
    close = 100 * np.exp(np.cumsum(returns))
    open_ = close * (1 + rng.normal(0.0, 0.003, rows))
    high = np.maximum(open_, close) * (1 + rng.uniform(0.0005, 0.012, rows))
    low = np.minimum(open_, close) * (1 - rng.uniform(0.0005, 0.012, rows))
    volume = rng.integers(100_000, 900_000, rows)

    idx = pd.date_range("2025-01-01", periods=rows, freq="B")
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        },
        index=idx,
    )


def main() -> None:
    """샘플 데이터로 분석 실행."""
    try:
        df = _create_sample_ohlcv(rows=300)
        result = analyze_signals(df)
    except Exception as exc:
        print(f"[오류] 분석 실패: {exc}")
        return

    print("=== 최신 추천 결과 ===")
    print(f"close: {result['close']:.2f}")
    print(f"signal_score: {result['signal_score']}")
    print(f"recommendation: {result['recommendation']}")
    print("\n[reasons]")
    if result["reasons"]:
        for reason in result["reasons"]:
            print(f"- {reason}")
    else:
        print("- 명확한 방향성 신호가 부족합니다.")

    print("\n[cautions]")
    if result["cautions"]:
        for caution in result["cautions"]:
            print(f"- {caution}")
    else:
        print("- 특별한 경고 없음")

    print("\n[risk management]")
    print(f"long stop loss:   {result['suggested_stop_loss_long']:.2f}")
    print(f"long take profit: {result['suggested_take_profit_long']:.2f}")
    print(f"short stop loss:  {result['suggested_stop_loss_short']:.2f}")
    print(f"short take profit:{result['suggested_take_profit_short']:.2f}")


if __name__ == "__main__":
    main()

