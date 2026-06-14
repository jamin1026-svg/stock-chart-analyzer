from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf

from main import score_to_recommendation


FUNDAMENTAL_SCORING_CRITERIA = """
**펀더멘털 분석 점수**는 yfinance 재무·밸류에이션 데이터로 아래를 평가한 **fundamental_score**입니다.

| 영역 | 지표 | 평가 요약 |
|------|------|-----------|
| 성장성 | 매출·영업이익·순이익 YoY, **연속 성장**, EPS·Forward EPS | 고성장 +2 · 양호 +1 · 감소 -1 · 급감 -2 |
| 수익성 | 영업이익률, **ROE(가중↑)** , **마진 개선** | ROE 18%+ +2 · 12%+ +1 · 6%↓ -1 |
| 재무건전성 | 부채비율(D/E), **부채 감소 추세**, 유동비율, FCF | 부채↓·유동성↑·FCF 양수면 가점 |
| 혁신·잠재력 | **R&D 투자 증가**, 매출 성장+마진 확대 | R&D·성장 모멘텀 가점 |
| 밸류에이션 | **PER**(가중↑), PEG, PBR | 적정 PER +2 · 과고평가 감점 강화 |
| 주주환원 | **배당수익률**(가중↑) | 3%+ +2 · 1.5%+ +1 · 무배당 0 |

**성장 잠재 우량주 선정:** 시총 상위 30 밖 후보 중 **growth_potential_score ≥ 4** 종목 **20개** 추가

**데이터 출처:** yfinance (연간/분기 재무, PER·ROE·배당 등 · DART 미사용)

**등급 변환:** 기술적 분석과 동일한 구간(STRONG_BUY ~ STRONG_SELL)
"""

# 성장 잠재 우량주 풀 편입 최소 점수 (빠른 스크리닝용)
GROWTH_POTENTIAL_MIN_SCORE = 4

# --- 초보용 PER · ROE · 배당 가중치 (fundamental_score 반영) ---
ROE_EXCELLENT = 18.0  # % 이상 → +2
ROE_GOOD = 12.0       # % 이상 → +1
ROE_WEAK = 6.0        # % 미만 → -1
ROE_POOR = 0.0        # % 미만 → -2

PER_SWEET_LO = 10.0   # 적정 구간 → +2
PER_SWEET_HI = 18.0
PER_FAIR_LO = 8.0     # 합리 구간 → +1
PER_FAIR_HI = 25.0
PER_HIGH = 35.0       # 초과 → -1
PER_EXTREME = 50.0    # 초과 → -2

DIV_EXCELLENT = 3.0   # % 이상 → +2
DIV_GOOD = 1.5        # % 이상 → +1
DIV_MODEST = 0.8      # % 이상 → +1 (안정 배당)


def _safe_float(value: object) -> float | None:
    try:
        if value is None:
            return None
        out = float(value)
        if not np.isfinite(out):
            return None
        return out
    except (TypeError, ValueError):
        return None


def _pick_row(df: pd.DataFrame, candidates: list[str]) -> pd.Series | None:
    if df is None or df.empty:
        return None
    for name in candidates:
        if name in df.index:
            row = df.loc[name]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            return row
    return None


def _yoy_from_row(row: pd.Series | None) -> float | None:
    """재무제표 행에서 최신·직전 기간 YoY(%)를 계산한다."""
    if row is None:
        return None
    values = pd.to_numeric(row, errors="coerce").dropna()
    if len(values) < 2:
        return None
    latest, prev = float(values.iloc[0]), float(values.iloc[1])
    if prev == 0:
        return None
    return (latest - prev) / abs(prev) * 100.0


def _consecutive_increase_periods(row: pd.Series | None, *, min_streak: int = 3) -> int:
    """최신→과거 순 값이 연속 증가한 기간 수 (매출 꾸준한 상승 등)."""
    if row is None:
        return 0
    values = pd.to_numeric(row, errors="coerce").dropna()
    if len(values) < min_streak:
        return 0
    streak = 1
    for i in range(len(values) - 1):
        if values.iloc[i] > values.iloc[i + 1]:
            streak += 1
        else:
            break
    return streak if streak >= min_streak else 0


def _margin_expansion(op_income_row: pd.Series | None, revenue_row: pd.Series | None) -> bool | None:
    """최근 연간 영업이익률이 직전 대비 개선됐는지."""
    if op_income_row is None or revenue_row is None:
        return None
    op_vals = pd.to_numeric(op_income_row, errors="coerce").dropna()
    rev_vals = pd.to_numeric(revenue_row, errors="coerce").dropna()
    if len(op_vals) < 2 or len(rev_vals) < 2:
        return None
    m0 = float(op_vals.iloc[0]) / float(rev_vals.iloc[0]) if rev_vals.iloc[0] else None
    m1 = float(op_vals.iloc[1]) / float(rev_vals.iloc[1]) if rev_vals.iloc[1] else None
    if m0 is None or m1 is None:
        return None
    return m0 > m1 + 0.005


def _period_values(row: pd.Series | None, *, max_periods: int = 4) -> list[tuple[str, float]]:
    """재무제표 행에서 최근 N개 기간 (라벨, 금액) 목록을 반환한다."""
    if row is None:
        return []
    series = pd.to_numeric(row, errors="coerce").dropna()
    out: list[tuple[str, float]] = []
    for idx, val in series.head(max_periods).items():
        label = idx.strftime("%Y-%m") if hasattr(idx, "strftime") else str(idx)[:10]
        out.append((label, float(val)))
    return out


def _trend_comment(yoy: float | None) -> str:
    if yoy is None:
        return "비교 데이터가 부족합니다."
    if yoy >= 15:
        return "전기 대비 **뚜렷한 성장** 구간입니다."
    if yoy >= 5:
        return "전기 대비 **완만한 성장**이 이어지고 있습니다."
    if yoy >= 0:
        return "전기 대비 **소폭 증가·보합**입니다."
    if yoy >= -10:
        return "전기 대비 **감소**했습니다."
    return "전기 대비 **큰 폭으로 감소**했습니다."


def _amount_trend_sentence(label: str, periods: list[tuple[str, float]], yoy: float | None) -> str:
    if not periods:
        return f"{label} 실적 수치를 불러오지 못했습니다."
    latest_label, latest_val = periods[0]
    latest_txt = _fmt_large(latest_val)
    if len(periods) >= 2:
        prev_label, prev_val = periods[1]
        prev_txt = _fmt_large(prev_val)
        yoy_txt = _fmt_pct(yoy) if yoy is not None else "N/A"
        return (
            f"최근 {latest_label} {label}은 **{latest_txt}**이며, "
            f"직전 {prev_label} **{prev_txt}** 대비 **{yoy_txt}** 변동했습니다. "
            f"{_trend_comment(yoy)}"
        )
    return f"최근 {latest_label} {label}은 **{latest_txt}**입니다."


def _fmt_pct(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "N/A"
    return f"{value:+.1f}%"


def _fmt_num(value: float | None, *, digits: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "N/A"
    return f"{value:,.{digits}f}"


def _fmt_large(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "N/A"
    abs_v = abs(value)
    if abs_v >= 1e12:
        return f"{value / 1e12:.2f}조"
    if abs_v >= 1e8:
        return f"{value / 1e8:.2f}억"
    if abs_v >= 1e6:
        return f"{value / 1e6:.2f}M"
    return _fmt_num(value, digits=0)


def fetch_fundamental_snapshot(ticker: str) -> dict:
    """yfinance에서 재무·밸류에이션 스냅샷을 수집한다."""
    stock = yf.Ticker(ticker)
    info = stock.info or {}

    annual = stock.financials
    quarterly = stock.quarterly_financials
    balance = stock.balance_sheet
    earnings = stock.earnings_history

    revenue_row = _pick_row(annual, ["Total Revenue", "TotalRevenue", "Revenue"])
    op_income_row = _pick_row(
        annual,
        ["Operating Income", "OperatingIncome", "EBIT", "Total Operating Income As Reported"],
    )
    net_income_row = _pick_row(annual, ["Net Income", "Net Income Common Stockholders", "NetIncome"])
    rd_row = _pick_row(annual, ["Research And Development", "ResearchAndDevelopment", "Research Development"])
    debt_row = _pick_row(
        balance,
        ["Total Debt", "Long Term Debt And Capital Lease Obligation", "Long Term Debt"],
    )

    revenue_yoy = _yoy_from_row(revenue_row)
    op_income_yoy = _yoy_from_row(op_income_row)
    net_income_yoy = _yoy_from_row(net_income_row)
    debt_yoy = _yoy_from_row(debt_row)
    rd_yoy = _yoy_from_row(rd_row)
    revenue_streak = _consecutive_increase_periods(revenue_row, min_streak=3)
    margin_expanding = _margin_expansion(op_income_row, revenue_row)

    # 분기 매출/영업이익 (최근 2분기)
    q_revenue_yoy = _yoy_from_row(_pick_row(quarterly, ["Total Revenue", "TotalRevenue", "Revenue"]))
    q_op_yoy = _yoy_from_row(
        _pick_row(quarterly, ["Operating Income", "OperatingIncome", "EBIT"])
    )

    trailing_eps = _safe_float(info.get("trailingEps"))
    forward_eps = _safe_float(info.get("forwardEps"))
    eps_growth = _safe_float(info.get("earningsGrowth"))  # often decimal, e.g. 0.12 = 12%
    if eps_growth is not None and abs(eps_growth) <= 3:
        eps_growth *= 100.0

    revenue_growth_info = _safe_float(info.get("revenueGrowth"))
    if revenue_growth_info is not None and abs(revenue_growth_info) <= 3:
        revenue_growth_info *= 100.0

    # earnings_history EPS surprise / growth proxy
    eps_yoy_hist: float | None = None
    if earnings is not None and not earnings.empty and "epsActual" in earnings.columns:
        eps_series = pd.to_numeric(earnings["epsActual"], errors="coerce").dropna()
        if len(eps_series) >= 2:
            latest_eps, prev_eps = float(eps_series.iloc[0]), float(eps_series.iloc[1])
            if prev_eps != 0:
                eps_yoy_hist = (latest_eps - prev_eps) / abs(prev_eps) * 100.0

    operating_margin = _safe_float(info.get("operatingMargins"))
    if operating_margin is not None and abs(operating_margin) <= 1.5:
        operating_margin *= 100.0

    profit_margin = _safe_float(info.get("profitMargins"))
    if profit_margin is not None and abs(profit_margin) <= 1.5:
        profit_margin *= 100.0

    roe = _safe_float(info.get("returnOnEquity"))
    if roe is not None and abs(roe) <= 1.5:
        roe *= 100.0

    metrics = {
        "매출 YoY (연간)": _fmt_pct(revenue_yoy),
        "영업이익 YoY (연간)": _fmt_pct(op_income_yoy),
        "순이익 YoY (연간)": _fmt_pct(net_income_yoy),
        "매출 YoY (분기)": _fmt_pct(q_revenue_yoy),
        "영업이익 YoY (분기)": _fmt_pct(q_op_yoy),
        "EPS (trailing)": _fmt_num(trailing_eps),
        "EPS (forward)": _fmt_num(forward_eps),
        "EPS 성장률(추정)": _fmt_pct(eps_growth),
        "매출 성장률(추정)": _fmt_pct(revenue_growth_info),
        "영업이익률": _fmt_pct(operating_margin),
        "순이익률": _fmt_pct(profit_margin),
        "ROE": _fmt_pct(roe),
        "PER (trailing)": _fmt_num(_safe_float(info.get("trailingPE")), digits=1),
        "PER (forward)": _fmt_num(_safe_float(info.get("forwardPE")), digits=1),
        "PEG": _fmt_num(_safe_float(info.get("pegRatio")), digits=2),
        "PBR": _fmt_num(_safe_float(info.get("priceToBook")), digits=2),
        "부채비율(D/E)": _fmt_num(_safe_float(info.get("debtToEquity")), digits=2),
        "유동비율": _fmt_num(_safe_float(info.get("currentRatio")), digits=2),
        "잉여현금흐름(FCF)": _fmt_large(_safe_float(info.get("freeCashflow"))),
        "부채 YoY": _fmt_pct(-debt_yoy if debt_yoy is not None else None),
        "R&D YoY": _fmt_pct(rd_yoy),
        "매출 연속성장(년)": str(revenue_streak) if revenue_streak else "N/A",
    }

    div_yield = _safe_float(info.get("dividendYield"))
    if div_yield is not None and abs(div_yield) <= 1:
        div_yield *= 100.0
    metrics["배당수익률"] = _fmt_pct(div_yield)

    raw = {
        "revenue_yoy": revenue_yoy,
        "op_income_yoy": op_income_yoy,
        "net_income_yoy": net_income_yoy,
        "q_revenue_yoy": q_revenue_yoy,
        "q_op_yoy": q_op_yoy,
        "trailing_eps": trailing_eps,
        "forward_eps": forward_eps,
        "eps_growth": eps_growth,
        "revenue_growth_info": revenue_growth_info,
        "eps_yoy_hist": eps_yoy_hist,
        "operating_margin": operating_margin,
        "profit_margin": profit_margin,
        "roe": roe,
        "trailing_pe": _safe_float(info.get("trailingPE")),
        "forward_pe": _safe_float(info.get("forwardPE")),
        "peg": _safe_float(info.get("pegRatio")),
        "price_to_book": _safe_float(info.get("priceToBook")),
        "debt_to_equity": _safe_float(info.get("debtToEquity")),
        "current_ratio": _safe_float(info.get("currentRatio")),
        "free_cashflow": _safe_float(info.get("freeCashflow")),
        "dividend_yield": div_yield,
        "debt_yoy": debt_yoy,
        "rd_yoy": rd_yoy,
        "revenue_streak": revenue_streak,
        "margin_expanding": margin_expanding,
        "short_name": str(info.get("shortName") or info.get("longName") or ticker),
    }

    annual_history = {
        "매출": _period_values(revenue_row),
        "영업이익": _period_values(op_income_row),
        "순이익": _period_values(net_income_row),
    }
    quarterly_history = {
        "매출(분기)": _period_values(_pick_row(quarterly, ["Total Revenue", "TotalRevenue", "Revenue"])),
        "영업이익(분기)": _period_values(
            _pick_row(quarterly, ["Operating Income", "OperatingIncome", "EBIT"])
        ),
    }

    has_data = any(
        v is not None
        for k, v in raw.items()
        if k not in {"short_name"}
    )

    return {
        "ticker": ticker,
        "metrics": metrics,
        "raw": raw,
        "annual_history": annual_history,
        "quarterly_history": quarterly_history,
        "data_available": has_data,
        "fast_mode": False,
    }


def fetch_fundamental_snapshot_fast(ticker: str) -> dict:
    """
    스크리너용 경량 스냅샷 — yfinance `.info` 1회만 (재무제표·대차대조표 생략).
    """
    info = yf.Ticker(ticker).info or {}

    trailing_eps = _safe_float(info.get("trailingEps"))
    forward_eps = _safe_float(info.get("forwardEps"))
    eps_growth = _safe_float(info.get("earningsGrowth"))
    if eps_growth is not None and abs(eps_growth) <= 3:
        eps_growth *= 100.0

    revenue_growth_info = _safe_float(info.get("revenueGrowth"))
    if revenue_growth_info is not None and abs(revenue_growth_info) <= 3:
        revenue_growth_info *= 100.0

    operating_margin = _safe_float(info.get("operatingMargins"))
    if operating_margin is not None and abs(operating_margin) <= 1.5:
        operating_margin *= 100.0

    profit_margin = _safe_float(info.get("profitMargins"))
    if profit_margin is not None and abs(profit_margin) <= 1.5:
        profit_margin *= 100.0

    roe = _safe_float(info.get("returnOnEquity"))
    if roe is not None and abs(roe) <= 1.5:
        roe *= 100.0

    div_yield = _safe_float(info.get("dividendYield"))
    if div_yield is not None and abs(div_yield) <= 1:
        div_yield *= 100.0

    trailing_pe = _safe_float(info.get("trailingPE"))
    raw = {
        "revenue_yoy": revenue_growth_info,
        "op_income_yoy": None,
        "net_income_yoy": None,
        "q_revenue_yoy": None,
        "q_op_yoy": None,
        "trailing_eps": trailing_eps,
        "forward_eps": forward_eps,
        "eps_growth": eps_growth,
        "revenue_growth_info": revenue_growth_info,
        "eps_yoy_hist": None,
        "operating_margin": operating_margin,
        "profit_margin": profit_margin,
        "roe": roe,
        "trailing_pe": trailing_pe,
        "forward_pe": _safe_float(info.get("forwardPE")),
        "peg": _safe_float(info.get("pegRatio")),
        "price_to_book": _safe_float(info.get("priceToBook")),
        "debt_to_equity": _safe_float(info.get("debtToEquity")),
        "current_ratio": _safe_float(info.get("currentRatio")),
        "free_cashflow": _safe_float(info.get("freeCashflow")),
        "dividend_yield": div_yield,
        "debt_yoy": None,
        "rd_yoy": None,
        "revenue_streak": 0,
        "margin_expanding": None,
        "short_name": str(info.get("shortName") or info.get("longName") or ticker),
    }

    metrics = {
        "매출 성장률(추정)": _fmt_pct(revenue_growth_info),
        "EPS (trailing)": _fmt_num(trailing_eps),
        "EPS (forward)": _fmt_num(forward_eps),
        "EPS 성장률(추정)": _fmt_pct(eps_growth),
        "영업이익률": _fmt_pct(operating_margin),
        "ROE": _fmt_pct(roe),
        "PER (trailing)": _fmt_num(trailing_pe, digits=1),
        "부채비율(D/E)": _fmt_num(raw["debt_to_equity"], digits=2),
        "배당수익률": _fmt_pct(div_yield),
    }

    has_data = any(v is not None for k, v in raw.items() if k != "short_name")

    return {
        "ticker": ticker,
        "metrics": metrics,
        "raw": raw,
        "annual_history": {},
        "quarterly_history": {},
        "data_available": has_data,
        "fast_mode": True,
    }


def build_fundamental_report(snapshot: dict, raw: dict) -> dict:
    """
    점수 외에 영역별 해석·실적 추이 문장을 생성한다.

    Returns:
        overview, sections[{title, summary, details[]}], verdict
    """
    company = raw.get("short_name", snapshot.get("ticker", ""))
    sections: list[dict] = []

    # --- 성장성 ---
    growth_details: list[str] = []
    for label, key, row_key in [
        ("매출", "revenue_yoy", "매출"),
        ("영업이익", "op_income_yoy", "영업이익"),
        ("순이익", "net_income_yoy", "순이익"),
    ]:
        periods = snapshot.get("annual_history", {}).get(row_key, [])
        yoy = raw.get(key)
        growth_details.append(_amount_trend_sentence(label, periods, yoy))

    q_rev = raw.get("q_revenue_yoy")
    q_op = raw.get("q_op_yoy")
    if q_rev is not None or q_op is not None:
        growth_details.append(
            f"분기 기준으로는 매출 {_fmt_pct(q_rev)}, 영업이익 {_fmt_pct(q_op)} 변동입니다. "
            "연간 추세와 함께 보면 최근 분기 모멘텀이 강화/둔화 중인지 확인할 수 있습니다."
        )

    eps_g = raw.get("eps_growth") or raw.get("eps_yoy_hist")
    trailing = raw.get("trailing_eps")
    forward = raw.get("forward_eps")
    if trailing is not None:
        eps_line = f"주당순이익(EPS, trailing)은 **{_fmt_num(trailing)}**입니다."
        if eps_g is not None:
            eps_line += f" EPS 성장률은 **{_fmt_pct(eps_g)}**로, {_trend_comment(eps_g)}"
        growth_details.append(eps_line)
    if trailing is not None and forward is not None:
        if forward > trailing * 1.05:
            growth_details.append(
                f"시장이 예상하는 Forward EPS(**{_fmt_num(forward)}**)가 최근 실적(**{_fmt_num(trailing)}**)보다 높아 "
                "앞으로 이익이 개선될 것으로 기대하는 편입니다."
            )
        elif forward < trailing * 0.95:
            growth_details.append(
                f"Forward EPS(**{_fmt_num(forward)}**)가 Trailing EPS보다 낮아 "
                "실적 둔화 또는 이익 하향 기대가 반영된 상태일 수 있습니다."
            )
        else:
            growth_details.append("Forward EPS와 Trailing EPS가 비슷해 실적 전망이 크게 변하지 않는 편입니다.")

    rev_g = raw.get("revenue_growth_info")
    if rev_g is not None:
        growth_details.append(f"시장 추정 매출 성장률은 **{_fmt_pct(rev_g)}**입니다.")

    growth_summary = (
        "매출·영업이익·순이익·EPS 흐름을 보면 회사가 커지고 있는지, 이익이 따라오는지를 판단합니다."
    )
    sections.append({"title": "1. 성장성 (매출·영업이익·EPS)", "summary": growth_summary, "details": growth_details})

    # --- 수익성 ---
    profitability_details: list[str] = []
    op_margin = raw.get("operating_margin")
    profit_margin = raw.get("profit_margin")
    roe = raw.get("roe")
    if op_margin is not None:
        if op_margin >= 20:
            tag = "본업에서 돈을 잘 버는 **고수익** 구조에 가깝습니다."
        elif op_margin >= 10:
            tag = "본업 수익성이 **양호**한 편입니다."
        elif op_margin >= 0:
            tag = "본업은 흑자이나 마진이 **다소 낮은** 편입니다."
        else:
            tag = "본업이 **적자**라 구조적 개선이 필요할 수 있습니다."
        profitability_details.append(f"영업이익률 **{_fmt_pct(op_margin)}** → {tag}")
    if profit_margin is not None:
        profitability_details.append(
            f"순이익률 **{_fmt_pct(profit_margin)}**은 매출 중 최종적으로 주주에게 남는 이익 비율입니다."
        )
    if roe is not None:
        if roe >= 15:
            roe_tag = "자기자본 대비 수익 창출력이 **좋은** 편입니다."
        elif roe >= 8:
            roe_tag = "ROE가 **보통** 수준입니다."
        else:
            roe_tag = "자기자본 대비 수익성이 **낮은** 편입니다."
        profitability_details.append(f"ROE **{_fmt_pct(roe)}** → {roe_tag}")

    sections.append(
        {
            "title": "2. 수익성 (마진·ROE)",
            "summary": "얼마나 효율적으로 이익을 내는지(영업이익률·순이익률·ROE)를 봅니다.",
            "details": profitability_details or ["수익성 지표를 불러오지 못했습니다."],
        }
    )

    # --- 재무건전성 ---
    health_details: list[str] = []
    de = raw.get("debt_to_equity")
    cr = raw.get("current_ratio")
    fcf = raw.get("free_cashflow")
    if de is not None:
        if de <= 80:
            de_tag = "부채 부담이 **낮거나 보통** 수준입니다."
        elif de <= 150:
            de_tag = "부채가 **다소 있으나** 관리 가능한 수준으로 볼 수 있습니다."
        else:
            de_tag = "부채 비중이 **높아** 금리·경기 변화에 민감할 수 있습니다."
        health_details.append(f"부채비율(D/E) **{_fmt_num(de, digits=1)}** → {de_tag}")
    if cr is not None:
        if cr >= 1.5:
            cr_tag = "단기 채무 상환 여력이 **충분**한 편입니다."
        elif cr >= 1.0:
            cr_tag = "단기 유동성이 **보통**입니다."
        else:
            cr_tag = "단기 자금 압박에 **주의**가 필요합니다."
        health_details.append(f"유동비율 **{_fmt_num(cr, digits=2)}** → {cr_tag}")
    if fcf is not None:
        if fcf > 0:
            health_details.append(
                f"잉여현금흐름(FCF) **{_fmt_large(fcf)} (양수)** → 투자·배당·부채 상환에 쓸 현금이 남는 편입니다."
            )
        else:
            health_details.append(
                f"잉여현금흐름(FCF) **{_fmt_large(fcf)} (음수)** → 현금 유출이 커 자금 조달·비용 절감이 중요할 수 있습니다."
            )

    sections.append(
        {
            "title": "3. 재무건전성 (부채·유동성·현금)",
            "summary": "빚 부담과 단기 지급 능력, 실제 현금 창출력을 봅니다.",
            "details": health_details or ["재무건전성 지표를 불러오지 못했습니다."],
        }
    )

    # --- 밸류에이션 ---
    valuation_details: list[str] = []
    pe = raw.get("trailing_pe")
    fpe = raw.get("forward_pe")
    peg = raw.get("peg")
    pbr = raw.get("price_to_book")
    div_y = raw.get("dividend_yield")
    if pe is not None:
        if pe <= 15:
            pe_tag = "이익 대비 주가가 **낮거나 합리적**인 편입니다."
        elif pe <= 30:
            pe_tag = "시장 평균 근처의 **보통** 밸류에이션입니다."
        elif pe <= 45:
            pe_tag = "이익 대비 주가가 **다소 비싼** 편입니다."
        else:
            pe_tag = "이익 대비 주가가 **매우 높아** 기대가 크게 반영된 상태일 수 있습니다."
        valuation_details.append(f"PER(trailing) **{_fmt_num(pe, digits=1)}** → {pe_tag}")
    if fpe is not None:
        valuation_details.append(f"PER(forward) **{_fmt_num(fpe, digits=1)}** → 향후 12개월 예상 이익 기준 밸류에이션입니다.")
    if peg is not None:
        if peg <= 1.2:
            peg_tag = "성장률 대비 가격이 **매력적**인 편입니다."
        elif peg <= 2.0:
            peg_tag = "성장 대비 가격이 **보통**입니다."
        else:
            peg_tag = "성장 대비 가격이 **부담**되는 편입니다."
        valuation_details.append(f"PEG **{_fmt_num(peg, digits=2)}** → {peg_tag}")
    if pbr is not None:
        valuation_details.append(
            f"PBR **{_fmt_num(pbr, digits=2)}** → 순자산 대비 주가가 "
            f"{'낮은' if pbr <= 1.5 else '높은' if pbr >= 3 else '보통'} 편입니다."
        )
    if div_y is not None and div_y > 0:
        valuation_details.append(f"배당수익률 **{_fmt_pct(div_y)}** → 주가 대비 배당 매력도를 보여 줍니다.")

    sections.append(
        {
            "title": "4. 밸류에이션 (PER·PEG·PBR)",
            "summary": "현재 주가가 이익·성장·자산 대비 싼지 비싼지를 봅니다.",
            "details": valuation_details or ["밸류에이션 지표를 불러오지 못했습니다."],
        }
    )

    # 종합 한줄 평
    positives: list[str] = []
    negatives: list[str] = []
    if raw.get("revenue_yoy") is not None and raw["revenue_yoy"] >= 5:
        positives.append("매출 성장")
    if raw.get("op_income_yoy") is not None and raw["op_income_yoy"] < 0:
        negatives.append("영업이익 감소")
    if op_margin is not None and op_margin >= 15:
        positives.append("높은 영업이익률")
    if de is not None and de >= 150:
        negatives.append("높은 부채")
    if pe is not None and pe > 40:
        negatives.append("높은 PER")
    if fcf is not None and fcf > 0:
        positives.append("양의 FCF")

    if positives and not negatives:
        verdict = "재무·실적 기준으로 **긍정 요인이 우세**합니다."
    elif negatives and not positives:
        verdict = "재무·실적 기준으로 **부정 요인이 우세**합니다."
    elif positives and negatives:
        verdict = "**성장·수익 등 긍정 요인**과 **부채·밸류에이션 등 부담 요인**이 함께 보입니다."
    else:
        verdict = "확인 가능한 재무 지표가 제한적이어서 **중립적으로** 해석하는 것이 좋습니다."

    overview = (
        f"**{company}** 펀더멘털 분석입니다. "
        "아래는 매출·영업이익·EPS 등 실적과 수익성, 재무건전성, 주가 밸류에이션을 "
        "영역별로 해석한 내용이며, 맨 아래 점수는 이 해석을 요약한 참고 지표입니다."
    )

    return {
        "overview": overview,
        "sections": sections,
        "verdict": verdict,
        "annual_history": snapshot.get("annual_history", {}),
        "quarterly_history": snapshot.get("quarterly_history", {}),
    }


def _score_roe(roe: float | None, *, reasons: list[str], cautions: list[str]) -> int:
    """ROE 가중 점수 (초보용 우량주: 자기자본 수익성 비중 ↑)."""
    if roe is None:
        return 0
    if roe >= ROE_EXCELLENT:
        reasons.append(f"ROE {_fmt_pct(roe)}: 자기자본 수익성 **우수** (+2)")
        return 2
    if roe >= ROE_GOOD:
        reasons.append(f"ROE {_fmt_pct(roe)}: 자기자본 수익성 양호 (+1)")
        return 1
    if roe < ROE_POOR:
        cautions.append(f"ROE {_fmt_pct(roe)}: 자기자본 수익성 **매우 낮음** (-2)")
        return -2
    if roe < ROE_WEAK:
        reasons.append(f"ROE {_fmt_pct(roe)}: 자기자본 수익성 낮음 (-1)")
        return -1
    return 0


def _score_per(pe: float | None, *, reasons: list[str], cautions: list[str]) -> int:
    """PER 가중 점수 (적정 밸류에이션 비중 ↑)."""
    if pe is None or pe <= 0:
        return 0
    if PER_SWEET_LO <= pe <= PER_SWEET_HI:
        reasons.append(f"PER {_fmt_num(pe, digits=1)}: **적정** 밸류에이션 (+2)")
        return 2
    if PER_FAIR_LO <= pe <= PER_FAIR_HI:
        reasons.append(f"PER {_fmt_num(pe, digits=1)}: 합리적 밸류에이션 (+1)")
        return 1
    if pe > PER_EXTREME:
        cautions.append(f"PER {_fmt_num(pe, digits=1)}: **과고평가** 우려 (-2)")
        return -2
    if pe > PER_HIGH:
        reasons.append(f"PER {_fmt_num(pe, digits=1)}: 다소 높은 밸류에이션 (-1)")
        return -1
    if pe < PER_FAIR_LO:
        reasons.append(f"PER {_fmt_num(pe, digits=1)}: 저평가·이익 일시성 가능 (+1)")
        return 1
    return 0


def _score_dividend(div_yield: float | None, *, reasons: list[str]) -> int:
    """배당수익률 가중 점수 (초보용 안정·현금흐름 선호)."""
    if div_yield is None or div_yield <= 0:
        return 0
    if div_yield >= DIV_EXCELLENT:
        reasons.append(f"배당수익률 {_fmt_pct(div_yield)}: **고배당** (+2)")
        return 2
    if div_yield >= DIV_GOOD:
        reasons.append(f"배당수익률 {_fmt_pct(div_yield)}: 배당 매력 (+1)")
        return 1
    if div_yield >= DIV_MODEST:
        reasons.append(f"배당수익률 {_fmt_pct(div_yield)}: 안정 배당 (+1)")
        return 1
    return 0


def _score_growth(yoy: float | None, *, label: str, reasons: list[str], cautions: list[str]) -> int:
    if yoy is None:
        return 0
    if yoy >= 15:
        reasons.append(f"{label} YoY {_fmt_pct(yoy)}: 고성장")
        return 2
    if yoy >= 5:
        reasons.append(f"{label} YoY {_fmt_pct(yoy)}: 성장세 양호")
        return 1
    if yoy >= 0:
        reasons.append(f"{label} YoY {_fmt_pct(yoy)}: 완만한 성장/보합")
        return 0
    if yoy >= -10:
        reasons.append(f"{label} YoY {_fmt_pct(yoy)}: 감소")
        return -1
    reasons.append(f"{label} YoY {_fmt_pct(yoy)}: 큰 폭 감소")
    cautions.append(f"{label}이 전년 대비 크게 감소했습니다.")
    return -2


def analyze_fundamentals(ticker: str, *, snapshot: dict | None = None) -> dict:
    """
    재무·실적·밸류에이션 지표를 점수화한다.

    Returns:
        fundamental_score, recommendation, reasons, cautions,
        metrics, data_available, error
    """
    try:
        if snapshot is None:
            snapshot = fetch_fundamental_snapshot(ticker)
    except Exception as exc:
        return {
            "fundamental_score": 0,
            "recommendation": "HOLD",
            "reasons": [],
            "cautions": [f"재무 데이터 조회 실패: {exc}"],
            "metrics": {},
            "report": None,
            "data_available": False,
            "error": str(exc),
        }

    if not snapshot["data_available"]:
        return {
            "fundamental_score": 0,
            "recommendation": "HOLD",
            "reasons": [],
            "cautions": ["재무제표·밸류에이션 데이터가 부족해 펀더멘털 점수를 반영하지 못했습니다."],
            "metrics": snapshot.get("metrics", {}),
            "report": None,
            "data_available": False,
            "error": None,
        }

    raw = snapshot["raw"]
    if snapshot.get("fast_mode") and raw.get("revenue_yoy") is None:
        raw["revenue_yoy"] = raw.get("revenue_growth_info")

    report = None if snapshot.get("fast_mode") else build_fundamental_report(snapshot, raw)
    score = 0
    reasons: list[str] = []
    cautions: list[str] = []

    # 1) 성장성: 매출·영업이익·순이익·EPS
    score += _score_growth(raw.get("revenue_yoy"), label="매출(연간)", reasons=reasons, cautions=cautions)
    score += _score_growth(raw.get("op_income_yoy"), label="영업이익(연간)", reasons=reasons, cautions=cautions)
    score += _score_growth(raw.get("net_income_yoy"), label="순이익(연간)", reasons=reasons, cautions=cautions)

    # 분기는 보조 신호(가중 절반)
    q_rev = raw.get("q_revenue_yoy")
    if q_rev is not None:
        q_score = _score_growth(q_rev, label="매출(분기)", reasons=reasons, cautions=cautions)
        score += 1 if q_score > 0 else (-1 if q_score < 0 else 0)

    eps_g = raw.get("eps_growth") or raw.get("eps_yoy_hist")
    if eps_g is not None:
        if eps_g >= 10:
            score += 2
            reasons.append(f"EPS 성장 {_fmt_pct(eps_g)}: 이익 성장세 강함")
        elif eps_g >= 0:
            score += 1
            reasons.append(f"EPS 성장 {_fmt_pct(eps_g)}: 이익 성장/보합")
        elif eps_g >= -10:
            score -= 1
            reasons.append(f"EPS 성장 {_fmt_pct(eps_g)}: 이익 감소")
        else:
            score -= 2
            cautions.append("EPS가 전년 대비 크게 감소했습니다.")

    if raw.get("trailing_eps") is not None and raw.get("forward_eps") is not None:
        if raw["forward_eps"] > raw["trailing_eps"] * 1.05:
            score += 1
            reasons.append(
                f"Forward EPS({_fmt_num(raw['forward_eps'])}) > Trailing EPS({_fmt_num(raw['trailing_eps'])}): "
                "실적 개선 기대"
            )
        elif raw["forward_eps"] < raw["trailing_eps"] * 0.95:
            score -= 1
            reasons.append(
                f"Forward EPS < Trailing EPS: 실적 둔화 우려"
            )

    # 연속 매출 성장 · 부채 감소 · R&D · 마진 개선 (우량주 잠재력)
    rev_streak = int(raw.get("revenue_streak") or 0)
    if rev_streak >= 3:
        score += 2
        reasons.append(f"매출 {rev_streak}년 연속 증가: 꾸준한 성장")
    elif rev_streak == 2:
        score += 1
        reasons.append("매출 2년 연속 증가")

    debt_yoy = raw.get("debt_yoy")
    if debt_yoy is not None:
        if debt_yoy <= -5:
            score += 2
            reasons.append(f"총부채 YoY {_fmt_pct(debt_yoy)}: 부채 감소 추세")
        elif debt_yoy <= -1:
            score += 1
            reasons.append(f"총부채 YoY {_fmt_pct(debt_yoy)}: 부채 완화")
        elif debt_yoy >= 15:
            score -= 1
            reasons.append(f"총부채 YoY {_fmt_pct(debt_yoy)}: 부채 증가")

    rd_yoy = raw.get("rd_yoy")
    if rd_yoy is not None:
        if rd_yoy >= 10:
            score += 1
            reasons.append(f"R&D 투자 YoY {_fmt_pct(rd_yoy)}: 혁신·연구 투자 확대")
        elif rd_yoy >= 5:
            score += 1
            reasons.append(f"R&D 투자 YoY {_fmt_pct(rd_yoy)}: 연구개발 지속")

    if raw.get("margin_expanding") is True:
        score += 1
        reasons.append("영업이익률 개선: 수익성 구조 개선")

    # 2) 수익성
    op_margin = raw.get("operating_margin")
    if op_margin is not None:
        if op_margin >= 20:
            score += 2
            reasons.append(f"영업이익률 {_fmt_pct(op_margin)}: 수익성 우수")
        elif op_margin >= 10:
            score += 1
            reasons.append(f"영업이익률 {_fmt_pct(op_margin)}: 수익성 양호")
        elif op_margin < 0:
            score -= 2
            cautions.append(f"영업이익률 {_fmt_pct(op_margin)}: 본업 적자")
        elif op_margin < 5:
            score -= 1
            reasons.append(f"영업이익률 {_fmt_pct(op_margin)}: 수익성 낮음")

    roe = raw.get("roe")
    score += _score_roe(roe, reasons=reasons, cautions=cautions)

    # 3) 재무건전성
    de = raw.get("debt_to_equity")
    if de is not None:
        if de <= 80:
            score += 1
            reasons.append(f"부채비율(D/E) {_fmt_num(de, digits=1)}: 부채 부담 낮음~보통")
        elif de >= 200:
            score -= 2
            cautions.append(f"부채비율(D/E) {_fmt_num(de, digits=1)}: 레버리지 높음")
        elif de >= 120:
            score -= 1
            reasons.append(f"부채비율(D/E) {_fmt_num(de, digits=1)}: 부채 부담 큼")

    cr = raw.get("current_ratio")
    if cr is not None:
        if cr >= 1.5:
            score += 1
            reasons.append(f"유동비율 {_fmt_num(cr, digits=2)}: 단기 지급능력 양호")
        elif cr < 1.0:
            score -= 1
            cautions.append(f"유동비율 {_fmt_num(cr, digits=2)}: 단기 유동성 주의")

    fcf = raw.get("free_cashflow")
    if fcf is not None:
        if fcf > 0:
            score += 1
            reasons.append(f"잉여현금흐름(FCF) 양수: {_fmt_large(fcf)}")
        else:
            score -= 1
            cautions.append("잉여현금흐름(FCF)이 음수입니다.")

    # 4) 밸류에이션 · 배당
    pe = raw.get("trailing_pe")
    score += _score_per(pe, reasons=reasons, cautions=cautions)

    peg = raw.get("peg")
    if peg is not None:
        if 0 < peg <= 1.2:
            score += 1
            reasons.append(f"PEG {_fmt_num(peg, digits=2)}: 성장 대비 가격 매력")
        elif peg > 2.5:
            score -= 1
            reasons.append(f"PEG {_fmt_num(peg, digits=2)}: 성장 대비 가격 부담")

    pbr = raw.get("price_to_book")
    if pbr is not None:
        if pbr <= 1.5:
            score += 1
            reasons.append(f"PBR {_fmt_num(pbr, digits=2)}: 자산가치 대비 낮은 편")
        elif pbr >= 5:
            score -= 1
            reasons.append(f"PBR {_fmt_num(pbr, digits=2)}: 자산가치 대비 높은 편")

    score += _score_dividend(raw.get("dividend_yield"), reasons=reasons)

    recommendation = score_to_recommendation(score)

    return {
        "fundamental_score": int(score),
        "recommendation": recommendation,
        "reasons": reasons,
        "cautions": cautions,
        "metrics": snapshot["metrics"],
        "report": report,
        "data_available": True,
        "error": None,
        "company_name": snapshot["raw"].get("short_name", ticker),
    }


def score_growth_potential(snapshot: dict) -> tuple[int, list[str]]:
    """
    시총 상위권 밖 후보 중 '우량주 잠재력' 빠른 점수.
    analyze_fundamentals와 동일 raw 필드를 사용한다.
    """
    raw = snapshot.get("raw") or {}
    if not snapshot.get("data_available"):
        return 0, []

    pts = 0
    tags: list[str] = []

    rev_g = raw.get("revenue_growth_info") or raw.get("revenue_yoy")
    if rev_g is not None:
        if rev_g >= 10:
            pts += 2
            tags.append(f"매출성장 {_fmt_pct(rev_g)}")
        elif rev_g >= 5:
            pts += 1
            tags.append(f"매출성장 {_fmt_pct(rev_g)}")

    streak = int(raw.get("revenue_streak") or 0)
    if streak >= 3:
        pts += 2
        tags.append(f"매출 {streak}년 연속↑")
    elif streak == 2:
        pts += 1

    debt_yoy = raw.get("debt_yoy")
    if debt_yoy is not None and debt_yoy <= -3:
        pts += 2
        tags.append(f"부채↓ {_fmt_pct(-debt_yoy)}")
    elif raw.get("debt_to_equity") is not None and raw["debt_to_equity"] <= 80:
        pts += 1
        tags.append("낮은 부채비율")

    eps_g = raw.get("eps_growth") or raw.get("eps_yoy_hist")
    if eps_g is not None and eps_g >= 5:
        pts += 1
        tags.append(f"EPS성장 {_fmt_pct(eps_g)}")

    if raw.get("margin_expanding") is True:
        pts += 1
        tags.append("마진 개선")

    rd_yoy = raw.get("rd_yoy")
    if rd_yoy is not None and rd_yoy >= 5:
        pts += 1
        tags.append(f"R&D↑ {_fmt_pct(rd_yoy)}")

    op_m = raw.get("operating_margin")
    if op_m is not None and op_m >= 10:
        pts += 1
        tags.append(f"영업이익률 {_fmt_pct(op_m)}")

    fcf = raw.get("free_cashflow")
    if fcf is not None and fcf > 0:
        pts += 1
        tags.append("FCF 양수")

    roe = raw.get("roe")
    if roe is not None and roe >= ROE_GOOD:
        pts += 2 if roe >= ROE_EXCELLENT else 1
        tags.append(f"ROE {_fmt_pct(roe)}")

    pe = raw.get("trailing_pe")
    if pe is not None and PER_FAIR_LO <= pe <= PER_FAIR_HI:
        pts += 2 if PER_SWEET_LO <= pe <= PER_SWEET_HI else 1
        tags.append(f"PER {_fmt_num(pe, digits=1)}")

    div_y = raw.get("dividend_yield")
    if div_y is not None and div_y >= DIV_MODEST:
        pts += 2 if div_y >= DIV_EXCELLENT else 1
        tags.append(f"배당 {_fmt_pct(div_y)}")

    if raw.get("trailing_eps") and raw.get("forward_eps"):
        if raw["forward_eps"] > raw["trailing_eps"] * 1.05:
            pts += 1
            tags.append("Forward EPS↑")

    return pts, tags


def pick_growth_potential_listings(
    candidates: list[dict],
    *,
    count: int = 20,
    exclude_tickers: set[str] | None = None,
    workers: int = 16,
    min_score: int = GROWTH_POTENTIAL_MIN_SCORE,
    fast: bool = True,
) -> list[dict]:
    """후보 목록에서 펀더멘털 잠재력 점수 상위 count개를 고른다."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    exclude = exclude_tickers or set()
    pool = [c for c in candidates if str(c.get("ticker", "")) not in exclude]
    if not pool or count <= 0:
        return []

    scored: list[tuple[int, dict, list[str]]] = []
    fetch = fetch_fundamental_snapshot_fast if fast else fetch_fundamental_snapshot

    def _screen_one(meta: dict) -> tuple[int, dict, list[str]] | None:
        ticker = str(meta["ticker"])
        try:
            snap = fetch(ticker)
            if not snap.get("data_available"):
                return None
            pts, tags = score_growth_potential(snap)
            out = dict(meta)
            out["tier"] = "growth_potential"
            out["growth_potential_score"] = pts
            out["potential_tags"] = ", ".join(tags) if tags else ""
            return pts, out, tags
        except Exception:
            pass
        return None

    w = max(1, min(int(workers), 12))
    with ThreadPoolExecutor(max_workers=w) as ex:
        futures = {ex.submit(_screen_one, m): m for m in pool}
        for fut in as_completed(futures):
            row = fut.result()
            if row:
                scored.append(row)

    qualified = [row for row in scored if row[0] >= min_score]
    pick_pool = qualified if len(qualified) >= count else scored
    pick_pool.sort(key=lambda x: (-x[0], str(x[1].get("name", ""))))
    scored = pick_pool
    out: list[dict] = []
    for rank, (_, meta, _) in enumerate(scored[:count], start=1):
        meta = dict(meta)
        meta["marcap_rank"] = None
        meta["potential_rank"] = rank
        out.append(meta)
    return out
