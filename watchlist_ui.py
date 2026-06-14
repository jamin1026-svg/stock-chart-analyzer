from __future__ import annotations

import re

import pandas as pd
import streamlit as st
from st_aggrid import AgGrid, DataReturnMode, GridOptionsBuilder, GridUpdateMode, JsCode

from watchlist import (
    add_item as watchlist_add_item,
    load_watchlist,
    query_for_item,
    remove_item as watchlist_remove_item,
    watchlist_ticker_set,
)

_STAR_COL = "⭐"
_ROW_NO_COL = "순번"

# CSV 필드 → 표 헤더(한글). field=헤더라서 열 이름이 항상 보임
_DISPLAY_RENAME = {
    "region": "지역",
    "name": "종목명",
    "combined_score": "종합",
    "technical_score": "기술",
    "fundamental_score": "펀더",
    "recommendation": "등급",
    "reasons": "요약",
}

# 표에서 제거할 열 (ticker·_in_wl은 관심종목 추가용으로만 숨김 유지)
_HIDE_COLS = frozenset({
    "ticker",
    "close",
    "potential_tags",
    "fundamental_recommendation",
    "signal_score",
    "forward_score",
    "forward_recommendation",
    "marcap_rank",
    "market",
    "scanned_at",
    "tier",
    "_in_wl",
})

_REC_SHORT = {
    "STRONG_BUY": "강매수",
    "BUY": "매수",
    "WEAK_BUY": "약매수",
    "HOLD": "보유",
    "WEAK_SELL": "약매도",
    "SELL": "매도",
    "STRONG_SELL": "강매도",
}

# 컬럼별 너비 (헤더 글자가 잘리지 않게 minWidth ≥ 헤더 길이)
_COL_SPECS: dict[str, dict] = {
    _ROW_NO_COL: {
        "header_name": _ROW_NO_COL,
        "width": 52,
        "minWidth": 52,
        "maxWidth": 56,
        "pinned": "left",
        "filter": False,
        "sortable": False,
    },
    "지역": {"header_name": "지역", "width": 62, "minWidth": 62},
    "종목명": {
        "header_name": "종목명",
        "pinned": "left",
        "minWidth": 120,
    },
    "종합": {"header_name": "종합", "width": 58, "minWidth": 58},
    "기술": {"header_name": "기술", "width": 58, "minWidth": 58},
    "펀더": {"header_name": "펀더", "width": 58, "minWidth": 58},
    "등급": {"header_name": "등급", "width": 68, "minWidth": 68},
    "요약": {
        "header_name": "요약",
        "flex": 2,
        "minWidth": 280,
        "wrapText": True,
        "autoHeight": True,
        "cellClass": "wl-reasons-cell",
    },
    "ticker": {"hide": True},
    "forward_score": {"hide": True},
    "forward_recommendation": {"hide": True},
    "marcap_rank": {"hide": True},
    "market": {"hide": True},
    "scanned_at": {"hide": True},
    "tier": {"hide": True},
    "_in_wl": {"hide": True},
}

_BTN_RENDERER = JsCode(
    """
class AddBtnRenderer {
    init(params) {
        this.eGui = document.createElement('span');
        this.eGui.style.display = 'flex';
        this.eGui.style.justifyContent = 'center';
        this.eGui.style.alignItems = 'center';
        this.eGui.style.height = '100%';
        if (params.data && params.data._in_wl === true) {
            this.eGui.innerHTML = '<span style="color:#0d8050;font-weight:700;font-size:1.05rem;">✓</span>';
            return;
        }
        const btn = document.createElement('button');
        btn.textContent = '추가';
        btn.classList.add('wl-add-btn');
        btn.addEventListener('click', (e) => {
            e.stopPropagation();
            params.node.setSelected(true);
        });
        this.eGui.appendChild(btn);
    }
    getGui() { return this.eGui; }
    refresh(params) {
        this.init(params);
        return true;
    }
}
"""
)

_REC_CELL_STYLE = JsCode(
    """
function(params) {
    const v = (params.value || '').toString();
    if (v.includes('강매수') || v.includes('STRONG_BUY')) {
        return {color: '#0d8050', fontWeight: '600'};
    }
    if (v.includes('약매수') || v.includes('WEAK_BUY')) {
        return {color: '#1a7f4e', fontWeight: '500'};
    }
    if (v === '매수' || v.includes('BUY')) {
        return {color: '#1a7f4e', fontWeight: '500'};
    }
    if (v.includes('매도') || v.includes('SELL')) {
        return {color: '#c0392b', fontWeight: '600'};
    }
    if (v.includes('보유') || v.includes('HOLD')) {
        return {color: '#6b7280'};
    }
    return null;
}
"""
)

_GRID_CSS = """
<style>
div[data-testid="stAgGrid"] .ag-root-wrapper {
    border-radius: 10px;
    border: 1px solid rgba(49, 51, 63, 0.12);
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
}
div[data-testid="stAgGrid"] .ag-header {
    background: linear-gradient(180deg, #f8fafc 0%, #eef2f7 100%) !important;
    border-bottom: 2px solid #0068C9;
    min-height: 42px !important;
    z-index: 2;
}
div[data-testid="stAgGrid"] .ag-header-viewport,
div[data-testid="stAgGrid"] .ag-pinned-left-header {
    overflow: visible !important;
}
div[data-testid="stAgGrid"] .ag-header-cell {
    padding-left: 8px;
    padding-right: 8px;
}
div[data-testid="stAgGrid"] .ag-header-cell-label {
    font-weight: 700;
    font-size: 0.82rem;
    color: #111827 !important;
    overflow: visible !important;
}
div[data-testid="stAgGrid"] .ag-header-cell-text {
    overflow: visible !important;
    text-overflow: clip !important;
    white-space: nowrap;
}
div[data-testid="stAgGrid"] .ag-cell {
    font-size: 0.78rem;
    line-height: 1.35;
    padding-left: 8px;
    padding-right: 8px;
    color: #1f2937;
}
div[data-testid="stAgGrid"] .ag-cell.wl-reasons-cell,
div[data-testid="stAgGrid"] .ag-cell[col-id="요약"] {
    white-space: pre-wrap !important;
    line-height: 1.45;
    padding-top: 6px;
    padding-bottom: 6px;
    overflow: visible;
}
div[data-testid="stAgGrid"] .ag-row {
    align-items: flex-start;
}
div[data-testid="stAgGrid"] .ag-row-odd {
    background-color: #fafbfc;
}
div[data-testid="stAgGrid"] .ag-row-hover {
    background-color: #eef6ff !important;
}
div[data-testid="stAgGrid"] .wl-add-btn {
    background: linear-gradient(180deg, #0068C9 0%, #005aad 100%);
    color: #fff;
    border: none;
    border-radius: 4px;
    padding: 2px 8px;
    font-size: 0.72rem;
    font-weight: 600;
    cursor: pointer;
    box-shadow: 0 1px 2px rgba(0,0,0,0.12);
}
div[data-testid="stAgGrid"] .wl-add-btn:hover {
    filter: brightness(1.08);
}
</style>
"""


def _show_flash_message() -> None:
    msg = st.session_state.pop("_watchlist_flash", None)
    kind = st.session_state.pop("_watchlist_flash_kind", "info")
    if not msg:
        return
    if kind == "success":
        st.success(msg)
    elif kind == "warning":
        st.warning(msg)
    else:
        st.info(msg)


def _flash(msg: str, *, kind: str = "info") -> None:
    st.session_state["_watchlist_flash"] = msg
    st.session_state["_watchlist_flash_kind"] = kind


def render_watchlist_sidebar(*, home_page: str = "app.py") -> None:
    """사이드바 관심종목 목록 (스크리너·분석 페이지 공용)."""
    st.sidebar.markdown("### ⭐ 관심종목")
    st.sidebar.caption("저장 위치: `watchlist.json`")

    remove_ticker = st.session_state.pop("_wl_remove_ticker", None)
    if remove_ticker:
        ok, msg = watchlist_remove_item(remove_ticker)
        _flash(msg, kind="success" if ok else "warning")
        st.rerun()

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
        c_open, c_del = st.sidebar.columns(2)
        with c_open:
            if st.button("분석 열기", key=f"wl_open_{ticker}", use_container_width=True):
                st.session_state["stock_query"] = query_for_item(item)
                st.session_state["_force_analyze"] = True
                st.switch_page(home_page)
        with c_del:
            if st.button("삭제", key=f"wl_del_{ticker}", use_container_width=True):
                st.session_state["_wl_remove_ticker"] = ticker
                st.rerun()


def _short_rec(val: object) -> str:
    s = str(val or "").strip()
    if not s or s in ("nan", "—"):
        return "—"
    for key, label in _REC_SHORT.items():
        if key in s:
            return label
    return s


def _format_reasons_for_display(text: object) -> str:
    """요약을 줄바꿈·짧은 문장으로 정리."""
    s = str(text or "").strip()
    if not s or s in ("nan", "—"):
        return "—"

    def _rec_label(fragment: str) -> str:
        out = fragment
        for key, label in _REC_SHORT.items():
            out = out.replace(key, label)
        return out

    lines: list[str] = []

    tech_m = re.search(r"\[기술\]\s*(.*?)(?=\s*/\s*|\s*$)", s)
    if tech_m:
        tech = re.sub(r"점수 \+\d+ → ", "", tech_m.group(1))
        tech = _rec_label(tech)
        tech = re.sub(r"\s+", " ", tech).strip()
        if tech:
            lines.append(f"▸ 기술 {tech}")

    fund_hdr = re.search(r"\[펀더멘털\]\s*(.*?)(?=\s*\||\s*$)", s)
    if fund_hdr:
        fh = re.sub(r"점수 \+\d+ → ", "", fund_hdr.group(1))
        fh = _rec_label(fh).strip()
        if fh:
            lines.append(f"▸ 펀더 {fh}")

    fund_m = re.search(r"\[펀더\]\s*(.+)$", s)
    if fund_m:
        bits = [b.strip() for b in fund_m.group(1).split("·") if b.strip()]
        for bit in bits[:5]:
            bit = re.sub(r"\(연간\)|\(분기\)", "", bit)
            bit = re.sub(r"YoY\s*", "", bit)
            bit = re.sub(r"\s+", " ", bit).strip()
            if bit:
                lines.append(f"  · {bit}")

    if lines:
        return "\n".join(lines)

    fallback = s.replace(" · ", "\n· ")
    fallback = fallback.replace(" / ", "\n").replace(" | ", "\n")
    return _rec_label(fallback)


def _format_display_df(df: pd.DataFrame, wl_set: set[str]) -> pd.DataFrame:
    """표시용 포맷 + ⭐·순번 열, 컬럼명 한글화(헤더 표시)."""
    out = df.reset_index(drop=True).copy()
    out = out.drop(columns=list(_HIDE_COLS - {"_in_wl", "ticker", "tier"}), errors="ignore")

    for col in ("combined_score", "technical_score", "fundamental_score"):
        if col in out.columns:
            out[col] = out[col].apply(
                lambda x: int(float(x)) if pd.notna(x) and str(x) not in ("", "nan") else "—"
            )

    for col in ("recommendation",):
        if col in out.columns:
            out[col] = out[col].apply(_short_rec)

    rename_map = {k: v for k, v in _DISPLAY_RENAME.items() if k in out.columns}
    out = out.rename(columns=rename_map)

    if "요약" in out.columns:
        out["요약"] = out["요약"].apply(_format_reasons_for_display)

    n = len(out)
    if "ticker" in out.columns:
        tickers = out["ticker"].astype(str)
    elif "티커" in out.columns:
        tickers = out["티커"].astype(str)
    else:
        tickers = pd.Series([""] * n, index=out.index, dtype=str)

    out["_in_wl"] = [str(t).strip().upper() in wl_set for t in tickers]
    out.insert(0, _ROW_NO_COL, range(1, len(out) + 1))
    out.insert(0, _STAR_COL, "")
    return out


def _pick_field(row: dict, *keys: str) -> str:
    for key in keys:
        val = row.get(key)
        if val is not None and str(val).strip() not in ("", "nan"):
            return str(val).strip()
    return ""


def _selected_row_dict(grid_response: dict) -> dict | None:
    rows = grid_response.get("selected_rows")
    if rows is None:
        return None
    if isinstance(rows, pd.DataFrame):
        if rows.empty:
            return None
        return rows.iloc[0].to_dict()
    if isinstance(rows, list):
        return rows[0] if rows else None
    return None


def _name_column_width(names: pd.Series) -> int:
    """종목명 전체가 보이도록 열 너비 계산."""
    if names.empty:
        return 140
    max_chars = int(names.astype(str).str.len().max())
    return min(320, max(120, max_chars * 11 + 24))


def _apply_column_spec(gb: GridOptionsBuilder, col: str, spec: dict) -> None:
    if spec.get("hide"):
        gb.configure_column(col, hide=True)
        return

    kwargs: dict = {
        "header_name": spec.get("header_name", col),
        "filter": spec.get("filter", True),
        "sortable": spec.get("sortable", True),
        "resizable": True,
        "wrapText": spec.get("wrapText", False),
        "autoHeight": spec.get("autoHeight", False),
        "wrapHeaderText": True,
        "autoHeaderHeight": True,
    }
    if spec.get("filter") is False:
        kwargs["filter"] = False
    if spec.get("sortable") is False:
        kwargs["sortable"] = False
    if spec.get("pinned"):
        kwargs["pinned"] = spec["pinned"]
    if spec.get("suppressSizeToFit"):
        kwargs["suppressSizeToFit"] = True
    if "flex" in spec:
        kwargs["flex"] = spec["flex"]
        kwargs["minWidth"] = spec.get("minWidth", 80)
        if "maxWidth" in spec:
            kwargs["maxWidth"] = spec["maxWidth"]
    elif "width" in spec:
        kwargs["width"] = spec["width"]
        kwargs["minWidth"] = spec.get("minWidth", spec["width"])
        if "maxWidth" in spec:
            kwargs["maxWidth"] = spec["maxWidth"]
    elif "minWidth" in spec:
        kwargs["minWidth"] = spec["minWidth"]

    if spec.get("tooltipField"):
        kwargs["tooltipField"] = spec["tooltipField"]
    if spec.get("cellClass"):
        kwargs["cellClass"] = spec["cellClass"]

    if col in ("등급", "recommendation"):
        kwargs["cellStyle"] = _REC_CELL_STYLE

    gb.configure_column(col, **kwargs)


def _build_grid_options(display: pd.DataFrame) -> dict:
    gb = GridOptionsBuilder.from_dataframe(display)
    gb.configure_default_column(
        editable=False,
        filter=True,
        sortable=True,
        resizable=True,
        wrapText=False,
        autoHeight=False,
        minWidth=48,
    )

    gb.configure_column(
        _STAR_COL,
        header_name=_STAR_COL,
        cellRenderer=_BTN_RENDERER,
        width=58,
        minWidth=58,
        maxWidth=58,
        pinned="left",
        filter=False,
        sortable=False,
        suppressMenu=True,
        resizable=False,
        wrapHeaderText=True,
        autoHeaderHeight=True,
    )

    name_width = (
        _name_column_width(display["종목명"]) if "종목명" in display.columns else 140
    )

    for col in display.columns:
        if col == _STAR_COL:
            continue
        spec = dict(_COL_SPECS.get(col, {"flex": 1, "minWidth": 100}))
        if col == "종목명":
            spec["width"] = name_width
            spec["minWidth"] = name_width
        _apply_column_spec(gb, col, spec)

    gb.configure_selection(selection_mode="single", use_checkbox=False)
    gb.configure_grid_options(
        domLayout="normal",
        suppressRowClickSelection=True,
        animateRows=True,
        headerHeight=42,
        suppressColumnVirtualisation=False,
        tooltipShowDelay=300,
        autoHeaderHeight=True,
    )
    return gb.build()


def _grid_height(display: pd.DataFrame) -> int:
    """요약 줄 수에 맞춰 표 높이 추정."""
    header = 50
    total = header
    summary_col = "요약" if "요약" in display.columns else None
    for _, row in display.iterrows():
        if summary_col:
            line_count = str(row.get(summary_col, "")).count("\n") + 1
        else:
            line_count = 1
        total += max(36, min(120, 20 * line_count + 12))
    return min(920, max(280, total))


def render_screener_results_with_watchlist(
    df: pd.DataFrame,
    *,
    key_prefix: str,
) -> None:
    """AgGrid 표 — ⭐ 열 버튼 + 컬럼 비율·줄바꿈."""
    _show_flash_message()

    if df.empty:
        st.caption("표시할 종목이 없습니다.")
        return

    st.markdown(_GRID_CSS, unsafe_allow_html=True)

    raw = df.reset_index(drop=True)
    wl_set = watchlist_ticker_set()
    display = _format_display_df(raw, wl_set)
    row_h = _grid_height(display)

    grid_response = AgGrid(
        display,
        gridOptions=_build_grid_options(display),
        update_mode=GridUpdateMode.SELECTION_CHANGED,
        data_return_mode=DataReturnMode.FILTERED_AND_SORTED,
        fit_columns_on_grid_load=False,
        allow_unsafe_jscode=True,
        height=row_h,
        theme="streamlit",
        key=f"{key_prefix}_ag_{len(wl_set)}",
    )

    picked = _selected_row_dict(grid_response)
    if picked and not picked.get("_in_wl"):
        ticker = _pick_field(picked, "티커", "ticker")
        name = _pick_field(picked, "종목명", "name") or ticker
        if ticker:
            ok, msg = watchlist_add_item(
                ticker=ticker,
                name=name,
                query=name,
            )
            _flash(msg, kind="success" if ok else "warning")
            st.rerun()

    st.caption(f"**{_STAR_COL} 추가** → 관심종목")


def render_screener_tabs_with_watchlist(df: pd.DataFrame, *, key_prefix: str = "scr") -> None:
    """국내·해외 탭 + AgGrid."""
    sort_cols = ["combined_score", "signal_score", "technical_score"]
    sort_col = next((c for c in sort_cols if c in df.columns), None)

    kr_df = df[df["region"] == "국내"].copy() if "region" in df.columns else pd.DataFrame()
    us_df = df[df["region"] == "해외"].copy() if "region" in df.columns else pd.DataFrame()
    if sort_col:
        if not kr_df.empty:
            kr_df = kr_df.sort_values(sort_col, ascending=False)
        if not us_df.empty:
            us_df = us_df.sort_values(sort_col, ascending=False)

    tab_kr, tab_us = st.tabs([f"🇰🇷 국내 ({len(kr_df)})", f"🇺🇸 해외 ({len(us_df)})"])
    with tab_kr:
        render_screener_results_with_watchlist(kr_df, key_prefix=f"{key_prefix}_kr")
    with tab_us:
        render_screener_results_with_watchlist(us_df, key_prefix=f"{key_prefix}_us")
