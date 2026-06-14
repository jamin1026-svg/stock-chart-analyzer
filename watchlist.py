from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

WATCHLIST_PATH = Path(__file__).resolve().parent / "watchlist.json"
MAX_ITEMS = 50


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def load_watchlist() -> list[dict[str, Any]]:
    """저장된 관심종목 목록을 반환한다."""
    if not WATCHLIST_PATH.is_file():
        return []
    try:
        raw = json.loads(WATCHLIST_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    items = raw.get("items") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        return []
    out: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, dict) and item.get("ticker"):
            out.append(item)
    return out


def save_watchlist(items: list[dict[str, Any]]) -> None:
    """관심종목 목록을 파일에 저장한다."""
    payload = {"version": 1, "updated_at": _now_iso(), "items": items}
    WATCHLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    WATCHLIST_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _normalize_ticker(ticker: str) -> str:
    return ticker.strip().upper()


def find_item(items: list[dict[str, Any]], ticker: str) -> dict[str, Any] | None:
    key = _normalize_ticker(ticker)
    for item in items:
        if _normalize_ticker(str(item.get("ticker", ""))) == key:
            return item
    return None


def is_in_watchlist(ticker: str) -> bool:
    """관심종목에 이미 있는지."""
    return find_item(load_watchlist(), ticker) is not None


def watchlist_ticker_set() -> set[str]:
    """관심종목 티커 집합 (대문자)."""
    return {_normalize_ticker(str(i.get("ticker", ""))) for i in load_watchlist() if i.get("ticker")}


def display_label(item: dict[str, Any]) -> str:
    """UI용 한 줄 라벨 (이름 + 티커)."""
    name = (item.get("name") or "").strip()
    ticker = str(item.get("ticker", ""))
    if name and name != ticker:
        return f"{name} ({ticker})"
    return ticker


def query_for_item(item: dict[str, Any]) -> str:
    """검색창에 넣을 문자열(이름 우선)."""
    q = (item.get("query") or "").strip()
    if q:
        return q
    name = (item.get("name") or "").strip()
    if name:
        return name
    return str(item.get("ticker", ""))


def add_item(
    *,
    ticker: str,
    name: str | None = None,
    query: str | None = None,
    note: str | None = None,
) -> tuple[bool, str]:
    """
    관심종목에 추가한다.
    Returns: (성공 여부, 사용자 메시지)
    """
    ticker_n = _normalize_ticker(ticker)
    if not ticker_n:
        return False, "티커가 비어 있습니다."

    items = load_watchlist()
    if find_item(items, ticker_n):
        return False, "이미 관심종목에 있습니다."

    if len(items) >= MAX_ITEMS:
        return False, f"관심종목은 최대 {MAX_ITEMS}개까지 저장할 수 있습니다."

    label = (name or "").strip() or ticker_n
    items.append(
        {
            "ticker": ticker_n,
            "name": label,
            "query": (query or "").strip() or label,
            "note": (note or "").strip(),
            "added_at": _now_iso(),
        }
    )
    save_watchlist(items)
    return True, f"관심종목에 추가: {display_label(items[-1])}"


def remove_item(ticker: str) -> tuple[bool, str]:
    """관심종목에서 제거한다."""
    ticker_n = _normalize_ticker(ticker)
    items = load_watchlist()
    new_items = [i for i in items if _normalize_ticker(str(i.get("ticker", ""))) != ticker_n]
    if len(new_items) == len(items):
        return False, "목록에 없는 종목입니다."
    save_watchlist(new_items)
    return True, "관심종목에서 삭제했습니다."


def update_note(ticker: str, note: str) -> tuple[bool, str]:
    """메모만 수정한다."""
    ticker_n = _normalize_ticker(ticker)
    items = load_watchlist()
    hit = find_item(items, ticker_n)
    if not hit:
        return False, "목록에 없는 종목입니다."
    hit["note"] = note.strip()
    save_watchlist(items)
    return True, "메모를 저장했습니다."
