"""수동 수집한 구성 변경일 ETF PDF를 월말 스냅샷과 결합한다."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.etf_pdf.loader import read_snapshot

from .core import PortfolioError


def combine_pdf_snapshots(monthly: pd.DataFrame, event_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """동일 날짜 원본이 일치할 때만 중복을 제거하고 이벤트 PDF를 추가한다."""
    files = sorted(event_dir.glob("229200_*.csv")) if event_dir.is_dir() else []
    events = [read_snapshot(path) for path in files]
    summaries = pd.DataFrame([item.summary for item in events])
    if not events:
        return monthly.copy(), summaries
    event_equities = pd.concat([item.equities for item in events], ignore_index=True)
    monthly = monthly.copy()
    monthly["snapshot_date"] = pd.to_datetime(monthly["snapshot_date"])
    if monthly.duplicated(["snapshot_date", "ticker"]).any():
        raise PortfolioError("월말 ETF 스냅샷 종목·날짜 키가 중복됩니다")
    overlap = set(monthly["snapshot_date"]) & set(event_equities["snapshot_date"])
    for date in overlap:
        left = monthly.loc[monthly["snapshot_date"].eq(date), "source_sha256"].unique()
        right = event_equities.loc[event_equities["snapshot_date"].eq(date), "source_sha256"].unique()
        if len(left) != 1 or len(right) != 1 or left[0] != right[0]:
            raise PortfolioError(f"월말·이벤트 ETF PDF 원본이 다릅니다: {date.date()}")
    added = event_equities[~event_equities["snapshot_date"].isin(overlap)]
    combined = pd.concat([monthly, added], ignore_index=True)
    return combined.sort_values(["snapshot_date", "ticker"], ignore_index=True), summaries


def audit_first_day_weights(transitions: pd.DataFrame, calendar: pd.DatetimeIndex,
                            daily_weights: pd.DataFrame,
                            announcements: pd.DataFrame | None = None) -> pd.DataFrame:
    """A일 종가 주문 후보에는 A일 PDF의 당일 수익률 반영 전 비중만 연결한다."""
    positions = {date: i for i, date in enumerate(calendar)}
    weights = daily_weights.set_index(["date", "ticker"])
    notices = {}
    if announcements is not None:
        notice_frame = announcements.copy()
        notice_frame["변경적용일"] = pd.to_datetime(notice_frame["변경적용일"])
        notice_frame["공지일"] = pd.to_datetime(notice_frame["공지일"])
        notice_frame = notice_frame[notice_frame["변경적용일"].dt.year.between(2020, 2024)].copy()
        if notice_frame["변경적용일"].duplicated().any():
            raise PortfolioError("동일 구성 변경일 공지가 중복됩니다")
        notices = notice_frame.set_index("변경적용일").to_dict("index")
    rows = []
    for event in transitions.itertuples():
        b = pd.Timestamp(event.effective_date)
        if b.year not in range(2020, 2025) or not (event.added_count or event.removed_count):
            continue
        if b not in positions or positions[b] == 0:
            raise PortfolioError(f"구성 변경일의 직전 거래일이 없습니다: {b.date()}")
        a = calendar[positions[b] - 1]
        signal = calendar[positions[b] - 2] if positions[b] >= 2 else pd.NaT
        notice = notices.get(b, {})
        notice_date = notice.get("공지일", pd.NaT)
        notice_known = bool(pd.notna(signal) and pd.notna(notice_date) and notice_date <= signal)
        on_a = weights.loc[a] if a in weights.index.get_level_values("date") else pd.DataFrame()
        if on_a.empty or not on_a["anchor_date"].eq(a).all():
            raise PortfolioError(f"A일 PDF 비중이 없습니다: {a.date()}")
        if on_a["weight_before_return"].isna().any():
            raise PortfolioError(f"A일 PDF의 수익률 반영 전 비중이 결측입니다: {a.date()}")
        added = [] if pd.isna(event.added) else str(event.added).split(",")
        present = [ticker for ticker in added if ticker in on_a.index and on_a.loc[ticker, "weight_before_return"] > 0]
        absent = [ticker for ticker in added if ticker not in present]
        first_day_weight = float(on_a.loc[present, "weight_before_return"].sum()) if present else 0.0
        rows.append({"effective_date": b, "execution_date": a, "weight_date": a,
                     "signal_date": signal, "notice_date": notice_date,
                     "notice_source_url": notice.get("링크", ""),
                     "notice_known_by_signal": notice_known,
                     "weight_column": "weight_before_return", "source_file": on_a["source_file"].iloc[0],
                     "source_sha256": on_a["source_sha256"].iloc[0],
                     "new_tickers": ",".join(added), "new_tickers_in_A_pdf": ",".join(present),
                     "new_tickers_absent_from_A_pdf": ",".join(absent),
                     "new_ticker_count": len(added), "new_tickers_in_A_count": len(present),
                     "new_ticker_weight_in_A": first_day_weight,
                     "first_day_adjustment_candidate": bool(notice_known and added and not absent),
                     "correction_review": "not_checked",
                     "availability_basis": "KRX_general_preopen_rule"})
    return pd.DataFrame(rows).sort_values("effective_date", ignore_index=True)
