"""공시로 유형을 확인한 액면분할·무상증자의 가격 단절 검증."""

import numpy as np
import pandas as pd

REQUIRED = {"ticker", "company", "event_type", "event_date", "record_date",
            "shares_after_per_before", "source_url"}


def triage_base_adjustments(cases, validated_events):
    """기준가 변경 후보를 정량 분류한다. 행사 유형은 공시 없이는 확정하지 않는다."""
    out = cases.loc[cases.base_adjustment].copy()
    out["date"] = pd.to_datetime(out.date)
    checked = validated_events[["ticker", "event_date", "event_type", "status", "source_url"]].rename(
        columns={"event_date": "date", "event_type": "verified_type",
                 "status": "verification_status", "source_url": "verification_source"})
    out = out.merge(checked, on=["ticker", "date"], how="left", validate="one_to_one")
    out["previous_raw_close"] = out.close / (1 + out.raw_return)
    out["implied_share_factor"] = out.previous_raw_close / out.base_price
    out["reference_change_abs"] = (out.base_price / out.previous_raw_close - 1).abs()
    out["return_error_abs"] = (out.adjusted_return - out.krx_base_return).abs()
    out["calendar_hint"] = np.where((out.date.dt.month == 12) & (out.date.dt.day >= 20),
                                    "late_december", "")
    out["review_priority"] = np.select(
        [out.return_error_abs.gt(0.005) | out.return_error_abs.isna(),
         out.reference_change_abs.ge(0.20), out.reference_change_abs.ge(0.05)],
        ["price_or_gap", "large_reference_change", "medium_reference_change"],
        default="small_reference_change")
    out["classification_status"] = np.where(out.verified_type.notna(), "disclosure_verified", "needs_disclosure")
    return out.sort_values(["classification_status", "review_priority", "date", "ticker"],
                           ignore_index=True)


def validate_split_bonus(events, prices, krx, calendar, tolerance=0.005):
    """원종가·보정 수정종가·KRX 기준가를 비교하되 거래정지 간격은 진단만 한다."""
    missing = REQUIRED - set(events)
    if missing:
        raise ValueError(f"기업행사 원장 필수 열 누락: {sorted(missing)}")
    events = events.copy()
    events["ticker"] = events.ticker.astype(str).str.zfill(6)
    events["event_date"] = pd.to_datetime(events.event_date)
    events["record_date"] = pd.to_datetime(events.record_date)
    for column in ("pre_issue_shares", "issued_shares"):
        if column not in events:
            events[column] = np.nan
        events[column] = pd.to_numeric(events[column], errors="coerce")
    if events.duplicated(["ticker", "event_date"]).any():
        raise ValueError("기업행사 원장에 중복된 종목·날짜가 있습니다")
    if (~events.event_type.isin(["stock_split", "bonus_issue"])).any():
        raise ValueError("지원하지 않는 기업행사 유형")
    if (events.shares_after_per_before <= 1).any():
        raise ValueError("행사 후 주식수 배율은 1보다 커야 합니다")
    if events.empty:
        return pd.DataFrame(columns=["ticker", "event_date", "event_type", "status", "source_url"])

    calendar = pd.DatetimeIndex(calendar).sort_values().unique()
    prices = prices.copy()
    prices["date"] = pd.to_datetime(prices.date)
    krx = krx.copy()
    krx["date"] = pd.to_datetime(krx.date)
    price_groups = {ticker: part.set_index("date").sort_index()
                    for ticker, part in prices.groupby("ticker")}
    krx_groups = {ticker: part.set_index("date").sort_index()
                  for ticker, part in krx.groupby("ticker")}
    rows = []
    for event in events.itertuples(index=False):
        date = event.event_date
        day_idx = calendar.get_indexer([date])[0]
        previous_calendar = calendar[day_idx - 1] if day_idx > 0 else pd.NaT
        p = price_groups.get(event.ticker)
        k = krx_groups.get(event.ticker)
        previous_active = pd.NaT
        if k is not None:
            active = k.loc[(k.index < date) & k.close.notna()]
            if not active.empty:
                previous_active = active.index[-1]
        prior_raw = k.at[previous_active, "close"] if k is not None and pd.notna(previous_active) else np.nan
        current_raw = k.at[date, "close"] if k is not None and date in k.index else np.nan
        base = k.at[date, "base_price"] if k is not None and date in k.index else np.nan
        prior_adj = p.at[previous_active, "adjusted_close"] if p is not None and previous_active in p.index else np.nan
        current_adj = p.at[date, "adjusted_close"] if p is not None and date in p.index else np.nan
        consecutive = pd.notna(previous_active) and previous_active == previous_calendar
        raw_return = current_raw / prior_raw - 1 if prior_raw > 0 and current_raw > 0 else np.nan
        adjusted_return = current_adj / prior_adj - 1 if prior_adj > 0 and current_adj > 0 else np.nan
        krx_return = current_raw / base - 1 if base > 0 and current_raw > 0 else np.nan
        return_error = abs(adjusted_return - krx_return)
        implied_factor = prior_raw / base if base > 0 and prior_raw > 0 else np.nan
        if pd.notna(event.pre_issue_shares) and pd.notna(event.issued_shares) and event.pre_issue_shares > 0:
            reference_factor = 1 + event.issued_shares / event.pre_issue_shares
            reference_factor_basis = "issued_shares_over_total_pre_issue_shares"
        else:
            reference_factor = event.shares_after_per_before
            reference_factor_basis = "shareholder_allocation_ratio"
        factor_error = abs(implied_factor / reference_factor - 1)
        if not np.isfinite(return_error) or not np.isfinite(factor_error):
            status = "unavailable"
        elif return_error > tolerance or factor_error > 0.01:
            status = "mismatch"
        elif consecutive:
            status = "pass"
        else:
            status = "cross_gap_diagnostic_only"
        rows.append({
            "ticker": event.ticker, "company": event.company, "event_type": event.event_type,
            "event_date": date, "record_date": event.record_date,
            "previous_active_date": previous_active, "previous_calendar_date": previous_calendar,
            "consecutive_trading_day": consecutive,
            "shares_after_per_before": event.shares_after_per_before,
            "pre_issue_shares": event.pre_issue_shares, "issued_shares": event.issued_shares,
            "reference_share_factor": reference_factor,
            "reference_factor_basis": reference_factor_basis,
            "implied_share_factor": implied_factor, "factor_relative_error": factor_error,
            "previous_raw_close": prior_raw, "raw_close": current_raw,
            "previous_adjusted_close": prior_adj, "adjusted_close": current_adj,
            "krx_base_price": base, "raw_cross_event_return": raw_return,
            "adjusted_cross_event_return": adjusted_return,
            "krx_base_return": krx_return, "adjusted_vs_krx_abs_error": return_error,
            "daily_return_eligible": consecutive and status == "pass", "status": status,
            "source_url": event.source_url, "notes": getattr(event, "notes", ""),
        })
    return pd.DataFrame(rows).sort_values(["event_date", "ticker"]).reset_index(drop=True)
