"""python -m src.rq2_prices universe|collect|build --help"""
import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .actions import triage_base_adjustments, validate_split_bonus
from .core import (
    adjusted_returns,
    combine_returns,
    krx_calendar,
    load_krx_returns,
    normalize_ohlcv,
    universe,
    validate_fallback,
)
from .corrections import apply_price_corrections


def collect(tickers, directory, start, end):
    """PyKRX 수정종가를 종목별로 저장한다. 기존 성공 파일은 유지하고 실패만 재시도한다."""
    from pykrx import stock

    directory.mkdir(parents=True, exist_ok=True)
    status_path = directory.parent / "collection_status.csv"
    previous = pd.read_csv(status_path, dtype={"ticker": str}).set_index("ticker") if status_path.exists() else None
    version = importlib.metadata.version("pykrx")
    results = []
    for index, ticker in enumerate(tickers, 1):
        path = directory / f"{ticker}.parquet"
        same_request = (previous is not None
                        and {"status", "requested_start", "requested_end", "sha256"} <= set(previous.columns)
                        and ticker in previous.index
                        and previous.loc[ticker, "status"] == "ok"
                        and previous.loc[ticker, "requested_start"] == start
                        and previous.loc[ticker, "requested_end"] == end)
        if path.exists() and same_request:
            entry = previous.loc[ticker].to_dict() | {"ticker": ticker}
            actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual_hash == entry["sha256"]:
                results.append(entry)
                print(f"{index}/{len(tickers)} {ticker} existing", flush=True)
                continue
        entry = {"ticker": ticker, "status": "error", "rows": 0, "first": "", "last": "", "sha256": "",
                 "requested_start": start, "requested_end": end, "pykrx_version": version,
                 "checked_at": dt.datetime.now(dt.timezone.utc).isoformat(), "detail": ""}
        try:
            raw = stock.get_market_ohlcv_by_date(start.replace("-", ""), end.replace("-", ""),
                                                 ticker, adjusted=True)
            normalized = normalize_ohlcv(raw, ticker)
            normalized = normalized[(normalized.date >= pd.Timestamp(start)) &
                                    (normalized.date <= pd.Timestamp(end))]
            if normalized.empty:
                entry["status"] = "empty"
            else:
                temporary = path.with_suffix(".tmp")
                normalized.to_parquet(temporary, index=False)
                temporary.replace(path)
                entry.update(status="ok", rows=len(normalized),
                             first=str(normalized.date.min().date()), last=str(normalized.date.max().date()),
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        except Exception as exc:
            entry["detail"] = f"{type(exc).__name__}: {exc}"
        results.append(entry)
        pd.DataFrame(results).to_csv(status_path, index=False)
        print(f"{index}/{len(tickers)} {ticker} {entry['status']} {entry['rows']} {entry['detail']}", flush=True)
    pd.DataFrame(results).to_csv(status_path, index=False)
    return pd.DataFrame(results)


def build(tickers, directory, openapi_dir, out, start, end, min_overlap, max_error,
          overrides_path=None, corrections_path=None, actions_path=None, terminal_events_path=None):
    files = [next((p for p in (directory / f"{ticker}.parquet", directory / f"{ticker}.csv") if p.exists()), None)
             for ticker in tickers]
    present = [p for p in files if p is not None]
    if not present:
        raise ValueError("수정종가 파일이 없습니다")
    parts = []
    for path in present:
        frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, parse_dates=["date"])
        if "adjusted_close" not in frame and "close" in frame:
            frame = frame.rename(columns={"close": "adjusted_close"})
        if "ticker" not in frame:
            frame["ticker"] = path.stem
        frame["ticker"] = frame["ticker"].astype(str).str.zfill(6)
        if "price_source" not in frame:
            frame["price_source"] = "legacy_naver_adjusted" if path.suffix == ".csv" else "external_adjusted"
        parts.append(frame[["ticker", "date", "adjusted_close", "volume", "price_source"]])
    prices = pd.concat(parts, ignore_index=True)
    prices = prices[(prices.date >= pd.Timestamp(start)) & (prices.date <= pd.Timestamp(end))]
    calendar = krx_calendar(openapi_dir, end)
    krx = load_krx_returns(openapi_dir, start, end, tickers)
    uncorrected = adjusted_returns(prices, calendar)
    before = uncorrected[["ticker", "date", "adjusted_return"]].merge(
        krx[["ticker", "date", "krx_ret", "base_price_valid", "base_adjustment", "corp_action"]],
        on=["ticker", "date"], how="inner")
    before["krx_base_return"] = np.expm1(before["krx_ret"])
    before["abs_return_error"] = (before.adjusted_return - before.krx_base_return).abs()
    anomalies = before.loc[before.base_price_valid & before.abs_return_error.gt(0.005),
                           ["ticker", "date", "adjusted_return", "krx_base_return", "abs_return_error",
                            "base_adjustment", "corp_action"]]
    correction_rules = pd.read_csv(corrections_path, dtype={"ticker": str}) if corrections_path and corrections_path.exists() else None
    corrected_prices, correction_audit = apply_price_corrections(prices, correction_rules)
    adjusted = adjusted_returns(corrected_prices, calendar)
    eligibility = validate_fallback(adjusted, krx, min_overlap, max_error)
    eligibility = pd.DataFrame({"ticker": tickers}).merge(eligibility, on="ticker", how="left")
    eligibility["overlap"] = eligibility["overlap"].fillna(0).astype(int)
    eligibility["fallback_allowed"] = eligibility["fallback_allowed"].fillna(False).astype(bool)
    overrides = pd.read_csv(overrides_path, dtype={"ticker": str}) if overrides_path and overrides_path.exists() else None
    combined = combine_returns(adjusted, krx, eligibility, overrides)
    out.mkdir(parents=True, exist_ok=True)
    anomalies.to_csv(out / "detected_price_anomalies.csv", index=False)
    correction_audit.to_csv(out / "price_correction_audit.csv", index=False)
    corrected_prices.sort_values(["ticker", "date"]).to_csv(out / "corrected_prices.csv", index=False)
    pd.DataFrame({"ticker": tickers, "input_file": [str(p) if p else "" for p in files],
                  "status": ["present" if p else "missing" for p in files]}).to_csv(
                      out / "input_status.csv", index=False)
    discrepancies = combined[(combined.adjusted_return - combined.krx_return).abs() > 0.005]
    discrepancies.to_csv(out / "discrepancies.csv", index=False)
    eligibility.to_csv(out / "fallback_validation.csv", index=False)
    cases = krx.loc[krx.base_adjustment | krx.corp_action,
                    ["ticker", "date", "close", "raw_return", "base_price", "krx_ret",
                     "base_adjustment", "corp_action"]].copy()
    cases["krx_base_return"] = np.expm1(cases["krx_ret"])
    cases = cases.merge(adjusted[["ticker", "date", "adjusted_close", "adjusted_return", "price_source"]],
                        on=["ticker", "date"], how="left")
    cases["adjusted_minus_base"] = cases.adjusted_return - cases.krx_base_return
    comparable_event = cases.adjusted_return.notna() & cases.krx_base_return.notna()
    cases["price_audit_status"] = np.where(
        comparable_event & cases.adjusted_minus_base.abs().le(0.005),
        "crosschecked_with_krx",
        np.where(comparable_event, "price_mismatch", "return_missing_or_not_comparable"))
    cases.to_csv(out / "corporate_action_candidates.csv", index=False)
    validated_actions = None
    if actions_path and actions_path.exists():
        actions = pd.read_csv(actions_path, dtype={"ticker": str})
        actions = actions[actions.ticker.isin(tickers) & actions.event_date.between(start, end)]
        validation = validate_split_bonus(actions, corrected_prices, krx, calendar)
        validated_actions = validation
        validation.to_csv(out / "split_bonus_validation.csv", index=False)
        triage = triage_base_adjustments(cases, validation)
        triage.to_csv(out / "base_adjustment_review.csv", index=False)
        unclassified = triage.loc[triage.classification_status.eq("needs_disclosure")]
        unclassified.to_csv(out / "unclassified_base_adjustments.csv", index=False)
        heuristic_only = cases.loc[~cases.base_adjustment & cases.corp_action].copy()
        heuristic_only["review_reason"] = "corp_action_heuristic_without_krx_base_change"
        heuristic_only.to_csv(out / "heuristic_only_action_candidates.csv", index=False)
    combined["corporate_action_candidate"] = combined.base_adjustment.fillna(False).astype(bool) | combined.corp_action.fillna(False).astype(bool)
    combined["verified_action_type"] = ""
    if validated_actions is not None and not validated_actions.empty:
        labels = validated_actions[["ticker", "event_date", "event_type"]].rename(
            columns={"event_date": "date", "event_type": "action_label"})
        combined = combined.merge(labels, on=["ticker", "date"], how="left", validate="one_to_one")
        combined["verified_action_type"] = combined.action_label.fillna("")
        combined = combined.drop(columns="action_label")
    combined["requires_holdings_rule"] = combined.corporate_action_candidate | combined.verified_action_type.ne("")
    event_audit = cases[["ticker", "date", "price_audit_status"]]
    combined = combined.merge(event_audit, on=["ticker", "date"], how="left", validate="one_to_one")
    combined["price_audit_status"] = combined.price_audit_status.fillna("")
    combined.to_parquet(out / "returns.parquet", index=False)
    coverage = combined.groupby("ticker").agg(first_date=("date", "min"), last_date=("date", "max"),
                                                adjusted_days=("source", lambda x: x.isin(["pykrx_adjusted", "pykrx_adjusted_corrected", "legacy_naver_adjusted", "external_adjusted"]).sum()),
                                                fallback_days=("source", lambda x: (x == "krx_base_price").sum()),
                                                override_days=("source", lambda x: (x == "krx_verified_override").sum()),
                                                missing_days=("source", lambda x: (x == "missing").sum())).reset_index()
    coverage.to_csv(out / "coverage.csv", index=False)
    terminal = coverage.loc[coverage.last_date.lt(pd.Timestamp(end)), ["ticker", "first_date", "last_date",
                                                                  "adjusted_days", "missing_days"]].copy()
    last_active = combined.loc[combined.adjusted_close.notna()].groupby("ticker").date.max()
    terminal["last_active_date"] = terminal.ticker.map(last_active)
    terminal = terminal.rename(columns={"last_date": "last_recorded_date"})
    names = {}
    for date, group in terminal.groupby("last_recorded_date"):
        path = openapi_dir / "kosdaq_daily" / f"date={date:%Y%m%d}.parquet"
        if path.exists():
            raw_names = pd.read_parquet(path, columns=["ISU_CD", "ISU_NM"])
            names.update(dict(zip(raw_names.ISU_CD.astype(str).str.zfill(6), raw_names.ISU_NM)))
    terminal.insert(1, "company", terminal.ticker.map(names).fillna(""))
    if terminal_events_path and terminal_events_path.exists():
        events = pd.read_csv(terminal_events_path, dtype={"ticker": str, "successor_ticker": str})
        if events.ticker.duplicated().any():
            raise ValueError("종료 기업행사 원장에 중복 종목이 있습니다")
        missing_terminal = set(terminal.ticker) - set(events.ticker)
        if missing_terminal:
            raise ValueError(f"종료 기업행사 원장에 누락된 종목: {sorted(missing_terminal)}")
        terminal = terminal.merge(events, on="ticker", how="left", validate="one_to_one")
    else:
        terminal["event_type"] = ""
        terminal["settlement_status"] = "cause_unverified"
    terminal["status"] = np.where(terminal.event_type.fillna("").eq(""),
                                  "cause_unverified", "cause_documented")
    terminal["backtest_action"] = np.where(
        terminal.event_type.eq("involuntary_delisting"), "exit_policy_required",
        "conversion_or_cash_policy_required")
    terminal.to_csv(out / "terminal_listing_review.csv", index=False)
    combined.loc[combined.source.eq("missing"), ["ticker", "date"]].to_csv(out / "missing.csv", index=False)
    gaps = []
    for ticker, part in combined.groupby("ticker"):
        observed = pd.DatetimeIndex(part.date)
        expected = calendar[(calendar >= observed.min()) & (calendar <= observed.max())]
        gaps.extend({"ticker": ticker, "date": date, "reason": "no_price_row_within_observed_span"}
                    for date in expected.difference(observed))
    pd.DataFrame(gaps, columns=["ticker", "date", "reason"]).to_csv(out / "gaps.csv", index=False)
    meta = {"start": start, "end": end, "tickers": len(tickers), "min_overlap": min_overlap,
            "max_error": max_error, "source_priority": ["adjusted", "krx_base_price"],
            "discrepancy_limit": 0.005, "overrides_path": str(overrides_path) if overrides_path else None,
            "corrections_path": str(corrections_path) if corrections_path else None,
            "actions_path": str(actions_path) if actions_path else None,
            "terminal_events_path": str(terminal_events_path) if terminal_events_path else None,
            "corporate_action_census_complete": False,
            "holdings_rules_complete": False,
            "portfolio_backtest_ready": False,
            "action_candidate_rows": int(combined.corporate_action_candidate.sum()),
            "corporate_action_price_audit_complete": bool(
                cases.price_audit_status.eq("crosschecked_with_krx").all()),
            "candidate_price_mismatch_rows": int(cases.price_audit_status.eq("price_mismatch").sum()),
            "candidate_price_crosschecked_rows": int(cases.price_audit_status.eq("crosschecked_with_krx").sum()),
            "candidate_return_missing_rows": int(cases.price_audit_status.eq("return_missing_or_not_comparable").sum()),
            "base_adjustment_price_audit_complete": bool(
                cases.loc[cases.base_adjustment, "price_audit_status"].eq("crosschecked_with_krx").all()),
            "verified_split_bonus_events": int(len(validated_actions)) if validated_actions is not None else 0,
            "terminal_listing_review_tickers": int(len(terminal)),
            "terminal_causes_documented": int(terminal.status.eq("cause_documented").sum()),
            "terminal_exchange_ratios_verified": int(terminal.settlement_status.eq("ratio_verified").sum()),
            "terminal_settlement_accounting_complete": False,
            "return_formula": "adjusted_close / previous_adjusted_close - 1",
            "fallback_formula": "KRX close / same_day_base_price - 1"}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(combined.source.value_counts().to_string())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["universe", "collect", "build"])
    parser.add_argument("--snapshots", type=Path, default=Path("data/manual/krx_constituents"))
    parser.add_argument("--openapi", type=Path, default=Path("data/raw/openapi"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw/rq2_adjusted"))
    parser.add_argument("--out", type=Path, default=Path("data/interim/rq2_returns"))
    parser.add_argument("--start", default="2015-07-13")
    parser.add_argument("--end", default="2024-12-30")
    parser.add_argument("--min-overlap", type=int, default=20)
    parser.add_argument("--max-error", type=float, default=0.001)
    parser.add_argument("--ticker", action="append", help="표본 검증용 6자리 종목코드 (반복 가능)")
    parser.add_argument("--limit", type=int, help="수집 종목 수 제한 (표본 확인용)")
    parser.add_argument("--overrides", type=Path, default=None,
                        help="수정주가 보정 후에도 해결되지 않은 날짜의 선택적 KRX 수익률 예외")
    parser.add_argument("--corrections", type=Path, default=Path("configs/rq2_adjusted_price_corrections.csv"))
    parser.add_argument("--actions", type=Path, default=Path("configs/rq2_split_bonus_events.csv"))
    parser.add_argument("--terminal-events", type=Path, default=Path("configs/rq2_terminal_events.csv"))
    args = parser.parse_args(argv)
    tickers = universe(args.snapshots, args.end)
    if args.ticker:
        unknown = set(args.ticker) - set(tickers)
        if unknown:
            parser.error(f"공식 구성종목 이력에 없는 종목: {sorted(unknown)}")
        tickers = sorted(set(args.ticker))
    if args.command == "universe":
        print(f"{len(tickers)} tickers")
        print("\n".join(tickers))
    elif args.command == "collect":
        collect(tickers[:args.limit], args.raw, args.start, args.end)
    else:
        build(tickers, args.raw, args.openapi, args.out, args.start, args.end,
              args.min_overlap, args.max_error, args.overrides, args.corrections, args.actions,
              args.terminal_events)


if __name__ == "__main__":
    main()
