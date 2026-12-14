"""RQ2 입력 결합·결측 사전 감사. 포트폴리오 성과를 계산하지 않는다.

python -m src.rq2_portfolio.preflight

결과는 data/interim/rq2_preflight/ 아래에 두며, PDF 정정 이력과 종료 정산
회계를 확인하기 전까지 어떤 날짜도 최종 백테스트 가능으로 판정하지 않는다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .event_pdf import audit_first_day_weights, combine_pdf_snapshots
from .krx_evidence import load_no_trade_evidence
from .price_drift import build_price_drift

MODELS = {"EWMA", "GARCH", "HAR", "LightGBM", "LSTM", "GRU", "TCN", "Transformer", "GNN"}
HORIZONS = (5, 22)
YEARS = range(2020, 2025)


def classify_missing_returns(members: pd.DataFrame, returns: pd.DataFrame,
                             calendar: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """결측 수익률을 관측 사실에 따라 분류한다. 거래정지 여부를 단정하지 않는다."""
    r = returns.sort_values(["ticker", "date"]).copy()
    if r.duplicated(["ticker", "date"]).any():
        raise ValueError("가격 자료의 종목·날짜 키가 중복됩니다")
    r["prior_price_date"] = r.groupby("ticker")["date"].shift()
    r["prior_adjusted_close"] = r.groupby("ticker")["adjusted_close"].shift()
    calendar = pd.DatetimeIndex(sorted(members["date"].unique())) if calendar is None else calendar
    previous = pd.Series(calendar.to_series().shift().to_numpy(), index=calendar)
    joined = members.merge(r, on=["ticker", "date"], how="left", indicator=True, validate="one_to_one")
    missing = joined[joined["return"].isna()].copy()
    missing["previous_trading_date"] = missing["date"].map(previous)
    conditions = [
        missing["_merge"].ne("both"),
        missing["adjusted_close"].isna(),
        missing["prior_price_date"].isna(),
        missing["prior_price_date"].ne(missing["previous_trading_date"]),
        missing["prior_adjusted_close"].isna(),
    ]
    reasons = [
        "price_row_absent",
        "valid_close_absent",
        "first_price_observation",
        "after_price_gap",
        "after_invalid_close",
    ]
    missing["reason"] = np.select(conditions, reasons, default="return_unclassified")
    missing["input_name"] = "price_return"
    return missing[
        ["date", "ticker", "input_name", "reason", "adjusted_close", "prior_price_date", "prior_adjusted_close"]
    ].sort_values(["date", "ticker"], ignore_index=True)


def audit_price_gap_runs(price_missing: pd.DataFrame, members: pd.DataFrame,
                         returns: pd.DataFrame, calendar: pd.DatetimeIndex,
                         terminal: pd.DataFrame) -> pd.DataFrame:
    """결측 연속 구간을 묶되 거래정지·청산 여부는 증빙 없이 확정하지 않는다."""
    positions = {day: i for i, day in enumerate(calendar)}
    terminal_by_ticker = terminal.set_index("ticker")
    rows = []
    for ticker, group in price_missing.sort_values("date").groupby("ticker"):
        member_dates = set(members.loc[members["ticker"].eq(ticker), "date"])
        dates = list(group["date"])
        runs = []
        current = [dates[0]]
        for day in dates[1:]:
            if positions[day] == positions[current[-1]] + 1:
                current.append(day)
            else:
                runs.append(current)
                current = [day]
        runs.append(current)
        series = returns[returns["ticker"].eq(ticker)].sort_values("date")
        valid = series[series["adjusted_close"].notna()]
        for run in runs:
            start, end = run[0], run[-1]
            previous = valid.loc[valid["date"].lt(start), "date"].max()
            # 재개 첫날은 종가가 있지만 전일 가격이 없어 수익률만 결측일 수 있다.
            resumed = valid.loc[valid["date"].ge(start), "date"].min()
            member_on_resume = bool(pd.notna(resumed) and resumed in member_dates)
            review = series[series["date"].between(start, resumed if pd.notna(resumed) else end)]
            actions = sorted(set(review.loc[review["verified_action_type"].fillna("").ne(""),
                                            "verified_action_type"]))
            terminal_event = terminal_by_ticker.loc[ticker] if ticker in terminal_by_ticker.index else None
            rows.append({"ticker": ticker, "start_date": start, "end_date": end,
                         "member_missing_days": len(run), "previous_valid_close_date": previous,
                         "next_valid_close_date": resumed,
                         "member_on_next_valid_close": member_on_resume,
                         "verified_actions_through_resume": ",".join(actions),
                         "holdings_rule_flags_through_resume": int(review["requires_holdings_rule"].fillna(False).sum()),
                         "terminal_event_type": "" if terminal_event is None else terminal_event["event_type"],
                         "terminal_settlement_status": "" if terminal_event is None else terminal_event["settlement_status"],
                         "accounting_status": "no_later_valid_close_review" if pd.isna(resumed) else
                         "price_resumes_after_member_exit_review" if not member_on_resume else
                         "resume_and_action_review" if actions else "resume_review"})
    return pd.DataFrame(rows).sort_values(["start_date", "ticker"], ignore_index=True)


def classify_holdings_review(review: pd.DataFrame, split_validation: pd.DataFrame) -> pd.DataFrame:
    """검증된 분할은 수정종가 합성 수량으로 처리하고 재개일 연결을 구분한다."""
    validation = split_validation[["ticker", "event_date", "status", "daily_return_eligible", "source_url"]].copy()
    validation["event_date"] = pd.to_datetime(validation["event_date"])
    validation = validation.rename(columns={"event_date": "date", "status": "split_validation_status",
                                            "source_url": "action_source_url"})
    result = review.merge(validation, on=["date", "ticker"], how="left", validate="one_to_one")
    result["accounting_status"] = "action_type_or_rule_pending"
    verified = result["verified_action_type"].fillna("").isin(["bonus_issue", "stock_split"])
    ready = verified & result["split_validation_status"].eq("pass") & result["daily_return_eligible"].eq(True)
    result.loc[ready, "accounting_status"] = "synthetic_adjusted_units_covered"
    cross_gap = verified & result["split_validation_status"].eq("cross_gap_diagnostic_only")
    result.loc[cross_gap, "accounting_status"] = "synthetic_adjusted_units_cross_gap_covered"
    result.loc[verified & ~ready & ~cross_gap, "accounting_status"] = "verified_action_unresolved"
    return result


def audit_holdings_proxy_exposure(review: pd.DataFrame, daily_weights: pd.DataFrame) -> pd.DataFrame:
    """미확정 보유 규칙의 ETF 대용 비중 노출을 붙여 검토 순서를 정한다."""
    proxy = daily_weights[["date", "ticker", "weight_before_return", "return_method", "anchor_date"]]
    result = review.merge(proxy, on=["date", "ticker"], how="left", validate="one_to_one")
    result["proxy_exposed"] = result["weight_before_return"].fillna(0).gt(0)
    result["review_priority"] = np.where(result["proxy_exposed"],
                                         result["weight_before_return"], 0.0)
    return result.sort_values(["review_priority", "date", "ticker"], ascending=[False, True, True],
                              ignore_index=True)


def audit_terminal_exposure(terminal: pd.DataFrame, members: pd.DataFrame,
                            daily_weights: pd.DataFrame) -> pd.DataFrame:
    """종료 전 마지막 유효 가격일의 직접 구성·PDF 노출만 기록한다."""
    member_keys = members[["date", "ticker"]].rename(columns={"date": "last_active_date"})
    member_keys["index_member_on_last_active"] = True
    weight_keys = daily_weights[["date", "ticker", "anchor_date", "weight_before_return",
                                 "source_file", "source_sha256"]].rename(
                                     columns={"date": "last_active_date",
                                              "weight_before_return": "proxy_weight_before_return"})
    result = terminal.merge(member_keys, on=["last_active_date", "ticker"], how="left",
                            validate="one_to_one")
    result = result.merge(weight_keys, on=["last_active_date", "ticker"], how="left",
                          validate="one_to_one")
    result["index_member_on_last_active"] = result["index_member_on_last_active"].fillna(False)
    result["proxy_in_anchor_on_last_active"] = result["anchor_date"].notna()
    result["exposure_priority"] = np.where(
        result["index_member_on_last_active"] | result["proxy_in_anchor_on_last_active"],
        "direct_exposure_needs_settlement", "no_direct_exposure_check_prior_frozen_holdings")
    return result


def audit_predictions(members: pd.DataFrame, preds_dir: Path, eval_meta: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """해당 테스트 연도 예측만 사용해 모델별 결측과 9모델 공통 표본을 계산한다."""
    expected_versions = set(eval_meta["pred_versions"])
    if not expected_versions:
        raise ValueError("RQ1 최종 평가의 예측 버전이 없습니다")
    missing_rows = []
    coverage_rows = []
    for year in YEARS:
        year_members = members[members["date"].dt.year.eq(year)][["date", "ticker"]].copy()
        keys = pd.MultiIndex.from_frame(year_members, names=["date", "ticker"])
        if keys.has_duplicates:
            raise ValueError(f"구성종목 키 중복: {year}")
        for horizon in HORIZONS:
            present = pd.Series(0, index=keys, dtype="int8")
            for model in sorted(MODELS):
                path = preds_dir / f"w{year}" / f"{model}_h{horizon}.parquet"
                meta_path = path.with_suffix(".meta.json")
                if not path.is_file() or not meta_path.is_file():
                    raise FileNotFoundError(f"예측 또는 메타파일이 없습니다: {path}")
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if (meta["model"], meta["horizon"], meta["window"]) != (model, horizon, year):
                    raise ValueError(f"예측 메타와 경로가 일치하지 않습니다: {path}")
                frame = pd.read_parquet(path, columns=["ticker", "origin_date", "horizon", "model", "version", "seed", "pred_log_var"])
                if not set(frame["version"].dropna().unique()) <= expected_versions:
                    raise ValueError(f"RQ1 최종 평가와 예측 버전이 다릅니다: {path}")
                if frame["seed"].nunique() != 1 or frame["seed"].iloc[0] != 0:
                    raise ValueError(f"예측 seed가 다릅니다: {path}")
                if not frame["model"].eq(model).all() or not frame["horizon"].eq(horizon).all():
                    raise ValueError(f"예측 모델·기간이 다릅니다: {path}")
                test = frame[frame["origin_date"].dt.year.eq(year)].rename(columns={"origin_date": "date"})
                if test.duplicated(["date", "ticker"]).any():
                    raise ValueError(f"예측 키 중복: {path}")
                valid = test[np.isfinite(test["pred_log_var"])][["date", "ticker"]]
                available = pd.MultiIndex.from_frame(valid, names=["date", "ticker"])
                matched = keys.intersection(available)
                present.loc[matched] += 1
                absent = keys.difference(available)
                if len(absent):
                    part = absent.to_frame(index=False)
                    part["model"] = model
                    part["horizon"] = horizon
                    part["input_name"] = "prediction"
                    part["reason"] = "prediction_absent"
                    missing_rows.append(part)
            part = present.rename("models_present").reset_index()
            part["horizon"] = horizon
            part["common_prediction"] = part["models_present"].eq(len(MODELS))
            coverage_rows.append(part)
    missing = pd.concat(missing_rows, ignore_index=True) if missing_rows else pd.DataFrame(
        columns=["date", "ticker", "model", "horizon", "input_name", "reason"]
    )
    coverage = pd.concat(coverage_rows, ignore_index=True)
    return missing.sort_values(["date", "ticker", "horizon", "model"], ignore_index=True), coverage


def audit_pdf_dates(transitions_path: Path, pdf_dir: Path, event_dir: Path,
                    calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """구성 변경 전 거래일 A와 적용일 B에 해당하는 수동 PDF 파일 현황."""
    transitions = pd.read_csv(transitions_path, parse_dates=["effective_date"])
    changed = transitions["added_count"].gt(0) | transitions["removed_count"].gt(0)
    dates = transitions.loc[transitions["effective_date"].dt.year.isin(YEARS) & changed,
                            "effective_date"].drop_duplicates()
    positions = pd.Series(np.arange(len(calendar)), index=calendar)
    rows = []
    for b in dates:
        if b not in positions or positions[b] == 0:
            raise ValueError(f"구성 변경일의 직전 거래일을 찾지 못했습니다: {b}")
        a = calendar[positions[b] - 1]
        for label, day in (("A", a), ("B", b)):
            stem = f"229200_{day:%Y%m%d}"
            files = sorted((*pdf_dir.glob(stem + ".csv"), *pdf_dir.glob(stem + ".xlsx"),
                            *event_dir.glob(stem + ".csv")))
            rows.append({"effective_date": b, "role": label, "date": day, "file_present": bool(files),
                         "source_file": str(files[0]) if files else ""})
    return pd.DataFrame(rows).sort_values(["effective_date", "role"], ignore_index=True)


def entry_window_coverage(transitions_path: Path, calendar: pd.DatetimeIndex,
                          coverage: pd.DataFrame) -> pd.DataFrame:
    """공식 편입일부터 120거래일 안의 신규 종목 예측 가용성을 집계한다."""
    transitions = pd.read_csv(transitions_path, parse_dates=["effective_date"])
    positions = pd.Series(np.arange(len(calendar)), index=calendar)
    rows = []
    for event in transitions.itertuples():
        if not event.added or pd.isna(event.added) or event.effective_date not in positions:
            continue
        start = int(positions[event.effective_date])
        days = calendar[start:min(start + 120, len(calendar))]
        for ticker in str(event.added).split(","):
            rows.append(pd.DataFrame({"event_id": f"{event.effective_date:%Y%m%d}:{ticker}",
                                      "effective_date": event.effective_date, "ticker": ticker,
                                      "date": days, "entry_age": np.arange(len(days))}))
    windows = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["event_id", "effective_date", "ticker", "date", "entry_age"]
    )
    return windows.merge(coverage, on=["date", "ticker"], how="inner", validate="one_to_many")


def run(root: Path, out_dir: Path) -> dict:
    members = pd.read_parquet(root / "data/dev_wf/members.parquet")
    members = members[members["date"].dt.year.isin(YEARS)].copy()
    returns = pd.read_parquet(root / "data/interim/rq2_returns/returns.parquet")
    eval_meta = json.loads((root / "data/eval/walk_forward_final/meta.json").read_text(encoding="utf-8"))
    prep_meta = json.loads((root / "data/dev_wf/meta.json").read_text(encoding="utf-8"))
    if not eval_meta.get("reportable") or not prep_meta.get("reportable") or not prep_meta["config"].get("final"):
        raise ValueError("RQ1 최종 평가와 전처리 자료의 보고 가능 상태가 확인되지 않았습니다")
    calendar = pd.DatetimeIndex(sorted(returns["date"].unique()))
    price_missing = classify_missing_returns(members, returns, calendar)
    price_evidence = load_no_trade_evidence(price_missing, root / "data/raw/openapi/kosdaq_daily")
    prediction_missing, coverage = audit_predictions(members, root / "data/preds/wf", eval_meta)
    status = coverage.merge(
        price_missing[["date", "ticker", "reason"]].rename(columns={"reason": "price_missing_reason"}),
        on=["date", "ticker"], how="left", validate="many_to_one"
    )
    status["price_complete"] = status["price_missing_reason"].isna()
    # ETF PDF와 종료 정산의 시점·가치 확인 전에는 투자 가능 날짜라고 판정하지 않는다.
    status["backtest_ready"] = False
    date_status = status.groupby(["date", "horizon"], as_index=False).agg(
        constituents=("ticker", "size"), price_missing=("price_complete", lambda s: int((~s).sum())),
        prediction_not_common=("common_prediction", lambda s: int((~s).sum())),
        common_prediction_rows=("common_prediction", "sum"), backtest_ready=("backtest_ready", "all")
    )
    transitions_path = root / "data/validation/constituents/transitions.csv"
    pdf = audit_pdf_dates(transitions_path,
                          root / "data/manual/etf_pdf", root / "data/manual/etf_pdf_events", calendar)
    entries = entry_window_coverage(transitions_path, calendar, coverage)
    entry_missing = prediction_missing.merge(
        entries[["date", "ticker", "horizon", "event_id", "entry_age"]],
        on=["date", "ticker", "horizon"], how="inner"
    )
    snapshots = pd.read_parquet(root / "data/interim/etf_pdf/monthly_equities.parquet")
    snapshots, event_sources = combine_pdf_snapshots(snapshots, root / "data/manual/etf_pdf_events")
    snapshots = snapshots[snapshots["snapshot_date"] <= pd.Timestamp("2024-12-30")]
    evidence_path = root / "data/interim/rq2_returns/no_trade_evidence.parquet"
    no_trade_evidence = pd.read_parquet(evidence_path) if evidence_path.is_file() else None
    daily_weights, drift_quality, drift_missing = build_price_drift(
        snapshots, returns, calendar, as_of="2024-12-30", no_trade_evidence=no_trade_evidence)
    transitions = pd.read_csv(transitions_path, parse_dates=["effective_date"])
    announcements = pd.read_csv(root / "data/manual/events/kosdaq150_changes_2015_2025.csv")
    first_day = audit_first_day_weights(transitions, calendar, daily_weights, announcements)
    kind_path = out_dir / "kind_etf_pdf_errors_2020_2024.csv"
    kind_notices = pd.read_csv(kind_path) if kind_path.is_file() else None
    if kind_notices is not None:
        matched_notices = kind_notices[kind_notices["fund"].eq("KODEX 코스닥150")]
        first_day["kind_pdf_error_notice_found"] = first_day["execution_date"].dt.normalize().isin(
            pd.to_datetime(matched_notices["posted_at"]).dt.normalize())
        first_day["kind_search_scope"] = "ETF 자산구성내역 오류 제목; 2020-2024"
    else:
        first_day["kind_pdf_error_notice_found"] = pd.NA
        first_day["kind_search_scope"] = "not_searched"
    broad_path = out_dir / "kind_229200_all_disclosures_2020_2024.csv"
    broad_notices = pd.read_csv(broad_path) if broad_path.is_file() else None
    if broad_notices is not None:
        pdf_related = broad_notices[broad_notices["title"].str.contains("자산구성|PDF|정정|오류", regex=True)]
        first_day["kind_broad_search_pdf_related_on_A"] = first_day["execution_date"].dt.normalize().isin(
            pd.to_datetime(pdf_related["posted_at"]).dt.normalize())
    else:
        first_day["kind_broad_search_pdf_related_on_A"] = pd.NA
    drift_quality = drift_quality[drift_quality["date"].dt.year.isin(YEARS)].copy()
    if not drift_missing.empty:
        drift_missing = drift_missing[drift_missing["date"].dt.year.isin(YEARS)].copy()
    if drift_missing.empty:
        drift_missing["price_missing_reason"] = pd.Series(dtype="string")
    else:
        drift_price_reason = classify_missing_returns(
            drift_missing[["date", "ticker"]], returns, calendar
        )[["date", "ticker", "reason"]].rename(columns={"reason": "price_missing_reason"})
        drift_missing = drift_missing.merge(drift_price_reason, on=["date", "ticker"], how="left",
                                            validate="one_to_one")
    review = members.merge(
        returns[["date", "ticker", "requires_holdings_rule", "verified_action_type", "corporate_action_candidate"]],
        on=["date", "ticker"], how="left", validate="one_to_one"
    )
    review = review[review["requires_holdings_rule"].fillna(False)].copy()
    review["reason"] = np.where(review["verified_action_type"].fillna("").ne(""),
                                "verified_action_needs_holdings_rule", "action_type_or_rule_needs_review")
    split_validation = pd.read_csv(root / "data/interim/rq2_returns/split_bonus_validation.csv",
                                   dtype={"ticker": "string"})
    review = classify_holdings_review(review, split_validation)
    review_exposure = audit_holdings_proxy_exposure(review, daily_weights)
    terminal = pd.read_csv(root / "data/interim/rq2_returns/terminal_listing_review.csv", dtype={"ticker": "string"})
    terminal["last_recorded_date"] = pd.to_datetime(terminal["last_recorded_date"])
    terminal["last_active_date"] = pd.to_datetime(terminal["last_active_date"])
    terminal = terminal[terminal["last_recorded_date"].dt.year.isin(YEARS)].copy()
    terminal["reason"] = "settlement_accounting_needs_review"
    price_runs = audit_price_gap_runs(price_missing, members, returns, calendar, terminal)
    terminal_exposure = audit_terminal_exposure(terminal, members, daily_weights)
    cross_gap = daily_weights[daily_weights["return_method"].eq("cross_gap_adjusted_close") &
                              daily_weights["date"].dt.year.isin(YEARS)].copy()
    cross_gap = cross_gap.merge(
        returns[["date", "ticker", "verified_action_type", "requires_holdings_rule", "price_audit_status"]],
        on=["date", "ticker"], how="left", validate="one_to_one")
    out_dir.mkdir(parents=True, exist_ok=True)
    price_missing.to_csv(out_dir / "price_missing.csv", index=False)
    price_evidence.to_csv(out_dir / "price_missing_krx_evidence.csv", index=False)
    prediction_missing.to_csv(out_dir / "prediction_missing.csv", index=False)
    date_status.to_csv(out_dir / "date_status.csv", index=False)
    pdf.to_csv(out_dir / "pdf_transition_dates.csv", index=False)
    entries.to_csv(out_dir / "entry_window_prediction_coverage.csv", index=False)
    entry_missing.to_csv(out_dir / "entry_prediction_missing.csv", index=False)
    drift_quality.to_csv(out_dir / "etf_price_drift_quality.csv", index=False)
    drift_missing.to_csv(out_dir / "etf_price_drift_missing.csv", index=False)
    event_sources.to_csv(out_dir / "etf_event_sources.csv", index=False)
    first_day.to_csv(out_dir / "first_day_pdf_audit.csv", index=False)
    review.to_csv(out_dir / "holdings_rule_review.csv", index=False)
    review_exposure.to_csv(out_dir / "holdings_rule_proxy_exposure.csv", index=False)
    terminal.to_csv(out_dir / "terminal_settlement_review.csv", index=False)
    terminal_exposure.to_csv(out_dir / "terminal_exposure_audit.csv", index=False)
    cross_gap.to_csv(out_dir / "etf_cross_gap_revaluations.csv", index=False)
    price_runs.to_csv(out_dir / "price_gap_runs.csv", index=False)
    summary = {
        "scope": "2020-2024 RQ2 input preflight; no portfolio performance",
        "rq1_eval_reportable": True,
        "rq1_prediction_versions": eval_meta["pred_versions"],
        "constituent_rows": len(members),
        "trading_dates": int(members["date"].nunique()),
        "price_missing_rows": len(price_missing),
        "price_missing_by_reason": price_missing["reason"].value_counts().to_dict(),
        "price_missing_dates": int(price_missing["date"].nunique()),
        "price_missing_krx_evidence": price_evidence["evidence_status"].value_counts().to_dict(),
        "prediction_missing_rows": len(prediction_missing),
        "common_prediction_constituent_rows_by_horizon": {
            str(h): int(coverage.loc[coverage["horizon"].eq(h), "common_prediction"].sum()) for h in HORIZONS
        },
        "entry_window_rows_by_horizon": {
            str(h): int(entries["horizon"].eq(h).sum()) for h in HORIZONS
        },
        "entry_window_rows_without_common_prediction_by_horizon": {
            str(h): int((entries["horizon"].eq(h) & ~entries["common_prediction"]).sum()) for h in HORIZONS
        },
        "holdings_rule_review_rows": len(review),
        "holdings_rule_review_by_reason": review["reason"].value_counts().to_dict(),
        "holdings_accounting_by_status": review["accounting_status"].value_counts().to_dict(),
        "pending_holdings_rules_with_proxy_exposure": int((
            review_exposure["accounting_status"].eq("action_type_or_rule_pending") &
            review_exposure["proxy_exposed"]).sum()),
        "terminal_settlement_review_events": len(terminal),
        "terminal_exposure_priority": terminal_exposure["exposure_priority"].value_counts().to_dict(),
        "price_gap_runs": len(price_runs),
        "price_gap_runs_by_accounting_status": price_runs["accounting_status"].value_counts().to_dict(),
        "etf_price_drift_complete_before_dates": int(drift_quality["before_complete"].sum()),
        "etf_price_drift_complete_after_dates": int(drift_quality["after_complete"].sum()),
        "etf_price_drift_no_trade_carried_rows": int(drift_quality["no_trade_carried"].sum()),
        "etf_price_drift_cross_gap_revalued_rows": int(drift_quality["cross_gap_revalued"].sum()),
        "etf_cross_gap_revaluation_rows_needing_holdings_rule": int(cross_gap["requires_holdings_rule"].fillna(False).sum()),
        "etf_cross_gap_verified_stock_split_rows": int(cross_gap["verified_action_type"].eq("stock_split").sum()),
        "etf_price_drift_no_trade_evidence_used": no_trade_evidence is not None,
        "etf_price_drift_economic_accounting_verified": False,
        "etf_price_drift_incomplete_by_reason": drift_quality["reason"].value_counts().drop(labels=[""], errors="ignore").to_dict(),
        "etf_price_drift_missing_return_rows": len(drift_missing),
        "etf_price_drift_missing_return_by_reason": drift_missing["price_missing_reason"].value_counts(dropna=False).to_dict(),
        "new_entry_prediction_missing_model_rows": len(entry_missing),
        "pdf_transition_pairs": int(pdf["effective_date"].nunique()),
        "pdf_transition_unique_dates": int(pdf["date"].nunique()),
        "pdf_transition_dates_with_file": int(pdf.loc[pdf["file_present"], "date"].nunique()),
        "event_pdf_files": len(event_sources),
        "first_day_events": len(first_day),
        "first_day_events_with_new_tickers": int(first_day["new_ticker_count"].gt(0).sum()),
        "first_day_events_with_all_new_tickers_in_A_pdf": int((first_day["new_ticker_count"].gt(0) &
            first_day["new_ticker_count"].eq(first_day["new_tickers_in_A_count"])).sum()),
        "first_day_events_without_prior_notice": int((~first_day["notice_known_by_signal"]).sum()),
        "first_day_adjustment_candidates_before_correction_review": int(first_day["first_day_adjustment_candidate"].sum()),
        "first_day_new_tickers_absent_from_A_pdf": int((first_day["new_ticker_count"] -
            first_day["new_tickers_in_A_count"]).sum()),
        "first_day_correction_reviews_pending": int(first_day["correction_review"].eq("not_checked").sum()),
        "kind_pdf_error_notice_search_rows": None if kind_notices is None else len(kind_notices),
        "kind_pdf_error_notice_matches_229200": None if kind_notices is None else len(matched_notices),
        "kind_229200_all_disclosure_rows": None if broad_notices is None else len(broad_notices),
        "kind_229200_pdf_or_correction_title_rows": None if broad_notices is None else len(pdf_related),
        "backtest_ready_dates": 0,
        "pending": ["ETF PDF 날짜별 정정 공시 검증", "기업행사·종료 정산 회계"],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    out = args.out or root / "data/interim/rq2_preflight"
    print(json.dumps(run(root, out), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
