"""RQ2 2020–2024 개발용 실행. PDF 시각·기업행사 미확정으로 최종 성과가 아니다."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .costs import COMMISSION_SCENARIOS, SELL_TAX_BY_YEAR
from .timing import (
    Entry,
    TargetInput,
    merger_events_from_audit,
    regular_orders,
    run_pair,
)
from .validation_2019_run import MODELS


def run(root: Path, out: Path) -> dict:
    members = pd.read_parquet(root / "data/dev_wf/members.parquet", columns=["date", "ticker"])
    members = members[members.date.dt.year.between(2019, 2024)]
    calendar = pd.DatetimeIndex(sorted(members.date.unique()))
    member_map = {d: set(g.ticker) for d, g in members.groupby("date")}
    weights = pd.read_parquet(root / "data/interim/rq2_price_drift/daily_weights.parquet",
                              columns=["date", "ticker", "weight_after_return"])
    weights = weights[weights.date.dt.year.between(2020, 2024) & weights.weight_after_return.gt(0)]
    weight_map = {d: g.set_index("ticker").weight_after_return for d, g in weights.groupby("date")}
    returns = pd.read_parquet(root / "data/interim/rq2_returns/returns.parquet",
                              columns=["date", "ticker", "adjusted_close"])
    returns = returns[returns.date.dt.year.between(2020, 2024)]
    price_map = {d: dict(zip(g.ticker, g.adjusted_close, strict=True)) for d, g in returns.groupby("date")}
    universe = set(members.loc[members.date.dt.year.between(2020, 2024), "ticker"])
    successors = pd.read_csv(out / "merger_successor_price_window_coverage.csv",
                             dtype={"successor_ticker": str}, parse_dates=["date"])
    if not successors.status.eq("raw_close_observed").all():
        raise ValueError("합병 후속 종목 원종가가 누락됐습니다")
    for row in successors.itertuples():
        if row.date in price_map:
            price_map[row.date][row.successor_ticker] = float(row.raw_close)
            universe.add(row.successor_ticker)
    prices, halted = {}, {}
    for day in calendar:
        if day.year < 2020:
            prices[day] = {}
            continue
        valid = {t: float(p) for t, p in price_map.get(day, {}).items() if pd.notna(p) and p > 0}
        halted[day] = universe - set(valid)
        prices[day] = {**valid, **dict.fromkeys(halted[day])}
    transitions = pd.read_csv(root / "data/validation/constituents/transitions.csv",
                              parse_dates=["effective_date"])
    entries = [Entry(t.strip(), row.effective_date)
               for row in transitions.itertuples() if 2019 <= row.effective_date.year <= 2024
               for t in str(row.added).split(",") if t.strip() and t.strip() != "nan"]
    merger_audit = pd.read_csv(out / "merger_settlement_terms_audit.csv",
                               dtype={"ticker": str, "successor_ticker": str})
    mergers = merger_events_from_audit(merger_audit)
    outputs, omissions = [], []
    for h in (5, 22):
        orders = []
        for year in range(2020, 2025):
            first = calendar[calendar.year == year][0]
            orders += [o for o in regular_orders(calendar, h, first)
                       if o.signal_date.year == year and o.return_start_date.year == year]
        targets, valid_orders = {}, []
        for order in orders:
            base = weight_map.get(order.signal_date)
            if base is None:
                reason, missing = "signal_weight_missing", []
            else:
                selected = base.loc[base.index.intersection(list(member_map[order.return_start_date]))]
                missing = sorted(t for t in selected.index if prices[order.execution_date].get(t) is None)
                reason = ("target_weight_empty" if selected.empty or not np.isfinite(selected.sum())
                          or selected.sum() <= 0 else "")
            if reason:
                omissions.append({"horizon": h, "signal_date": order.signal_date,
                                  "execution_date": order.execution_date, "reason": reason,
                                  "affected_tickers": ",".join(missing)})
                continue
            if missing:
                omissions.append({"horizon": h, "signal_date": order.signal_date,
                                  "execution_date": order.execution_date,
                                  "reason": "target_tickers_untradable_frozen",
                                  "affected_tickers": ",".join(missing)})
            targets[order.execution_date] = TargetInput(
                (selected / selected.sum()).to_dict(),
                order.signal_date.tz_localize("Asia/Seoul") + pd.Timedelta(hours=16),
                "assumed_lagged_pdf")
            valid_orders.append(order)
        model_vol = {}
        for model in MODELS:
            frames = []
            for year in range(2020, 2025):
                frame = pd.read_parquet(root / f"data/preds/wf/w{year}/{model}_h{h}.parquet",
                                        columns=["origin_date", "ticker", "pred_log_var"])
                frames.append(frame[frame.origin_date.dt.year.eq(year)])
            frame = pd.concat(frames, ignore_index=True)
            frame = frame[np.isfinite(frame.pred_log_var)].copy()
            frame["vol"] = np.exp(frame.pred_log_var / 2)
            model_vol[model] = {d: dict(zip(g.ticker, g.vol, strict=True))
                                for d, g in frame.groupby("origin_date")}
        common = {o.signal_date: set.intersection(*(
            set(model_vol[m].get(o.signal_date, {})) for m in MODELS)) for o in valid_orders}
        for model in MODELS:
            vol = {d: {t: v for t, v in row.items() if t in common.get(d, set())}
                   for d, row in model_vol[model].items()}
            daily = run_pair(calendar, prices, valid_orders, targets, vol, entries,
                             halted_by_date=halted, merger_events=mergers,
                             allow_assumed_pdf_availability=True,
                             sell_tax_by_year=SELL_TAX_BY_YEAR,
                             commission=COMMISSION_SCENARIOS["base_assumed"])
            daily = daily[daily.date.dt.year.between(2020, 2024)].copy()
            daily["horizon"], daily["model"] = h, model
            daily["result_status"] = "development_only_unverified_pdf_actions_costs"
            outputs.append(daily)
    out.mkdir(parents=True, exist_ok=True)
    result = pd.concat(outputs, ignore_index=True)
    result.to_csv(out / "test_2020_2024_daily_development.csv", index=False)
    pd.DataFrame(omissions).to_csv(out / "test_2020_2024_order_exceptions.csv", index=False)
    summary = {"scope": "2020-2024 development only", "model_horizon_runs": len(outputs),
               "daily_rows": len(result), "unique_days": int(result.date.nunique()),
               "order_exception_rows": len(omissions),
               "order_exception_reasons": pd.Series([r["reason"] for r in omissions]).value_counts().to_dict(),
               "nonfinite_rows": int((~np.isfinite(result[["baseline_nav", "adjusted_nav",
                                                   "baseline_return", "adjusted_return"]])).any(axis=1).sum()),
               "merger_conversions_applied": int(result.merger_conversions_applied.sum()),
               "pdf_timestamp": "assumed signal-day 16:00 KST",
               "actions": "five mergers continuous synthetic conversion; other rights and terminal settlements unverified",
               "sell_tax_by_year": SELL_TAX_BY_YEAR,
               "commission": "assumed 0.015% per side; rounding not integrated",
               "first_day_orders": "excluded",
               "final_rq2_result": False}
    (out / "test_2020_2024_run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run(Path(__file__).resolve().parents[2],
                         Path(__file__).resolve().parents[2] / "data/interim/rq2_preflight"),
                     ensure_ascii=False, indent=2))
