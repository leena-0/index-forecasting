"""2019년 RQ2 개발용 두 전략 일별 실행. PDF 시각은 가정이며 연구 성과가 아니다.

python -m src.rq2_portfolio.validation_2019_run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .timing import Entry, TargetInput, regular_orders, run_pair

MODELS = ("EWMA", "GARCH", "HAR", "LightGBM", "LSTM", "GRU", "TCN", "Transformer", "GNN")


def run(root: Path, out_dir: Path) -> dict:
    members = pd.read_parquet(root / "data/dev_wf/members.parquet", columns=["date", "ticker"])
    members = members[members["date"].dt.year.isin((2018, 2019))]
    calendar = pd.DatetimeIndex(sorted(members["date"].unique()))
    member_by_date = {date: set(group["ticker"]) for date, group in members.groupby("date")}
    weights = pd.read_parquet(root / "data/interim/rq2_price_drift/daily_weights.parquet",
                              columns=["date", "ticker", "weight_after_return"])
    weights = weights[weights["date"].dt.year.eq(2019) & weights["weight_after_return"].gt(0)]
    weight_by_date = {date: group.set_index("ticker")["weight_after_return"]
                      for date, group in weights.groupby("date")}
    returns = pd.read_parquet(root / "data/interim/rq2_returns/returns.parquet",
                              columns=["date", "ticker", "adjusted_close"])
    returns = returns[returns["date"].dt.year.eq(2019)]
    price_by_date = {date: dict(zip(group["ticker"], group["adjusted_close"], strict=True))
                     for date, group in returns.groupby("date")}
    universe = set(members.loc[members["date"].dt.year.eq(2019), "ticker"])
    prices = {}
    halted = {}
    for date in calendar:
        if date.year != 2019:
            prices[date] = {}
            continue
        day = price_by_date.get(date, {})
        valid = {ticker: float(price) for ticker, price in day.items() if pd.notna(price) and price > 0}
        stopped = universe - set(valid)
        prices[date] = {**valid, **dict.fromkeys(stopped)}
        halted[date] = stopped
    transitions = pd.read_csv(root / "data/validation/constituents/transitions.csv",
                              parse_dates=["effective_date"])
    entries = [Entry(ticker.strip(), row.effective_date)
               for row in transitions.itertuples() if row.effective_date.year in (2018, 2019)
               for ticker in str(row.added).split(",") if ticker.strip() and ticker.strip() != "nan"]
    input_audit = pd.read_csv(out_dir / "validation_2019_order_inputs.csv",
                              parse_dates=["signal_date", "execution_date"])
    results = []
    skipped = []
    for horizon in (5, 22):
        proposed = regular_orders(calendar, horizon, pd.Timestamp("2019-01-02"))
        blocked = set(input_audit.loc[input_audit["horizon"].eq(horizon) &
                                      input_audit["missing_execution_prices"].gt(0), "execution_date"])
        orders = [order for order in proposed if order.execution_date not in blocked]
        for order in proposed:
            if order.execution_date in blocked:
                skipped.append({"horizon": horizon, "execution_date": order.execution_date,
                                "reason": "target_execution_price_missing"})
        targets = {}
        for order in orders:
            base = weight_by_date.get(order.signal_date)
            if base is None:
                raise ValueError(f"기준 비중이 없습니다: {order.signal_date.date()}")
            eligible = base.index.intersection(list(member_by_date[order.return_start_date]))
            selected = base.loc[eligible]
            total = selected.sum()
            if pd.isna(total) or total <= 0:
                raise ValueError(f"목표 비중이 비었습니다: {order.execution_date.date()}")
            normalized = (selected / total).to_dict()
            targets[order.execution_date] = TargetInput(
                normalized, order.signal_date.tz_localize("Asia/Seoul") + pd.Timedelta(hours=16),
                "assumed_lagged_pdf")
        all_volatility = {}
        for model in MODELS:
            frame = pd.read_parquet(root / f"data/preds/wf/w2020/{model}_h{horizon}.parquet",
                                    columns=["origin_date", "ticker", "pred_log_var"])
            frame = frame[frame["origin_date"].dt.year.eq(2019) & np.isfinite(frame["pred_log_var"])]
            frame["predicted_vol"] = np.exp(frame["pred_log_var"] / 2)
            all_volatility[model] = {date: dict(zip(group["ticker"], group["predicted_vol"], strict=True))
                                     for date, group in frame.groupby("origin_date")}
        common_by_date = {order.signal_date: set.intersection(*(
            set(all_volatility[model].get(order.signal_date, {})) for model in MODELS))
            for order in orders}
        for model in MODELS:
            volatility = {date: {ticker: value for ticker, value in per_ticker.items()
                                 if ticker in common_by_date.get(date, set())}
                          for date, per_ticker in all_volatility[model].items()}
            daily = run_pair(calendar, prices, orders, targets, volatility, entries,
                             halted_by_date=halted, allow_assumed_pdf_availability=True)
            daily = daily[daily["date"].dt.year.eq(2019)].copy()
            daily["horizon"] = horizon
            daily["model"] = model
            daily["split"] = "validation_2019_development"
            daily["pdf_timestamp_assumption"] = "signal_date_after_close_lagged_weights"
            daily["corporate_actions_fully_verified"] = False
            daily["prediction_rule"] = "common_9_models; missing_new_ticker_factor_1"
            results.append(daily)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(results, ignore_index=True).to_csv(out_dir / "validation_2019_daily_development.csv", index=False)
    pd.DataFrame(skipped).drop_duplicates().to_csv(out_dir / "validation_2019_skipped_orders.csv", index=False)
    return {"scope": "2019 development only; PDF availability assumed; corporate actions not complete",
            "order_scenario": "regular_only; first_day_entry_orders_excluded",
            "accounting": "adjusted_close_synthetic_units; unverified_actions_frozen_or_unadjusted",
            "prediction_rule": "common_9_models; missing_new_ticker_factor_1",
            "commission": 0.0, "sell_tax": 0.0,
            "model_horizon_runs": len(results), "daily_rows": sum(len(daily) for daily in results),
            "skipped_orders": len(pd.DataFrame(skipped).drop_duplicates()), "final_rq2_result": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.out or args.root / "data/interim/rq2_preflight"),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
