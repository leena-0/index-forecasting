"""RQ2 2019년 개발 구간의 주문 입력 가용성만 점검한다. 성과는 계산하지 않는다.

python -m src.rq2_portfolio.validation_2019
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .timing import regular_orders

MODELS = ("EWMA", "GARCH", "HAR", "LightGBM", "LSTM", "GRU", "TCN", "Transformer", "GNN")


def run(root: Path, out_dir: Path) -> dict:
    members = pd.read_parquet(root / "data/dev_wf/members.parquet", columns=["date", "ticker"])
    members = members[members["date"].dt.year.eq(2019)]
    returns = pd.read_parquet(root / "data/interim/rq2_returns/returns.parquet",
                              columns=["date", "ticker", "adjusted_close", "requires_holdings_rule"])
    returns = returns[returns["date"].dt.year.eq(2019)]
    weights = pd.read_parquet(root / "data/interim/rq2_price_drift/daily_weights.parquet",
                              columns=["date", "ticker", "weight_after_return", "source_file"])
    weights = weights[weights["date"].dt.year.eq(2019) & weights["weight_after_return"].gt(0)]
    calendar = pd.DatetimeIndex(sorted(members["date"].unique()))
    member_by_day = {day: set(group["ticker"]) for day, group in members.groupby("date")}
    weight_by_day = {day: group.set_index("ticker") for day, group in weights.groupby("date")}
    price_by_day = {day: group.set_index("ticker") for day, group in returns.groupby("date")}
    rows = []
    for horizon in (5, 22):
        predictions = {}
        for model in MODELS:
            path = root / f"data/preds/wf/w2020/{model}_h{horizon}.parquet"
            frame = pd.read_parquet(path, columns=["origin_date", "ticker", "pred_log_var"])
            frame = frame[frame["origin_date"].dt.year.eq(2019)]
            predictions[model] = {day: set(group.loc[np.isfinite(group["pred_log_var"]), "ticker"])
                                  for day, group in frame.groupby("origin_date")}
        for order in regular_orders(calendar, horizon, calendar[0]):
            base = weight_by_day.get(order.signal_date)
            intended = member_by_day[order.return_start_date]
            tickers = set() if base is None else set(base.index) & intended
            target_weights = pd.Series(dtype="float64") if base is None else base.loc[
                list(tickers), "weight_after_return"]
            prices = price_by_day.get(order.execution_date)
            priced = set() if prices is None else set(prices.index[prices["adjusted_close"].notna()])
            actions = price_by_day.get(order.return_start_date)
            pending = set() if actions is None else set(actions.index[actions["requires_holdings_rule"].fillna(False)])
            common = set.intersection(*(predictions[model].get(order.signal_date, set())
                                        for model in MODELS))
            for model in MODELS:
                predicted = predictions[model].get(order.signal_date, set())
                rows.append({"window_test_year": 2020, "split": "validation_2019",
                             "horizon": horizon, "model": model, "signal_date": order.signal_date,
                             "execution_date": order.execution_date,
                             "return_start_date": order.return_start_date,
                             "base_weight_date": order.signal_date,
                             "target_tickers": len(tickers),
                             "target_weight_sum_before_normalization": float(target_weights.sum()),
                             "missing_execution_prices": len(tickers - priced),
                             "missing_execution_price_weight": float(target_weights.loc[
                                 list(tickers - priced)].sum()),
                             "missing_predictions": len(tickers - predicted),
                             "missing_prediction_weight": float(target_weights.loc[
                                 list(tickers - predicted)].sum()),
                             "missing_common_predictions": len(tickers - common),
                             "missing_common_prediction_weight": float(target_weights.loc[
                                 list(tickers - common)].sum()),
                             "pending_action_flags_on_return_start": len(tickers & pending),
                             "pdf_individual_timestamp_verified": False,
                             "base_weight_rule": "signal_date_after_close_lagged_weights"})
    result = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / "validation_2019_order_inputs.csv", index=False)
    summary = {"scope": "2019 validation of w2020; input audit, no portfolio returns",
               "orders_by_horizon": {str(h): int(result.loc[result["horizon"].eq(h), "execution_date"].nunique())
                                     for h in (5, 22)},
               "rows": len(result),
               "model_order_rows_with_empty_target": int(result["target_tickers"].eq(0).sum()),
               "model_order_rows_with_missing_execution_price": int(result[
                   "missing_execution_prices"].gt(0).sum()),
               "model_order_rows_with_missing_prediction": int(result["missing_predictions"].gt(0).sum()),
               "model_order_rows_with_pending_action_flag": int(result[
                   "pending_action_flags_on_return_start"].gt(0).sum()),
               "unique_execution_dates_with_missing_price_by_horizon": {
                   str(h): int(result.loc[result["horizon"].eq(h) & result[
                       "missing_execution_prices"].gt(0), "execution_date"].nunique()) for h in (5, 22)
               },
               "pdf_individual_timestamp_verified": False}
    (out_dir / "validation_2019_order_inputs_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.out or args.root / "data/interim/rq2_preflight"),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
