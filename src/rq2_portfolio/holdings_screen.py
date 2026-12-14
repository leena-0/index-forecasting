"""RQ2 주문 일정의 보유 종목 경로를 가격·성과 계산 전에 점검한다.

두 전략의 목표 비중은 양수 종목 집합이 같다. 이 점검은 보유 여부만
추적하며 PDF 게시 시각, 체결 가격, 보유 금액, 정산 성과를 검증하지 않는다.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from .core import PortfolioError
from .timing import Entry, Order, combine_orders, entry_order, regular_orders


def simulate_support(
    calendar: pd.DatetimeIndex,
    orders: Sequence[Order],
    targets: Mapping[pd.Timestamp, set[str]],
    tradable: Mapping[pd.Timestamp, set[str]],
    event_keys: Mapping[pd.Timestamp, set[str]],
) -> pd.DataFrame:
    """종가 매수·매도와 거래 불가 종목 동결을 반영해 사건일 보유 여부를 기록한다."""
    order_by_date = {order.execution_date: order for order in orders}
    if len(order_by_date) != len(orders):
        raise PortfolioError("동일 체결일에 주문이 중복됩니다")
    held: set[str] = set()
    rows = []
    for date in calendar:
        before = held.copy()
        order = order_by_date.get(date)
        if order is not None:
            target = targets.get(date)
            if not target:
                raise PortfolioError(f"목표 비중 종목이 없습니다: {date.date()}")
            open_tickers = tradable.get(date, set())
            held = (held - open_tickers) | (target & open_tickers)
        for ticker in event_keys.get(date, set()):
            rows.append({"date": date, "ticker": ticker,
                         "held_before_close": ticker in before,
                         "held_after_close": ticker in held,
                         "order_kind": "" if order is None else order.kind})
    return pd.DataFrame(rows)


def run(root: Path, out_dir: Path) -> dict:
    members = pd.read_parquet(root / "data/dev_wf/members.parquet", columns=["date", "ticker"])
    members = members[members["date"].dt.year.between(2020, 2024)].copy()
    member_by_date = {date: set(group["ticker"]) for date, group in members.groupby("date")}
    returns = pd.read_parquet(root / "data/interim/rq2_returns/returns.parquet",
                              columns=["date", "ticker", "adjusted_close"])
    returns = returns[returns["date"].dt.year.between(2020, 2024)]
    calendar = pd.DatetimeIndex(sorted(returns["date"].unique()))
    tradable = {date: set(group.loc[group["adjusted_close"].notna(), "ticker"])
                for date, group in returns.groupby("date")}
    weights = pd.read_parquet(root / "data/interim/rq2_price_drift/daily_weights.parquet",
                              columns=["date", "ticker", "weight_before_return"])
    weights = weights[weights["date"].isin(calendar) & weights["weight_before_return"].gt(0)]
    proxy_by_date = {date: set(group["ticker"]) for date, group in weights.groupby("date")}
    first_day = pd.read_csv(root / "data/interim/rq2_preflight/first_day_pdf_audit.csv",
                            parse_dates=["effective_date", "notice_date"])
    candidates = first_day[first_day["first_day_adjustment_candidate"]]
    events = pd.read_csv(root / "data/interim/rq2_preflight/holdings_rule_review.csv",
                         dtype={"ticker": "string"}, parse_dates=["date"])
    events = events[events["accounting_status"].eq("action_type_or_rule_pending")]
    terminal = pd.read_csv(root / "data/interim/rq2_preflight/terminal_settlement_review.csv",
                           dtype={"ticker": "string"}, parse_dates=["last_active_date"])
    action_keys = {date: set(group["ticker"]) for date, group in events.groupby("date")}
    terminal_keys = {date: set(group["ticker"]) for date, group in terminal.groupby("last_active_date")}
    event_keys = {date: action_keys.get(date, set()) | terminal_keys.get(date, set())
                  for date in set(action_keys) | set(terminal_keys)}
    rows = []
    for horizon in (5, 22):
        regular = regular_orders(calendar, horizon, calendar[0])
        for scenario in ("regular_only", "first_day_candidates"):
            special = []
            if scenario == "first_day_candidates":
                for event in candidates.itertuples():
                    ticker = str(event.new_tickers).split(",")[0]
                    special.append(entry_order(calendar, Entry(ticker, event.effective_date),
                                               known_date=event.notice_date))
            orders = combine_orders(regular, special)
            targets = {}
            for order in orders:
                target = proxy_by_date.get(order.execution_date, set()) & member_by_date.get(
                    order.return_start_date, set())
                targets[order.execution_date] = target
            path = simulate_support(calendar, orders, targets, tradable, event_keys)
            path["horizon"] = horizon
            path["scenario"] = scenario
            rows.append(path)
    support = pd.concat(rows, ignore_index=True)
    action = events.merge(support, on=["date", "ticker"], how="left", validate="one_to_many")
    action["event_kind"] = "holdings_rule_pending"
    action["held_at_event"] = action["held_before_close"]
    terminal = terminal.rename(columns={"last_active_date": "date"})
    ending = terminal.merge(support, on=["date", "ticker"], how="left", validate="one_to_many")
    ending["event_kind"] = "terminal_last_active_close"
    ending["held_at_event"] = ending["held_after_close"]
    keep = ["event_kind", "date", "ticker", "horizon", "scenario", "held_before_close",
            "held_after_close", "held_at_event", "order_kind"]
    combined = pd.concat([action[keep], ending[keep]], ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_dir / "event_holdings_support_screen.csv", index=False)
    counts = combined.groupby(["event_kind", "horizon", "scenario"], as_index=False).agg(
        events=("ticker", "size"), held_events=("held_at_event", "sum"))
    counts.to_csv(out_dir / "event_holdings_support_summary.csv", index=False)
    summary = {"scope": "보유 종목 집합 점검; 성과·보유 금액 아님",
               "pdf_availability_assumption": "general_preopen_rule_not_individual_timestamp_verified",
               "regular_target_membership_basis": "return_start_date",
               "counts": counts.to_dict("records")}
    (out_dir / "event_holdings_support_meta.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or args.root / "data/interim/rq2_preflight"
    print(json.dumps(run(args.root, out), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
