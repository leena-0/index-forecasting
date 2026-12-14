"""RQ2 A안 백테스트 실행: 두 전략, 지연 없는 기준 시계열, 성과 지표.

    python -m src.rq2_portfolio.backtest --period validation   # 2019 (2020 테스트 윈도우의 검증 연도)
    python -m src.rq2_portfolio.backtest --period test         # 2020–2024, configs/rq2.yaml final: true 필요

고정 규칙은 docs/RQ2_RULES.md. 테스트 기간은 final: true일 때 한 번만 실행한다.
입력은 data/ 아래 로컬 파일이며, 결과에 git commit·입력 해시·규칙을 기록한다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .benchmark import run_benchmark
from .costs import SELL_TAX_BY_YEAR
from .metrics import event_dates, prepare_daily, summarize
from .timing import Entry, TargetInput, active_entries, merger_events_from_audit, regular_orders, run_pair

# 2019년 세율은 법령 원문으로 확인하지 않았다 (2019-06-03 0.30% → 0.25% 인하로 알려짐).
# 검증 연도 코드 점검에만 쓰는 개발 가정이며 보고하지 않는다.
VALIDATION_SELL_TAX_UNVERIFIED = {2019: 0.0025}
MODELS = ("EWMA", "GARCH", "HAR", "LightGBM", "LSTM", "GRU", "TCN", "Transformer", "GNN")
PERIODS = {
    # 평가 연도, 예측 윈도우(연도 → data/preds/wf/w{윈도우}), 결과 폴더
    "validation": {"years": (2019,), "window": {2019: 2020}, "out": "data/interim/rq2_validation_2019"},
    "test": {"years": (2020, 2021, 2022, 2023, 2024), "window": {y: y for y in range(2020, 2025)},
             "out": "data/eval/rq2_test"},
}
INPUTS = ("data/dev_wf/members.parquet", "data/interim/rq2_price_drift/daily_weights.parquet",
          "data/interim/rq2_returns/returns.parquet", "data/validation/constituents/transitions.csv",
          "data/interim/rq2_preflight/merger_settlement_terms_audit.csv",
          "data/interim/rq2_preflight/merger_successor_price_window_coverage.csv")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(root: Path) -> dict:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                            check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                           capture_output=True, text=True, check=True).stdout.strip()
    return {"commit": commit, "tracked_changes": bool(dirty)}


def load_inputs(root: Path, years: tuple[int, ...]) -> dict:
    first, last = min(years), max(years)
    members = pd.read_parquet(root / INPUTS[0], columns=["date", "ticker"])
    members = members[members.date.dt.year.between(first - 1, last)]
    calendar = pd.DatetimeIndex(sorted(members.date.unique()))
    member_map = {d: set(g.ticker) for d, g in members.groupby("date")}
    weights = pd.read_parquet(root / INPUTS[1], columns=["date", "ticker", "weight_before_return",
                                                         "weight_after_return"])
    weights = weights[weights.date.dt.year.between(first, last)]
    after = {d: g.loc[g.weight_after_return.gt(0)].set_index("ticker").weight_after_return
             for d, g in weights.groupby("date")}
    before = {}
    for d, g in weights.groupby("date"):
        g = g[g.weight_before_return.gt(0) & g.ticker.isin(member_map.get(d, set()))]
        before[d] = dict(zip(g.ticker, g.weight_before_return / g.weight_before_return.sum(), strict=True))
    returns = pd.read_parquet(root / INPUTS[2], columns=["date", "ticker", "adjusted_close"])
    returns = returns[returns.date.dt.year.between(first, last)]
    price_map = {d: dict(zip(g.ticker, g.adjusted_close, strict=True)) for d, g in returns.groupby("date")}
    universe = set(members.loc[members.date.dt.year.between(first, last), "ticker"])
    successors = pd.read_csv(root / INPUTS[5], dtype={"successor_ticker": str}, parse_dates=["date"])
    if not successors.status.eq("raw_close_observed").all():
        raise ValueError("합병 후속 종목 원종가가 누락됐습니다")
    for row in successors.itertuples():
        if row.date in price_map:
            price_map[row.date][row.successor_ticker] = float(row.raw_close)
            universe.add(row.successor_ticker)
    prices, halted = {}, {}
    for day in calendar:
        if day.year < first:
            prices[day] = {}
            continue
        valid = {t: float(p) for t, p in price_map.get(day, {}).items() if pd.notna(p) and p > 0}
        halted[day] = universe - set(valid)
        prices[day] = {**valid, **dict.fromkeys(halted[day])}
    transitions = pd.read_csv(root / INPUTS[3], parse_dates=["effective_date"])
    transitions = transitions[transitions.effective_date.dt.year.between(first - 1, last)]
    entries = [Entry(t.strip(), row.effective_date) for row in transitions.itertuples()
               for t in str(row.added).split(",") if t.strip() and t.strip() != "nan"]
    audit = pd.read_csv(root / INPUTS[4], dtype={"ticker": str, "successor_ticker": str})
    mergers = [e for e in merger_events_from_audit(audit) if calendar[0] <= e.listing_date <= calendar[-1]]
    return {"calendar": calendar, "members": member_map, "after": after, "before": before,
            "prices": prices, "halted": halted, "entries": entries, "mergers": mergers}


def build_orders(data: dict, years: tuple[int, ...], h: int) -> tuple[list, dict, list]:
    """연도마다 첫 거래일부터 h일 주기. 신호·수익률 반영이 같은 연도인 주문만 쓴다."""
    calendar, prices = data["calendar"], data["prices"]
    orders = []
    for year in years:
        first = calendar[calendar.year == year][0]
        orders += [o for o in regular_orders(calendar, h, first)
                   if o.signal_date.year == year and o.return_start_date.year == year]
    targets, valid, exceptions = {}, [], []
    for order in orders:
        base = data["after"].get(order.signal_date)
        selected = (pd.Series(dtype=float) if base is None
                    else base.loc[base.index.intersection(list(data["members"][order.return_start_date]))])
        if selected.empty or not np.isfinite(selected.sum()) or selected.sum() <= 0:
            exceptions.append({"horizon": h, "signal_date": order.signal_date,
                               "execution_date": order.execution_date, "reason": "target_weight_empty",
                               "affected_tickers": ""})
            continue
        missing = sorted(t for t in selected.index if prices[order.execution_date].get(t) is None)
        if missing:
            exceptions.append({"horizon": h, "signal_date": order.signal_date,
                               "execution_date": order.execution_date,
                               "reason": "target_tickers_untradable_frozen", "affected_tickers": ",".join(missing)})
        targets[order.execution_date] = TargetInput(
            (selected / selected.sum()).to_dict(),
            order.signal_date.tz_localize("Asia/Seoul") + pd.Timedelta(hours=16), "assumed_lagged_pdf")
        valid.append(order)
    return valid, targets, exceptions


def load_volatility(root: Path, period: dict, h: int) -> dict:
    model_vol = {}
    for model in MODELS:
        frames = []
        for year in period["years"]:
            frame = pd.read_parquet(root / f"data/preds/wf/w{period['window'][year]}/{model}_h{h}.parquet",
                                    columns=["origin_date", "ticker", "pred_log_var"])
            frames.append(frame[frame.origin_date.dt.year.eq(year)])
        frame = pd.concat(frames, ignore_index=True)
        frame = frame[np.isfinite(frame.pred_log_var)].copy()
        frame["vol"] = np.exp(frame.pred_log_var / 2)
        model_vol[model] = {d: dict(zip(g.ticker, g.vol, strict=True)) for d, g in frame.groupby("origin_date")}
    return model_vol


def run(root: Path, period_name: str, out: Path | None = None) -> dict:
    config = yaml.safe_load((root / "configs/rq2.yaml").read_text(encoding="utf-8"))
    if period_name == "test" and config.get("final") is not True:
        raise SystemExit("테스트 기간은 configs/rq2.yaml final: true(팀원 승인 PR)일 때만 실행합니다")
    period = PERIODS[period_name]
    years = period["years"]
    out = out or root / period["out"]
    data = load_inputs(root, years)
    calendar = data["calendar"]
    span = calendar[(calendar.year >= min(years)) & (calendar.year <= max(years))]
    effective = sorted({e.effective_date for e in data["entries"]})
    window = event_dates(span, effective, length=int(config["event_window_days"]))
    tax = SELL_TAX_BY_YEAR if period_name == "test" else VALIDATION_SELL_TAX_UNVERIFIED
    daily_out, bench_out, metric_rows, exceptions, coverage = [], [], [], [], []
    for h in (5, 22):
        orders, targets, exc = build_orders(data, years, h)
        exceptions += exc
        start = orders[0].return_start_date
        bench = run_benchmark(calendar, data["prices"], data["before"], start_return_date=start,
                              halted_by_date=data["halted"], merger_events=data["mergers"])
        bench = bench[bench.date.dt.year.between(min(years), max(years))]
        bench_out.append(bench.assign(horizon=h))
        dates = pd.DatetimeIndex(bench.date)
        scopes = {"all": dates, "event_window": dates.intersection(window)}
        model_vol = load_volatility(root, period, h)
        common = {o.signal_date: set.intersection(*(set(model_vol[m].get(o.signal_date, {})) for m in MODELS))
                  for o in orders}
        for order in orders:
            new = active_entries(calendar, data["entries"], order.return_start_date) & set(targets[order.execution_date].weights)
            weights = targets[order.execution_date].weights
            coverage.append({"horizon": h, "signal_date": order.signal_date, "new_tickers": len(new),
                             "new_without_common_pred": len(new - common[order.signal_date]),
                             "new_weight": sum(weights[t] for t in new),
                             "new_weight_without_common_pred": sum(weights[t] for t in new - common[order.signal_date]),
                             "weight_without_common_pred": sum(w for t, w in weights.items()
                                                               if t not in common[order.signal_date])})
        for model in MODELS:
            vol = {d: {t: v for t, v in row.items() if t in common.get(d, set())}
                   for d, row in model_vol[model].items()}
            for scenario, commission in config["commission"].items():
                daily = run_pair(calendar, data["prices"], orders, targets, vol, data["entries"],
                                 halted_by_date=data["halted"], merger_events=data["mergers"],
                                 allow_assumed_pdf_availability=True, sell_tax_by_year=tax,
                                 commission=float(commission))
                daily = prepare_daily(daily[daily.date.isin(dates)])
                if not np.isfinite(daily[["baseline_nav", "adjusted_nav", "baseline_return",
                                          "adjusted_return"]].to_numpy()).all():
                    raise ValueError(f"비유한 NAV·수익률: {model} h={h} {scenario}")
                daily = daily.assign(horizon=h, model=model, commission_scenario=scenario)
                daily_out.append(daily)
                for scope, scope_dates in scopes.items():
                    metrics = summarize(daily, bench, scope_dates, first_trade_date=orders[0].execution_date,
                                        horizon=h)
                    metric_rows.append({"model": model, "horizon": h, "commission_scenario": scenario,
                                        "commission": float(commission), "scope": scope, **metrics})
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(daily_out, ignore_index=True).to_parquet(out / "daily.parquet", index=False)
    pd.concat(bench_out, ignore_index=True).to_csv(out / "benchmark_daily.csv", index=False)
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(exceptions).to_csv(out / "order_exceptions.csv", index=False)
    coverage = pd.DataFrame(coverage)
    coverage.to_csv(out / "prediction_coverage.csv", index=False)
    meta = {
        "period": period_name, "years": list(years), "final": config.get("final") is True,
        "reportable": period_name == "test" and config.get("final") is True,
        "git": _git(root), "run_at": pd.Timestamp.now(tz="Asia/Seoul").isoformat(),
        "inputs": {p: _sha256(root / p) for p in INPUTS},
        "prediction_windows": {str(y): f"data/preds/wf/w{w}" for y, w in period["window"].items()},
        "rules": "docs/RQ2_RULES.md",
        "event_window_days": int(config["event_window_days"]),
        "event_window_share": len(window) / len(span),
        "commission": config["commission"], "sell_tax_by_year": tax,
        "sell_tax_verified": period_name == "test",
        "pdf_availability": "assumed signal-day 16:00 KST (first-day entry orders excluded)",
        "accounting": "adjusted-close synthetic fractional units; 5 verified mergers converted",
        "order_exceptions": pd.Series([e["reason"] for e in exceptions]).value_counts().to_dict(),
        "orders": {str(h): int(len(build_orders(data, years, h)[0])) for h in (5, 22)},
        "new_entry_orders_without_common_pred": {
            str(h): {"orders_with_new": int((g.new_tickers > 0).sum()),
                     "new_ticker_slots": int(g.new_tickers.sum()),
                     "new_ticker_slots_without_pred": int(g.new_without_common_pred.sum()),
                     "mean_weight_without_common_pred": float(g.weight_without_common_pred.mean())}
            for h, g in coverage.groupby("horizon")},
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--period", choices=sorted(PERIODS), required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.period, args.out), ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
