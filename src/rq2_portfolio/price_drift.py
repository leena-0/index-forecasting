"""ETF PDF 주식 비중의 수정종가 가격수익률 기반 drift.

`snapshot_date`를 그날 장 시작 전에 받은 파일의 날짜로 취급하는 계산 틀이다.
실제 공개·정정 시각은 입력 파일에 없으므로 산출물은 시점 검증 전 후보이며
거래 가능 비중이라고 판정하지 않는다. KRX 무거래 근거가 있으면 가격을
동결하고, 재개일에는 마지막 유효 수정종가 대비 변화를 반영한다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .core import PortfolioError
from .event_pdf import combine_pdf_snapshots


def start_of_day_weights(snapshots: pd.DataFrame) -> pd.DataFrame:
    """PDF D일 비중을 D일 수익률 반영 전 비중으로 바꾼다.

    PDF의 `시가총액 구성비중`(`equity_weight_pct`)은 `시가총액` = 주식수 × D일 종가로
    계산돼 D일 수익률이 이미 들어 있다. `평가금액`(`valuation`) = 주식수 × D−1일 종가이므로
    D일 시작 비중은 ``w_i = 평가금액_i / Σ_j 평가금액_j`` (주식만, 현금 제외)이다.
    2020–2024 PDF 18개를 Open API 원종가와 대조해 두 열의 가격 기준을 확인했다
    (#80, docs/RQ2_TEST_RESULTS.md). 원래 값은 `close_weight_pct`로 남긴다.
    """
    if "valuation" not in snapshots:
        raise PortfolioError("ETF 스냅샷에 평가금액(valuation) 열이 없습니다")
    snap = snapshots.copy()
    snap["snapshot_date"] = pd.to_datetime(snap["snapshot_date"])
    value = pd.to_numeric(snap["valuation"], errors="coerce")
    if value.isna().any() or (value < 0).any():
        raise PortfolioError("ETF 스냅샷 평가금액이 결측이거나 음수입니다")
    total = value.groupby(snap["snapshot_date"]).transform("sum")
    if (total <= 0).any():
        raise PortfolioError("ETF 스냅샷 평가금액 합계가 0 이하입니다")
    snap["close_weight_pct"] = snap["equity_weight_pct"]
    snap["equity_weight_pct"] = value / total * 100.0
    return snap


def build_price_drift(
    snapshots: pd.DataFrame,
    returns: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    *,
    as_of: str | pd.Timestamp | None = None,
    no_trade_evidence: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """그날 시작 시점 비중과 그날 가격수익률 반영 후 비중을 구분한다.

    스냅샷 날짜 D에는 PDF 비중을 D일 시작 비중으로 놓는다. D일 수익률을
    적용한 비중은 D일 종가 비중이며 다음 거래일 시작 비중이다. 어느 보유
    종목의 수익률이 계산 불가능하고 KRX 무거래·재개 근거도 없으면 그날
    전체를 결측으로 두고, 다음 스냅샷에서만 계산을 재개한다.
    """
    required_snap = {"snapshot_date", "ticker", "equity_weight_pct"}
    required_ret = {"date", "ticker", "return"}
    if required_snap - set(snapshots):
        raise PortfolioError(f"ETF 스냅샷 필수 열이 없습니다: {sorted(required_snap - set(snapshots))}")
    if required_ret - set(returns):
        raise PortfolioError(f"가격수익률 필수 열이 없습니다: {sorted(required_ret - set(returns))}")
    calendar = pd.DatetimeIndex(pd.to_datetime(calendar))
    if calendar.has_duplicates or not calendar.is_monotonic_increasing or calendar.empty:
        raise PortfolioError("거래일 달력은 중복 없는 오름차순이어야 합니다")
    if as_of is not None:
        calendar = calendar[calendar <= pd.Timestamp(as_of)]
    snap = snapshots.copy()
    snap["snapshot_date"] = pd.to_datetime(snap["snapshot_date"])
    snap["ticker"] = snap["ticker"].astype("string").str.zfill(6)
    snap["equity_weight_pct"] = pd.to_numeric(snap["equity_weight_pct"], errors="coerce")
    if snap.duplicated(["snapshot_date", "ticker"]).any():
        raise PortfolioError("ETF 스냅샷 종목·날짜 키가 중복됩니다")
    if snap[["snapshot_date", "ticker", "equity_weight_pct"]].isna().any(axis=None):
        raise PortfolioError("ETF 스냅샷 필수 값이 결측입니다")
    if (snap["equity_weight_pct"] < 0).any():
        raise PortfolioError("ETF 스냅샷 비중이 음수입니다")
    sums = snap.groupby("snapshot_date")["equity_weight_pct"].sum()
    if not np.isclose(sums, 100.0, atol=1e-6).all():
        raise PortfolioError("ETF 스냅샷 비중 합계가 100%가 아닙니다")
    anchors = set(snap["snapshot_date"])
    if not anchors.issubset(set(calendar)):
        raise PortfolioError("ETF 스냅샷 날짜가 거래일 달력에 없습니다")
    r = returns.loc[:, ["date", "ticker", "return"]].copy()
    r["date"] = pd.to_datetime(r["date"])
    r["ticker"] = r["ticker"].astype("string").str.zfill(6)
    r["return"] = pd.to_numeric(r["return"], errors="coerce")
    if r.duplicated(["date", "ticker"]).any():
        raise PortfolioError("가격수익률 종목·날짜 키가 중복됩니다")
    no_trade = set()
    resume_prices = None
    if no_trade_evidence is not None:
        if "adjusted_close" not in returns:
            raise PortfolioError("무거래 근거 사용 시 수정종가가 필요합니다")
        evidence = no_trade_evidence.copy()
        evidence["date"] = pd.to_datetime(evidence["date"])
        if evidence.duplicated(["date", "ticker"]).any():
            raise PortfolioError("무거래 근거 종목·날짜 키가 중복됩니다")
        no_trade = set(zip(evidence.loc[evidence["evidence_status"].eq("no_trade_observed"), "date"],
                           evidence.loc[evidence["evidence_status"].eq("no_trade_observed"), "ticker"]))
        prices = returns[["date", "ticker", "adjusted_close"]].copy()
        prices["date"] = pd.to_datetime(prices["date"])
        prices["ticker"] = prices["ticker"].astype("string").str.zfill(6)
        prices = prices.sort_values(["ticker", "date"])
        prices["prior_valid_date"] = prices["date"].where(prices["adjusted_close"].notna())
        prices["prior_valid_date"] = prices.groupby("ticker")["prior_valid_date"].transform(
            lambda column: column.ffill().shift())
        prices["prior_valid_close"] = prices.groupby("ticker")["adjusted_close"].transform(
            lambda column: column.ffill().shift())
        resume_prices = prices.set_index(["date", "ticker"])
    indexed = r.set_index(["date", "ticker"])["return"]
    snapshot_groups = {date: group.set_index("ticker") for date, group in snap.groupby("snapshot_date")}
    current = None
    anchor_date = None
    anchor_tickers = pd.Index([], dtype="string")
    rows, quality_rows, missing_rows = [], [], []
    first = min(anchors)
    for date in calendar[calendar >= first]:
        if date in snapshot_groups:
            group = snapshot_groups[date]
            anchor_date = date
            anchor_tickers = group.index
            current = group["equity_weight_pct"].astype(float) / 100.0
            source_file = group["source_file"].iloc[0] if "source_file" in group else ""
            source_sha256 = group["source_sha256"].iloc[0] if "source_sha256" in group else ""
            source = "snapshot"
        else:
            source = "price_return_drift"
        no_trade_count = 0
        resume_count = 0
        if current is None:
            day = pd.DataFrame({"date": date, "ticker": anchor_tickers,
                                "weight_before_return": np.nan, "weight_after_return": np.nan,
                                "return_used": np.nan,
                                "return_method": "prior_drift_incomplete"})
            reason = "prior_drift_incomplete"
            missing_count = 0
        else:
            before = current.reindex(anchor_tickers)
            key = pd.MultiIndex.from_product([[date], anchor_tickers], names=["date", "ticker"])
            daily_return = indexed.reindex(key).to_numpy(dtype=float).copy()
            methods = np.where(np.isfinite(daily_return), "observed_daily_return", "unresolved_return").astype(object)
            if resume_prices is not None:
                for j, ticker in enumerate(anchor_tickers):
                    if np.isfinite(daily_return[j]):
                        continue
                    if (date, ticker) in no_trade:
                        daily_return[j] = 0.0
                        methods[j] = "verified_no_trade_carry"
                        no_trade_count += 1
                    elif (date, ticker) in resume_prices.index:
                        observation = resume_prices.loc[(date, ticker)]
                        prior_date = observation["prior_valid_date"]
                        prior_close = observation["prior_valid_close"]
                        close = observation["adjusted_close"]
                        intervening = calendar[(calendar > prior_date) & (calendar < date)] if pd.notna(prior_date) else []
                        if (pd.notna(close) and pd.notna(prior_close) and prior_close > 0 and
                                len(intervening) > 0 and
                                all((gap_date, ticker) in no_trade for gap_date in intervening)):
                            daily_return[j] = close / prior_close - 1
                            methods[j] = "cross_gap_adjusted_close"
                            resume_count += 1
            invalid = ~np.isfinite(daily_return) | (daily_return < -1)
            # 비중 0인 종목은 당일 수익률이 평가에 영향을 주지 않는다.
            invalid &= before.to_numpy(dtype=float) > 0
            missing_count = int(invalid.sum())
            if missing_count:
                for ticker, weight, ret in zip(anchor_tickers[invalid], before.to_numpy()[invalid], daily_return[invalid]):
                    missing_rows.append({"date": date, "ticker": ticker, "anchor_date": anchor_date,
                                         "reference_weight": float(weight),
                                         "reason": "return_missing" if not np.isfinite(ret) else "return_below_minus_one"})
                after = np.full(len(anchor_tickers), np.nan)
                reason = "required_return_missing"
                current = None
            else:
                growth = before.to_numpy(dtype=float) * (1 + np.nan_to_num(daily_return, nan=0.0))
                total = float(growth.sum())
                if total <= 0:
                    raise PortfolioError(f"가격수익률 반영 후 비중 합계가 0입니다: {date.date()}")
                after = growth / total
                current = pd.Series(after, index=anchor_tickers)
                reason = ""
            day = pd.DataFrame({"date": date, "ticker": anchor_tickers,
                                "weight_before_return": before.to_numpy(dtype=float),
                                "weight_after_return": after,
                                "return_used": daily_return, "return_method": methods})
        day["anchor_date"] = anchor_date
        day["weight_source"] = source
        day["source_file"] = source_file
        day["source_sha256"] = source_sha256
        rows.append(day)
        quality_rows.append({"date": date, "anchor_date": anchor_date,
                             "before_complete": bool(day["weight_before_return"].notna().all()),
                             "after_complete": bool(day["weight_after_return"].notna().all()),
                             "missing_tickers": missing_count, "reason": reason,
                             "no_trade_carried": no_trade_count,
                             "cross_gap_revalued": resume_count,
                             "availability_verified": False})
    daily = pd.concat(rows, ignore_index=True)
    quality = pd.DataFrame(quality_rows)
    missing = pd.DataFrame(missing_rows, columns=["date", "ticker", "anchor_date", "reference_weight", "reason"])
    return daily, quality, missing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--snapshots", type=Path, default=root / "data/interim/etf_pdf/monthly_equities.parquet")
    parser.add_argument("--returns", type=Path, default=root / "data/interim/rq2_returns/returns.parquet")
    parser.add_argument("--events", type=Path, default=root / "data/manual/etf_pdf_events")
    parser.add_argument("--no-trade-evidence", type=Path,
                        default=root / "data/interim/rq2_returns/no_trade_evidence.parquet")
    parser.add_argument("--out", type=Path, default=root / "data/interim/rq2_price_drift")
    parser.add_argument("--as-of", default="2024-12-30")
    args = parser.parse_args()
    snapshots = pd.read_parquet(args.snapshots)
    snapshots, event_sources = combine_pdf_snapshots(snapshots, args.events)
    snapshots = start_of_day_weights(snapshots)
    returns = pd.read_parquet(args.returns, columns=["date", "ticker", "return", "adjusted_close"])
    no_trade_evidence = pd.read_parquet(args.no_trade_evidence) if args.no_trade_evidence.is_file() else None
    calendar = pd.DatetimeIndex(sorted(returns["date"].unique()))
    daily, quality, missing = build_price_drift(snapshots[snapshots["snapshot_date"] <= args.as_of],
                                                returns, calendar, as_of=args.as_of,
                                                no_trade_evidence=no_trade_evidence)
    args.out.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(args.out / "daily_weights.parquet", index=False)
    daily[daily["return_method"].eq("cross_gap_adjusted_close")].to_csv(
        args.out / "cross_gap_revaluations.csv", index=False)
    quality.to_csv(args.out / "daily_quality.csv", index=False)
    missing.to_csv(args.out / "missing_returns.csv", index=False)
    event_sources.to_csv(args.out / "event_sources.csv", index=False)
    summary = {"scope": "월말·구성 변경일 ETF PDF 가격수익률 drift 계산 후보; 공개 시각 미검증",
               "event_pdf_files": len(event_sources), "snapshot_dates": int(snapshots["snapshot_date"].nunique()),
               "dates": len(quality), "complete_before_dates": int(quality["before_complete"].sum()),
               "complete_after_dates": int(quality["after_complete"].sum()),
               "missing_return_rows": len(missing), "no_trade_evidence_used": no_trade_evidence is not None,
               "no_trade_carried_rows": int(quality["no_trade_carried"].sum()),
               "cross_gap_revalued_rows": int(quality["cross_gap_revalued"].sum()),
               "availability_verified": False,
               "snapshot_weight_basis": "valuation (shares x previous close); D-day start-of-day weight"}
    (args.out / "meta.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
