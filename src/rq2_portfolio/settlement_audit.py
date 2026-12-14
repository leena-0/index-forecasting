"""보유 가능성이 확인된 합병의 정산 조건과 KRX 상장일 종가를 대조한다."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal, InvalidOperation
from pathlib import Path

import pandas as pd

from .core import PortfolioError


@dataclass(frozen=True)
class MergerSettlement:
    successor_shares: int
    fractional_share: Decimal
    fractional_cash: Decimal


def settle_integer_shares(old_shares: int, shares_per_old_share: str,
                          successor_listing_close: str) -> MergerSettlement:
    """실제 정수 보유 주식의 신주와 단주 현금 이론값을 계산한다.

    원 단위 현금 반올림은 공시별 지급 규칙 확인 전까지 적용하지 않는다.
    수정주가 기반 합성 수량을 이 함수의 old_shares로 넘겨서는 안 된다.
    """
    if isinstance(old_shares, bool) or not isinstance(old_shares, int) or old_shares < 0:
        raise PortfolioError("합병 전 실제 보유 주식 수는 0 이상의 정수여야 합니다")
    try:
        ratio = Decimal(str(shares_per_old_share))
        close = Decimal(str(successor_listing_close))
    except InvalidOperation as exc:
        raise PortfolioError("교환비율과 신주 상장일 종가는 숫자여야 합니다") from exc
    if not ratio.is_finite() or ratio <= 0 or not close.is_finite() or close <= 0:
        raise PortfolioError("교환비율과 신주 상장일 종가는 유한한 양수여야 합니다")
    entitlement = old_shares * ratio
    whole = int(entitlement.to_integral_value(rounding=ROUND_FLOOR))
    fractional = entitlement - whole
    return MergerSettlement(whole, fractional, fractional * close)


def audit_merger_terms(exposure: pd.DataFrame, terms: pd.DataFrame, daily_dir: Path) -> pd.DataFrame:
    """단주 현금 기준 가격의 존재를 점검한다. 합성 보유 수량의 정산은 하지 않는다."""
    direct = exposure.loc[
        exposure["exposure_priority"].eq("direct_exposure_needs_settlement"),
        ["ticker", "company", "last_active_date", "proxy_weight_before_return", "shares_per_old_share"],
    ].copy()
    direct["ticker"] = direct["ticker"].astype("string").str.zfill(6)
    terms = terms.copy()
    terms["old_ticker"] = terms["old_ticker"].astype("string").str.zfill(6)
    terms["successor_ticker"] = terms["successor_ticker"].astype("string").str.zfill(6)
    if terms["old_ticker"].duplicated().any():
        raise PortfolioError("합병 정산 조건의 소멸 종목이 중복됩니다")
    result = direct.merge(terms, left_on="ticker", right_on="old_ticker", how="left", validate="one_to_one")
    if result["new_share_listing_date"].isna().any():
        raise PortfolioError("직접 노출 합병에 정산 조건이 없습니다")
    result["successor_listing_close"] = pd.NA
    result["settlement_price_status"] = "krx_daily_file_absent"
    for index, event in result.iterrows():
        date = pd.Timestamp(event["new_share_listing_date"])
        path = daily_dir / f"date={date:%Y%m%d}.parquet"
        if not path.is_file():
            continue
        daily = pd.read_parquet(path, columns=["ISU_CD", "TDD_CLSPRC"])
        matches = daily[daily["ISU_CD"].astype("string").str.zfill(6).eq(event["successor_ticker"])]
        if len(matches) != 1:
            result.loc[index, "settlement_price_status"] = "successor_row_absent"
            continue
        close = pd.to_numeric(matches["TDD_CLSPRC"], errors="coerce").iloc[0]
        if pd.isna(close) or close <= 0:
            result.loc[index, "settlement_price_status"] = "successor_close_invalid"
            continue
        result.loc[index, "successor_listing_close"] = float(close)
        result.loc[index, "settlement_price_status"] = "listing_close_observed"
    return result[["ticker", "company", "last_active_date", "proxy_weight_before_return",
                   "successor_ticker", "shares_per_old_share", "new_share_listing_date",
                   "fractional_cash_basis", "successor_listing_close", "settlement_price_status",
                   "source_url"]].rename(columns={"source_url": "settlement_terms_source_url"})


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    args = parser.parse_args()
    preflight = args.root / "data/interim/rq2_preflight"
    exposure = pd.read_csv(preflight / "terminal_exposure_audit.csv", dtype={"ticker": "string"})
    support_path = preflight / "event_holdings_support_screen.csv"
    if support_path.is_file():
        support = pd.read_csv(support_path, dtype={"ticker": "string"})
        held = set(support.loc[support["event_kind"].eq("terminal_last_active_close") &
                               support["held_at_event"], "ticker"])
        missing = held - set(exposure.loc[exposure["exposure_priority"].eq(
            "direct_exposure_needs_settlement"), "ticker"])
        if missing:
            additional = exposure[exposure["ticker"].isin(missing)].copy()
            additional["exposure_priority"] = "direct_exposure_needs_settlement"
            exposure = pd.concat([exposure, additional], ignore_index=True)
            exposure = exposure.drop_duplicates("ticker", keep="last")
    terms = pd.read_csv(args.root / "configs/rq2_merger_settlement_terms.csv", dtype={"old_ticker": "string",
                                                                                "successor_ticker": "string"})
    audit = audit_merger_terms(exposure, terms, args.root / "data/raw/openapi/kosdaq_daily")
    audit.to_csv(preflight / "merger_settlement_terms_audit.csv", index=False)
    print(audit.to_string(index=False))


if __name__ == "__main__":
    main()
