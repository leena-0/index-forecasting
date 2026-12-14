"""합병 후 유가증권 종목의 상장일~다음 22거래일 KRX 원종가를 로컬 수집한다.

python -m src.rq2_portfolio.kospi_successors
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from src.krxapi.client import OpenApiClient, RequestBudget
from src.krxapi.collect import DAILY_COLS, check_rows

from .core import PortfolioError


def required_kospi_keys(audit: pd.DataFrame, calendar: pd.DatetimeIndex,
                        kosdaq_dir: Path, sessions_after_listing: int = 22) -> dict[pd.Timestamp, set[str]]:
    """코스닥 상장일 파일에 없는 후속 종목의 최소 가격 점검 구간을 고른다."""
    if sessions_after_listing < 0:
        raise PortfolioError("상장일 이후 거래일 수는 0 이상이어야 합니다")
    required: dict[pd.Timestamp, set[str]] = defaultdict(set)
    for row in audit.itertuples(index=False):
        date = pd.Timestamp(row.new_share_listing_date)
        if date not in calendar:
            raise PortfolioError(f"합병 신주 상장일이 거래일 달력에 없습니다: {date.date()}")
        kosdaq_path = kosdaq_dir / f"date={date:%Y%m%d}.parquet"
        if not kosdaq_path.is_file():
            raise PortfolioError(f"시장 구분을 확인할 코스닥 일별 파일이 없습니다: {date.date()}")
        listed = set(pd.read_parquet(kosdaq_path, columns=["ISU_CD"])["ISU_CD"].astype("string").str.zfill(6))
        ticker = str(row.successor_ticker).zfill(6)
        if ticker in listed:
            continue
        start = calendar.get_loc(date)
        for day in calendar[start:min(start + sessions_after_listing + 1, len(calendar))]:
            required[day].add(ticker)
    return dict(sorted(required.items()))


def audit_successor_window(audit: pd.DataFrame, calendar: pd.DatetimeIndex,
                           kosdaq_dir: Path, kospi_dir: Path,
                           sessions_after_listing: int = 22) -> pd.DataFrame:
    """합병 5건의 신주 상장일부터 22거래일 후까지 원종가 행을 대조한다."""
    rows = []
    for event in audit.itertuples(index=False):
        listing = pd.Timestamp(event.new_share_listing_date)
        if listing not in calendar:
            raise PortfolioError(f"합병 신주 상장일이 거래일 달력에 없습니다: {listing.date()}")
        ticker = str(event.successor_ticker).zfill(6)
        listing_file = kosdaq_dir / f"date={listing:%Y%m%d}.parquet"
        if not listing_file.is_file():
            raise PortfolioError(f"시장 구분용 코스닥 파일이 없습니다: {listing.date()}")
        kosdaq_codes = set(pd.read_parquet(listing_file, columns=["ISU_CD"])["ISU_CD"].astype(
            "string").str.zfill(6))
        market = "KOSDAQ" if ticker in kosdaq_codes else "KOSPI"
        directory = kosdaq_dir if market == "KOSDAQ" else kospi_dir
        start = calendar.get_loc(listing)
        for day in calendar[start:min(start + sessions_after_listing + 1, len(calendar))]:
            path = directory / f"date={day:%Y%m%d}.parquet"
            status, close = "file_absent", None
            if path.is_file():
                daily = pd.read_parquet(path, columns=["ISU_CD", "TDD_CLSPRC"])
                match = daily[daily["ISU_CD"].astype("string").str.zfill(6).eq(ticker)]
                status = "row_absent" if match.empty else "row_duplicate" if len(match) > 1 else "close_invalid"
                if len(match) == 1:
                    value = pd.to_numeric(match["TDD_CLSPRC"], errors="coerce").iloc[0]
                    if pd.notna(value) and value > 0:
                        status, close = "raw_close_observed", float(value)
            rows.append({"old_ticker": str(event.ticker).zfill(6), "successor_ticker": ticker,
                         "listing_date": listing, "date": day, "market": market,
                         "raw_close": close, "status": status, "source_file": str(path)})
    return pd.DataFrame(rows)


def run(root: Path, sessions_after_listing: int = 22) -> dict:
    preflight = root / "data/interim/rq2_preflight"
    audit = pd.read_csv(preflight / "merger_settlement_terms_audit.csv",
                        dtype={"ticker": "string", "successor_ticker": "string"})
    dates = pd.read_parquet(root / "data/interim/rq2_returns/returns.parquet", columns=["date"])["date"]
    calendar = pd.DatetimeIndex(sorted(dates[dates.dt.year.between(2020, 2024)].unique()))
    needed = required_kospi_keys(audit, calendar, root / "data/raw/openapi/kosdaq_daily",
                                 sessions_after_listing)
    output_dir = root / "data/raw/openapi/kospi_daily"
    missing = [date for date in needed if not (output_dir / f"date={date:%Y%m%d}.parquet").is_file()]
    client = None
    if missing:
        load_dotenv(root / ".env")
        key = os.environ.get("KRX_OPENAPI_KEY", "").strip()
        if not key:
            raise PortfolioError("KRX_OPENAPI_KEY가 없어 유가증권 후속 가격을 수집할 수 없습니다")
        client = OpenApiClient(key, RequestBudget(root / "data/_state"))
    rows = []
    for date, tickers in needed.items():
        path = output_dir / f"date={date:%Y%m%d}.parquet"
        if not path.is_file():
            response = client.get("sto/stk_bydd_trd", f"{date:%Y%m%d}")
            check_rows(response, DAILY_COLS, f"{date:%Y%m%d}", unique="ISU_CD", label="유가증권 일별")
            output_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(response).to_parquet(path, index=False)
        daily = pd.read_parquet(path, columns=["ISU_CD", "TDD_CLSPRC"])
        daily["ticker"] = daily["ISU_CD"].astype("string").str.zfill(6)
        for ticker in sorted(tickers):
            match = daily[daily["ticker"].eq(ticker)]
            if len(match) != 1:
                raise PortfolioError(f"유가증권 후속 종목 가격 행이 없습니다: {date.date()} {ticker}")
            close = pd.to_numeric(match["TDD_CLSPRC"], errors="coerce").iloc[0]
            if pd.isna(close) or close <= 0:
                raise PortfolioError(f"유가증권 후속 종목 종가가 유효하지 않습니다: {date.date()} {ticker}")
            rows.append({"date": date, "ticker": ticker, "raw_close": float(close),
                         "source_file": str(path), "source_endpoint": "sto/stk_bydd_trd"})
    pd.DataFrame(rows).to_csv(preflight / "kospi_successor_price_window.csv", index=False)
    coverage = audit_successor_window(audit, calendar, root / "data/raw/openapi/kosdaq_daily",
                                      output_dir, sessions_after_listing)
    coverage.to_csv(preflight / "merger_successor_price_window_coverage.csv", index=False)
    return {"required_dates": len(needed), "new_api_calls": len(missing), "price_rows": len(rows),
            "successor_tickers": sorted(set().union(*needed.values())) if needed else [],
            "all_merger_window_rows": len(coverage),
            "all_merger_window_missing": int(coverage["status"].ne("raw_close_observed").sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--sessions-after-listing", type=int, default=22)
    args = parser.parse_args()
    print(run(args.root, args.sessions_after_listing))


if __name__ == "__main__":
    main()
