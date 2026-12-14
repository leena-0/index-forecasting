"""KRX 일별 원자료로 가격 결측일의 무거래 사실을 대조한다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def load_no_trade_evidence(keys: pd.DataFrame, daily_dir: Path) -> pd.DataFrame:
    """가격 결측 키에 한해 거래량·OHLC를 확인한다. 거래정지 사유는 추론하지 않는다."""
    expected = {"date", "ticker"}
    if expected - set(keys):
        raise ValueError("KRX 확인 대상에는 date와 ticker가 필요합니다")
    keys = keys[["date", "ticker"]].drop_duplicates().copy()
    keys["date"] = pd.to_datetime(keys["date"])
    keys["ticker"] = keys["ticker"].astype("string").str.zfill(6)
    if keys.empty:
        return pd.DataFrame(columns=["date", "ticker", "evidence_status"])
    parts = []
    columns = ["ISU_CD", "TDD_CLSPRC", "TDD_OPNPRC", "TDD_HGPRC", "TDD_LWPRC", "ACC_TRDVOL"]
    for date, group in keys.groupby("date"):
        path = daily_dir / f"date={date:%Y%m%d}.parquet"
        if not path.is_file():
            part = group.copy()
            part["krx_file_present"] = False
            parts.append(part)
            continue
        raw = pd.read_parquet(path, columns=columns)
        raw["ticker"] = raw["ISU_CD"].astype("string").str.zfill(6)
        raw = raw[raw["ticker"].isin(group["ticker"])].copy()
        raw["date"] = date
        part = group.merge(raw.drop(columns="ISU_CD"), on=["date", "ticker"], how="left",
                           validate="one_to_one")
        part["krx_file_present"] = True
        parts.append(part)
    result = pd.concat(parts, ignore_index=True)
    for column in columns[1:]:
        if column not in result:
            result[column] = pd.NA
        result[column] = pd.to_numeric(result[column].astype("string").str.replace(",", "", regex=False),
                                       errors="coerce")
    no_trade = (result["ACC_TRDVOL"].eq(0) & result["TDD_OPNPRC"].eq(0) &
                result["TDD_HGPRC"].eq(0) & result["TDD_LWPRC"].eq(0))
    result["evidence_status"] = "krx_row_absent"
    result.loc[~result["krx_file_present"], "evidence_status"] = "krx_file_absent"
    result.loc[result["ACC_TRDVOL"].gt(0), "evidence_status"] = "traded"
    result.loc[no_trade, "evidence_status"] = "no_trade_observed"
    result.loc[result["ACC_TRDVOL"].eq(0) & ~no_trade, "evidence_status"] = "zero_volume_ambiguous"
    return result.sort_values(["date", "ticker"], ignore_index=True)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--returns", type=Path, default=root / "data/interim/rq2_returns/returns.parquet")
    parser.add_argument("--daily", type=Path, default=root / "data/raw/openapi/kosdaq_daily")
    parser.add_argument("--out", type=Path, default=root / "data/interim/rq2_returns/no_trade_evidence.parquet")
    args = parser.parse_args()
    returns = pd.read_parquet(args.returns, columns=["date", "ticker", "adjusted_close"])
    evidence = load_no_trade_evidence(returns[returns["adjusted_close"].isna()], args.daily)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    evidence.to_parquet(args.out, index=False)
    print(json.dumps({"rows": len(evidence), "by_status": evidence["evidence_status"].value_counts().to_dict()},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
