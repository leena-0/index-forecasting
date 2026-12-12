"""구성종목 전체의 수정종가 수익률과 검증된 KRX 보완 구간을 만든다."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.constituent_validation import load_snapshots
from src.price_validation.compare import load_krx


def universe(snapshot_dir: Path, end: str = "2024-12-30") -> list[str]:
    """기준일 이전 공식 스냅샷의 합집합. 편출·상장폐지 종목도 유지한다."""
    snapshots, _ = load_snapshots(Path(snapshot_dir))
    codes = {ticker for date, members in snapshots.items() if date <= pd.Timestamp(end)
             for ticker in members}
    if not codes:
        raise ValueError("기준일 이전 구성종목이 없습니다")
    return sorted(codes)


def normalize_ohlcv(frame: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """PyKRX 한 종목 응답을 날짜·종목코드·수정종가로 정규화한다."""
    if frame.empty:
        return pd.DataFrame(columns=["ticker", "date", "price_source", "adjusted_close", "volume"])
    close_col = "종가" if "종가" in frame else "close"
    volume_col = "거래량" if "거래량" in frame else "volume"
    if close_col not in frame or volume_col not in frame:
        raise ValueError(f"{ticker}: PyKRX 종가·거래량 열이 없습니다")
    dates = pd.to_datetime(frame.index if "date" not in frame else frame["date"], errors="coerce")
    out = pd.DataFrame({"ticker": ticker, "date": dates.to_numpy(), "price_source": "pykrx_adjusted",
                        "adjusted_close": pd.to_numeric(frame[close_col].to_numpy(), errors="coerce"),
                        "volume": pd.to_numeric(frame[volume_col].to_numpy(), errors="coerce")})
    if out["date"].isna().any() or out.duplicated(["ticker", "date"]).any():
        raise ValueError(f"{ticker}: 날짜 오류 또는 중복")
    out.loc[out["adjusted_close"].le(0) | out["volume"].le(0), "adjusted_close"] = np.nan
    return out.sort_values("date", ignore_index=True)


def adjusted_returns(prices: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """연속 거래일의 단순수익률: P_t / P_(t-1) - 1. 거래정지·누락 직후는 결측."""
    out = prices.sort_values(["ticker", "date"]).copy()
    if out.duplicated(["ticker", "date"]).any():
        raise ValueError("수정종가에 중복된 (종목, 날짜)가 있습니다")
    out["date"] = pd.to_datetime(out["date"])
    calendar = pd.DatetimeIndex(calendar).sort_values().unique()
    position = pd.Series(np.arange(len(calendar)), index=calendar)
    out["calendar_pos"] = out["date"].map(position)
    if out["calendar_pos"].isna().any():
        raise ValueError("수정종가에 KRX 거래일이 아닌 날짜가 있습니다")
    group = out.groupby("ticker", sort=False)
    previous = group["adjusted_close"].shift()
    previous_volume = group["volume"].shift()
    previous_source = group["price_source"].shift() if "price_source" in out else None
    contiguous = out["calendar_pos"].sub(group["calendar_pos"].shift()).eq(1)
    valid = (contiguous & out["adjusted_close"].gt(0) & previous.gt(0)
             & out["volume"].gt(0) & previous_volume.gt(0))
    out["adjusted_return"] = (out["adjusted_close"] / previous - 1).where(valid)
    if previous_source is not None:
        corrected = (out["price_source"].eq("pykrx_adjusted_corrected")
                     | previous_source.eq("pykrx_adjusted_corrected"))
        out["return_price_source"] = out["price_source"].where(~corrected, "pykrx_adjusted_corrected")
    return out.drop(columns="calendar_pos")


def validate_fallback(adjusted: pd.DataFrame, krx: pd.DataFrame,
                      min_overlap: int = 20, max_error: float = 0.001) -> pd.DataFrame:
    """겹치는 정상일의 단순수익률 오차로 종목별 KRX 보완 적합성을 판정한다."""
    reference = krx[["ticker", "date", "krx_ret", "base_adjustment"]].copy()
    reference["krx_return"] = np.expm1(reference["krx_ret"])
    both = adjusted[["ticker", "date", "adjusted_return"]].merge(reference, on=["ticker", "date"])
    both = both[both["adjusted_return"].notna() & both["krx_return"].notna()
                & ~both["base_adjustment"]].copy()
    both["error"] = (both["adjusted_return"] - both["krx_return"]).abs()
    stats = both.groupby("ticker").agg(overlap=("error", "size"),
                                       max_abs_error=("error", "max")).reset_index()
    stats["fallback_allowed"] = stats["overlap"].ge(min_overlap) & stats["max_abs_error"].le(max_error)
    return stats


def combine_returns(adjusted: pd.DataFrame, krx: pd.DataFrame, eligibility: pd.DataFrame,
                    overrides: pd.DataFrame | None = None, discrepancy_limit: float = 0.005) -> pd.DataFrame:
    """수정주가 우선. 큰 불일치는 제외하고 검증된 수동 예외만 KRX 기준가로 대체한다."""
    reference = krx[["ticker", "date", "krx_ret", "base_price_valid", "base_adjustment", "corp_action"]].copy()
    reference["krx_return"] = np.expm1(reference["krx_ret"])
    fields = ["ticker", "date", "adjusted_close", "adjusted_return"]
    if "price_source" in adjusted:
        fields.append("price_source")
    if "return_price_source" in adjusted:
        fields.append("return_price_source")
    out = reference.merge(adjusted[fields],
                          on=["ticker", "date"], how="outer", validate="one_to_one")
    out = out.merge(eligibility[["ticker", "fallback_allowed"]], on="ticker", how="left", validate="many_to_one")
    discrepancy = ((out["adjusted_return"] - out["krx_return"]).abs() > discrepancy_limit)
    use_adjusted = out["adjusted_return"].notna() & ~discrepancy
    fallback_allowed = out["fallback_allowed"].fillna(False).astype(bool)
    base_valid = out["base_price_valid"].fillna(False).astype(bool)
    base_adjustment = out["base_adjustment"].fillna(False).astype(bool)
    corp_action = out["corp_action"].fillna(False).astype(bool)
    # 가격 행은 있지만 전일 가격·거래가 없어 계산할 수 없는 날(첫날, 거래정지
    # 직후 등)과 두 출처가 크게 다른 날은 누락 가격으로 간주하지 않는다.
    use_krx = (out["adjusted_close"].isna() & out["adjusted_return"].isna()
               & fallback_allowed & base_valid & out["krx_return"].notna()
               & ~base_adjustment & ~corp_action)
    out["return"] = out["adjusted_return"].where(use_adjusted, out["krx_return"].where(use_krx))
    out["source"] = np.select([use_adjusted, use_krx], ["adjusted", "krx_base_price"], default="missing")
    if "return_price_source" in out:
        out.loc[use_adjusted, "source"] = out.loc[use_adjusted, "return_price_source"]
    elif "price_source" in out:
        out.loc[use_adjusted, "source"] = out.loc[use_adjusted, "price_source"]
    out["rule"] = np.select([use_adjusted, use_krx],
                            ["adjusted_close / previous_adjusted_close - 1", "close / same_day_base_price - 1"],
                            default="")
    out["quality_flag"] = np.where(discrepancy, "adjusted_krx_discrepancy", "")
    out["override_reason"] = ""
    out["override_source"] = ""
    if overrides is not None and not overrides.empty:
        required = {"ticker", "date", "reason", "source_url"}
        if not required <= set(overrides):
            raise ValueError(f"수동 예외 필수 열 누락: {sorted(required - set(overrides))}")
        override = overrides.copy()
        override["date"] = pd.to_datetime(override["date"])
        override["ticker"] = override["ticker"].astype(str).str.zfill(6)
        if override.duplicated(["ticker", "date"]).any():
            raise ValueError("수동 예외에 중복된 (종목, 날짜)가 있습니다")
        out = out.merge(override, on=["ticker", "date"], how="left", validate="one_to_one")
        chosen = out["reason"].notna()
        if (chosen & (~base_valid | out["krx_return"].isna())).any():
            raise ValueError("KRX 기준가 수익률을 사용할 수 없는 수동 예외가 있습니다")
        out.loc[chosen, "return"] = out.loc[chosen, "krx_return"]
        out.loc[chosen, "source"] = "krx_verified_override"
        out.loc[chosen, "rule"] = "close / same_day_base_price - 1; verified corporate action"
        out.loc[chosen, "override_reason"] = out.loc[chosen, "reason"]
        out.loc[chosen, "override_source"] = out.loc[chosen, "source_url"]
        out = out.drop(columns=["reason", "source_url"])
    return out.sort_values(["ticker", "date"], ignore_index=True)


def krx_calendar(openapi_dir: Path, end: str) -> pd.DatetimeIndex:
    files = sorted((Path(openapi_dir) / "kosdaq_daily").glob("date=*.parquet"))
    return pd.DatetimeIndex([pd.Timestamp(p.stem[5:]) for p in files
                             if pd.Timestamp(p.stem[5:]) <= pd.Timestamp(end) and pq.ParquetFile(p).metadata.num_rows])


def load_krx_returns(openapi_dir: Path, start: str, end: str, tickers: list[str]) -> pd.DataFrame:
    return load_krx(openapi_dir, start, end, tickers)
