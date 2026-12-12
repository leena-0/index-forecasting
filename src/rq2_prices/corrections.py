"""공시로 확인한 수정종가 조정계수 오류를 구간 단위로 보정한다."""

import numpy as np
import pandas as pd


def apply_price_corrections(prices: pd.DataFrame, rules: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """원본을 보존한 채 검증된 구간에 배율을 적용하고 적용 내역을 반환한다."""
    out = prices.copy()
    out["original_adjusted_close"] = out["adjusted_close"]
    out["correction_factor"] = 1.0
    out["correction_reason"] = ""
    out["correction_source"] = ""
    columns = ["ticker", "start", "end", "anchor_date", "expected_anchor_close", "factor", "rows"]
    if rules is None or rules.empty:
        return out, pd.DataFrame(columns=columns)
    required = {"ticker", "start", "end", "anchor_date", "expected_anchor_close", "factor", "reason", "source_url"}
    if not required <= set(rules):
        raise ValueError(f"수정종가 보정 규칙 필수 열 누락: {sorted(required - set(rules))}")
    seen = pd.Series(False, index=out.index)
    audit = []
    for rule in rules.itertuples(index=False):
        ticker = str(rule.ticker).zfill(6)
        start, end, anchor_date = map(pd.Timestamp, (rule.start, rule.end, rule.anchor_date))
        factor = float(rule.factor)
        if start > end or not start <= anchor_date <= end or not np.isfinite(factor) or factor <= 0:
            raise ValueError(f"{ticker}: 보정 기간·기준일·배율 오류")
        anchor = out.loc[(out.ticker == ticker) & (out.date == anchor_date), "original_adjusted_close"]
        if len(anchor) != 1 or not np.isclose(anchor.iloc[0], float(rule.expected_anchor_close), atol=0.01):
            raise ValueError(f"{ticker} {anchor_date.date()}: 원본 가격이 규칙의 기대값과 달라 재검증이 필요합니다")
        mask = (out.ticker == ticker) & out.date.between(start, end)
        if not mask.any() or seen.loc[mask].any():
            raise ValueError(f"{ticker}: 보정 대상이 없거나 규칙 기간이 중복됩니다")
        out.loc[mask, "adjusted_close"] *= factor
        out.loc[mask, "correction_factor"] = factor
        out.loc[mask, "correction_reason"] = rule.reason
        out.loc[mask, "correction_source"] = rule.source_url
        out.loc[mask, "price_source"] = "pykrx_adjusted_corrected"
        seen.loc[mask] = True
        audit.append({"ticker": ticker, "start": start.date(), "end": end.date(),
                      "anchor_date": anchor_date.date(), "expected_anchor_close": rule.expected_anchor_close,
                      "factor": factor, "rows": int(mask.sum()), "reason": rule.reason,
                      "source_url": rule.source_url})
    return out, pd.DataFrame(audit)
