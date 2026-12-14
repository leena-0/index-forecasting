"""RQ2 성과 지표 (CLAUDE.md 8.3, RQ2_DESIGN 7절).

입력은 `run_pair` 일별 행(두 전략)과 `run_benchmark` 일별 행이다. 모든 지표는
같은 날짜 집합에서 계산한다. 비용은 `run_pair`의 원가 단위 `cost`를 그날 거래 전
가치(`nav + cost`)로 나눈 비율로 바꾼다.

- 실현 위험: σ = std(r_t) × √252 (표본 표준편차, ddof=1). 미조정 전략 대비 차이 σ_adj − σ_base와 비율 σ_adj / σ_base
- 추적오차: TE = std(r_adj,t − r_bench,t) × √252. 미조정 전략의 TE도 함께 낸다(체결 시점 차이의 크기)
- 회전율: 체결일마다 ½ Σ_i |거래액_i| / 거래 전 가치. 연율 = 합 / 연수. 추가 회전율 = 조정 − 미조정
- 비용: 체결일 비용 / 거래 전 가치의 연율 합. 추가 비용 = 조정 − 미조정
- 연수 = 날짜 수 / 252. 수익률은 비용 차감 후(net)가 주 결과이고, 비용 전(gross)도 함께 낸다:
  gross_t = (nav_t + cost_t) / nav_{t−1} − 1
- 첫 체결일(현금에서 처음 매수하는 날)은 회전율·비용 합계에서 뺀다. 두 전략에 같은 영향이다.
- 비중 차이: 일별 ½ Σ_i |w_A,i − w_미조정,i|의 평균 (A안이 실제로 다르게 보유한 크기)
- 위험 차이 검정 (Engle & Colacito, 2006의 방식, Diebold & Mariano, 1995):
      d_t = r_A,t² − r_미조정,t²,   DM = d̄ / sqrt(Ω̂ / T),   p = 표준정규 양측
  Ω̂는 Newey–West(Bartlett) 장기분산, 시차 = h (리밸런싱 주기 동안 두 전략의 비중 차이가 유지됨).
  DM < 0이면 A안의 제곱 수익률(위험)이 작다. 비용 차감 후(net) 수익률로 한다.
  이벤트 구간은 이어지지 않은 날짜를 이어 붙여 계산한다(근사).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.evaluate.compare import newey_west_var

ANNUAL = 252


def _gross(nav: pd.Series, cost: pd.Series) -> pd.Series:
    return (nav + cost) / nav.shift(1) - 1


def prepare_daily(daily: pd.DataFrame) -> pd.DataFrame:
    """한 (모델, h, 비용 가정) 실행의 일별 행에 비용률·한쪽 회전율·gross 수익률을 붙인다."""
    frame = daily.sort_values("date").reset_index(drop=True).copy()
    for side in ("baseline", "adjusted"):
        pre_trade = frame[f"{side}_nav"] + frame[f"{side}_cost"]
        frame[f"{side}_cost_rate"] = frame[f"{side}_cost"] / pre_trade
        frame[f"{side}_turnover_one_side"] = frame[f"{side}_turnover"] / 2
        frame[f"{side}_gross_return"] = _gross(frame[f"{side}_nav"], frame[f"{side}_cost"])
        frame.loc[0, f"{side}_gross_return"] = frame.loc[0, f"{side}_return"]
    return frame


def risk_dm_test(adjusted: pd.Series, baseline: pd.Series, lag: int) -> dict:
    """d_t = r_A² − r_미조정²의 DM 검정 (모듈 docstring). 돌려주는 것: mean_diff, stat, p_value, n."""
    d = np.asarray(adjusted, dtype=float) ** 2 - np.asarray(baseline, dtype=float) ** 2
    omega = newey_west_var(d, lag)
    stat = d.mean() / math.sqrt(omega / len(d)) if omega > 0 else float("nan")
    p = math.erfc(abs(stat) / math.sqrt(2)) if np.isfinite(stat) else float("nan")
    return {"mean_diff": float(d.mean()), "stat": float(stat), "p_value": float(p), "n": len(d)}


def summarize(daily: pd.DataFrame, benchmark: pd.DataFrame, dates: pd.DatetimeIndex,
              *, first_trade_date: pd.Timestamp, horizon: int) -> dict:
    """주어진 날짜 집합의 지표. `daily`는 prepare_daily 결과다."""
    frame = daily.merge(benchmark[["date", "benchmark_return"]], on="date", how="left", validate="one_to_one")
    frame = frame[frame["date"].isin(dates)]
    if frame.empty:
        raise ValueError("지표를 계산할 날짜가 없습니다")
    if frame["benchmark_return"].isna().any():
        raise ValueError("기준 시계열 수익률이 없는 날짜가 있습니다")
    years = len(frame) / ANNUAL
    trade = frame[frame["date"].ne(first_trade_date)]
    out: dict = {"n_days": int(len(frame)), "years": years}
    for basis, suffix in (("net", "return"), ("gross", "gross_return")):
        base, adj = frame[f"baseline_{suffix}"], frame[f"adjusted_{suffix}"]
        sigma_base = base.std(ddof=1) * np.sqrt(ANNUAL)
        sigma_adj = adj.std(ddof=1) * np.sqrt(ANNUAL)
        out[f"{basis}_vol_baseline"] = sigma_base
        out[f"{basis}_vol_adjusted"] = sigma_adj
        out[f"{basis}_vol_diff"] = sigma_adj - sigma_base
        out[f"{basis}_vol_ratio"] = sigma_adj / sigma_base
        out[f"{basis}_te_adjusted"] = (adj - frame["benchmark_return"]).std(ddof=1) * np.sqrt(ANNUAL)
        out[f"{basis}_te_baseline"] = (base - frame["benchmark_return"]).std(ddof=1) * np.sqrt(ANNUAL)
        out[f"{basis}_te_adjusted_vs_baseline"] = (adj - base).std(ddof=1) * np.sqrt(ANNUAL)
    out["benchmark_vol"] = frame["benchmark_return"].std(ddof=1) * np.sqrt(ANNUAL)
    for side in ("baseline", "adjusted"):
        out[f"turnover_annual_{side}"] = trade[f"{side}_turnover_one_side"].sum() / years
        out[f"cost_annual_{side}"] = trade[f"{side}_cost_rate"].sum() / years
    out["turnover_annual_extra"] = out["turnover_annual_adjusted"] - out["turnover_annual_baseline"]
    out["cost_annual_extra"] = out["cost_annual_adjusted"] - out["cost_annual_baseline"]
    out["weight_gap_mean"] = frame["weight_gap"].mean()
    test = risk_dm_test(frame["adjusted_return"], frame["baseline_return"], lag=horizon)
    out.update({f"risk_dm_{k}": v for k, v in test.items() if k != "n"})
    return out


def event_dates(calendar: pd.DatetimeIndex, effective_dates, *, length: int = 22) -> pd.DatetimeIndex:
    """편입일(0일) ~ +length−1 영업일의 합집합. 기본 22 = RQ1 단기 충격 구간(편입일 ~ +21)."""
    positions = {date: i for i, date in enumerate(calendar)}
    selected: set[pd.Timestamp] = set()
    for date in effective_dates:
        date = pd.Timestamp(date)
        if date in positions:
            selected.update(calendar[positions[date]:positions[date] + length])
    return pd.DatetimeIndex(sorted(selected))
