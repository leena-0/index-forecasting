"""공매도 제도 구간별 결과 분해 (CLAUDE.md 4.2, 이슈 #64).

공매도 데이터는 쓰지 않는다. 테스트 결과를 configs/short_sale.yaml의 날짜 구간으로 나눠 보고할 뿐이며,
구간 사이의 차이를 제도의 효과로 해석하지 않는다 (같은 기간의 시장 상황이 함께 바뀐다).

- 손실: 타깃 기간 t+1 ~ t+h가 한 구간 안에 완전히 들어가는 예측만 그 구간에 넣는다 (3장 구간 배정과 같은 규칙).
  경계에 걸친 예측은 구간별 표에서 빼고 수를 기록한다. 전체 결과(summary.csv)에는 그대로 들어간다.
- 편입 민감도: 주 결과의 이벤트별 값(event_sens)을 편입(편출)일이 속한 구간으로 나눠 aggregate한다.
  이벤트 윈도우(약 250영업일)는 경계를 넘을 수 있다. 편입일 기준으로만 나눈다.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .event_sensitivity import aggregate

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PATH = REPO / "configs" / "short_sale.yaml"


def load_regimes(path=DEFAULT_PATH):
    """구간 표: name, rule, start (첫 구간의 start는 NaT). start가 오름차순이어야 한다."""
    rows = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["regimes"]
    t = pd.DataFrame([{"name": r["name"], "rule": r["rule"], "start": pd.Timestamp(r["start"]) if r.get("start") else pd.NaT}
                      for r in rows])
    if not (t["start"].iloc[0] is pd.NaT and t["start"].iloc[1:].notna().all()
            and t["start"].iloc[1:].is_monotonic_increasing and t["start"].iloc[1:].is_unique and t["name"].is_unique):
        raise ValueError(f"구간 설정이 잘못됐습니다 (첫 구간만 start 없음, 나머지는 오름차순): {path}")
    return t


def regime_of(dates, regimes):
    """날짜마다 속한 구간 이름 (start <= 날짜인 마지막 구간)."""
    starts = regimes["start"].iloc[1:].to_numpy(dtype="datetime64[ns]")
    idx = np.searchsorted(starts, pd.DatetimeIndex(dates).to_numpy(dtype="datetime64[ns]"), side="right")
    return regimes["name"].to_numpy()[idx]


def target_regime(origin_dates, calendar, h, regimes):
    """예측 시점마다 타깃 기간 t+1 ~ t+h가 들어가는 구간 이름. 경계에 걸치거나 달력 밖이면 ""."""
    i = calendar.get_indexer(pd.DatetimeIndex(origin_dates))
    ok = (i >= 0) & (i + h < len(calendar))
    first = regime_of(calendar[np.where(ok, i + 1, 0)], regimes)
    last = regime_of(calendar[np.where(ok, i + h, 0)], regimes)
    return np.where(ok & (first == last), first, "")


def summary_by_regime(panel, calendar, regimes):
    """구간·예측 기간·모델별 평균 손실과 경계에 걸쳐 뺀 행 수.
    돌려주는 것: (표[regime, rule, start, horizon, model, n, qlike, mse], {h: 뺀 (종목, 시점) 수})"""
    parts, dropped = [], {}
    for h, g in panel.groupby("horizon"):
        r = target_regime(g["origin_date"], calendar, int(h), regimes)
        dropped[int(h)] = int((r == "").sum() / g["model"].nunique())
        parts.append(g.assign(regime=r)[r != ""])
    p = pd.concat(parts, ignore_index=True)
    t = (p.groupby(["regime", "horizon", "model"], as_index=False)
          .agg(n=("qlike", "size"), qlike=("qlike", "mean"), mse=("mse", "mean")))
    t = t.merge(regimes.rename(columns={"name": "regime"}), on="regime")
    t["order"] = t["regime"].map({n: k for k, n in enumerate(regimes["name"])})
    t = t.sort_values(["order", "horizon", "model"], ignore_index=True)
    return t[["regime", "rule", "start", "horizon", "model", "n", "qlike", "mse"]], dropped


def sensitivity_by_regime(es, events, regimes, B=1000, seed=0):
    """주 결과의 이벤트별 민감도(es)를 편입일이 속한 구간별로 aggregate한 표 (열은 aggregate + regime, rule)."""
    eff = events.set_index("event_id")["effective"]
    names = pd.Series(regime_of(eff.to_numpy(), regimes), index=eff.index)
    rows = []
    for _, r in regimes.iterrows():
        ids = names.index[names == r["name"]]
        g = es[es["event_id"].isin(ids)]
        if not g.empty:
            rows.append(aggregate(g, events, B, seed).assign(regime=r["name"], rule=r["rule"]))
    if not rows:
        return pd.DataFrame(columns=["regime", "rule"])
    t = pd.concat(rows, ignore_index=True)
    return t[["regime", "rule"] + [c for c in t.columns if c not in ("regime", "rule")]]
