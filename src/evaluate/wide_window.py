"""편입일 기준 ±250영업일 윈도우 견고성 확인 (CLAUDE.md 4.3, 이슈 #68).

5구간 대신 두 구간으로 같은 이중차분 민감도(CLAUDE.md 7.2)를 계산한다.
    기준 = 편입일 −250 ~ −1영업일, 비교(post) = 편입일 ~ +249영업일
    Sens_{e,m} = ln(L^E_post / L^E_기준) − ln(L^C_post / L^C_기준)

- 예측: 윈도우가 약 2년이라 윈도우 모델 하나로 예측할 수 없다. 테스트 연도마다 그해 모델의 예측을 이어 붙인 예측(stitched)을 쓴다.
- 구간 배정은 주 결과와 같다 (타깃 기간이 구간 안). 대조군은 그날의 구성종목 중 타깃 기간이 어떤 이벤트의 5구간 윈도우와도,
  ±250 윈도우와도 겹치지 않는 종목이다 (그러지 않으면 편입 종목이 +121일부터 자기 대조군에 든다).
- 이벤트: 편입 이벤트 중 첫 예측 시점이 테스트 기간 안이고 비교 구간이 as_of 안에 끝나는 것.
  같은 종목의 다른 이벤트(편입·편출) 적용일이 ±250 안에 있으면 뺀다.
- 조건: 기준·비교 구간 모두 공통 표본 예측 수가 가능한 수의 50% 이상 (비교 구간이 길어 주 결과의 "5개 이상" 대신).
"""
import numpy as np
import pandas as pd

from src.pipeline.windows import TEST_YEARS

from .event_sensitivity import aggregate, control_windows, event_losses, event_sens, target_phases, usage

HALF = 250
MIN_SHARE = 0.50


def wide_phases(phases, calendar, half=HALF):
    """이벤트마다 baseline·post 두 행. 열: event_id, ticker, event_type, direction, phase, start, end,
    complete(두 구간이 달력 안), baseline_overlaps_prev(같은 종목의 다른 이벤트 적용일이 ±half 안)."""
    ev = (phases[phases["phase"] == "short_shock"][["event_id", "ticker", "event_type", "direction", "start"]]
          .rename(columns={"start": "effective"}).reset_index(drop=True))
    i = calendar.get_indexer(ev["effective"])
    lo, hi = i - half, i + half - 1
    ev["complete"] = (i >= 0) & (lo >= 0) & (hi < len(calendar))
    clip = lambda k: calendar[np.clip(k, 0, len(calendar) - 1)]
    ev["w_start"], ev["w_end"] = clip(lo), clip(hi)
    pairs = ev[["event_id", "ticker", "w_start", "w_end"]].merge(
        ev[["event_id", "ticker", "effective"]], on="ticker", suffixes=("", "_other"))
    pairs = pairs[(pairs["event_id"] != pairs["event_id_other"]) & (pairs["effective"] >= pairs["w_start"])
                  & (pairs["effective"] <= pairs["w_end"])]
    ev["baseline_overlaps_prev"] = ev["event_id"].isin(pairs["event_id"])
    base = ev.assign(phase="baseline", start=ev["w_start"], end=clip(i - 1))
    post = ev.assign(phase="post", start=ev["effective"], end=ev["w_end"])
    out = pd.concat([base, post], ignore_index=True).sort_values(["event_id", "phase"], ignore_index=True)
    return out[["event_id", "ticker", "event_type", "direction", "effective", "phase", "start", "end", "complete",
                "baseline_overlaps_prev"]]


def wide_select(wide, calendar):
    """편입 이벤트와 제외 이유. 열: event_id, ticker, event_type, effective, window(첫 예측 시점의 연도), excluded."""
    b = wide[(wide["phase"] == "baseline") & (wide["direction"] == "편입")].reset_index(drop=True)
    first = calendar[np.maximum(calendar.get_indexer(b["start"]) - 1, 0)]
    test_start = calendar[calendar.year == TEST_YEARS[0]][0]
    excluded = np.select([~b["complete"], first < test_start], ["달력 밖 (as_of 이후 또는 시작 전)", "테스트 기간 전에 시작"], "")
    return b.assign(window=first.year, excluded=excluded)[["event_id", "ticker", "event_type", "effective", "window",
                                                          "excluded"]]


def wide_sensitivity(panel, members, phases, calendar, h, B=1000, seed=0):
    """(민감도 표: aggregate 열, 이벤트·구간별 사용 여부 표). panel은 이어 붙인 테스트 예측의 손실 패널."""
    wide = wide_phases(phases, calendar)
    events = wide_select(wide, calendar)
    shifted = target_phases(wide, calendar, h)
    cols = ["event_id", "ticker", "start", "end"]
    control = control_windows(pd.concat([phases[cols], wide[cols]], ignore_index=True), calendar, h)
    ls = event_losses(panel, members, control, shifted, events[events["excluded"] == ""])
    use = usage(shifted, events, ls, MIN_SHARE, 1)
    short = (use["phase"] == "post") & (use["reason"] == "") & (use["n"] < MIN_SHARE * use["n_max"])
    use.loc[short, "reason"] = "비교 구간 예측 비율 부족"
    es = event_sens(ls, use)
    return aggregate(es, events, B, seed), use
