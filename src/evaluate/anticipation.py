"""기대 수급 구간 경계(공지일 −60영업일) 확인 (CLAUDE.md 4.3 [미확인], 이슈 #68).

    python -m src.evaluate.anticipation --data-dir data/dev --out data/eval/anticipation

테스트 기간을 보지 않도록 cutoff(기본 2020-01-01) 전에 끝나는 이벤트만 쓴다. 모델·예측은 쓰지 않는다.

비정상 회전율 (공지일 기준 상대 영업일 d, 종목 i):
    AT_{i,d} = (x_{i,d} − x̄_{i,추정}) − (m_d − m̄_추정)
    x = log_turnover (거래량 / 상장주식수의 로그, 주식수 시차 보정 포함, CLAUDE.md 5.4), m_d = 그날 구성종목 x의 중앙값
    추정 구간 = 공지일 −250 ~ −121영업일 (5구간의 기준 구간보다 앞)
0보다 크면 시장 대비 회전율이 평소보다 높다. −60보다 앞에서 이미 높으면 경계를 앞당길 근거가 된다.
경계를 바꿀지는 결과를 보고 팀이 정한다 (이 모듈은 아무것도 바꾸지 않는다).

결과(out, git 제외):
  daily.csv  그룹 × 상대일(−120 ~ +19): 이벤트 수, 평균 AT
  bins.csv   그룹 × 10영업일 묶음: 평균 AT와 공지일 단위 부트스트랩 95% 신뢰구간 (모든 묶음이 관측된 이벤트만)
  meta.json  설정·건수·git commit
그룹: 정기변경 편입(주), 모든 편입, 편출
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline.__main__ import git_commit

from .event_sensitivity import bootstrap_ci

REPO = Path(__file__).resolve().parents[2]
EST = (-250, -121)
DAYS = (-120, 19)
BIN = 10
GROUPS = {"regular_inclusion": ("편입", "정기변경"), "all_inclusion": ("편입", None), "exclusion": ("편출", None)}


def announce_index(phases, calendar):
    """이벤트별 공지일의 달력 위치 (기대 수급 구간 시작 + 60). 열: event_id, ticker, direction, event_type, a."""
    ant = phases[phases["phase"] == "anticipation"][["event_id", "ticker", "direction", "event_type", "start"]]
    return ant.assign(a=calendar.get_indexer(ant["start"]) + 60).drop(columns="start").reset_index(drop=True)


def abnormal_turnover(features, events, calendar, cutoff):
    """이벤트 × 상대일 AT 표 (행: event_id, 열: 상대일 DAYS). cutoff 전에 다 들어가는 이벤트만. 결측·−inf는 NaN."""
    x = features.pivot(index="date", columns="ticker", values="log_turnover").reindex(calendar)
    x = x.where(np.isfinite(x))
    mem = features.pivot(index="date", columns="ticker", values="is_member").reindex(calendar).fillna(False).astype(bool)
    m = x.where(mem).median(axis=1).to_numpy()
    last = calendar.searchsorted(pd.Timestamp(cutoff)) - 1
    rows = {}
    for e in events.itertuples():
        lo, hi = e.a + EST[0], e.a + DAYS[1]
        if lo < 0 or hi > last or e.ticker not in x.columns:
            continue
        xi = x[e.ticker].to_numpy()
        est = slice(e.a + EST[0], e.a + EST[1] + 1)
        if np.isnan(xi[est]).mean() > 0.5:
            continue
        d = slice(e.a + DAYS[0], e.a + DAYS[1] + 1)
        rows[e.event_id] = (xi[d] - np.nanmean(xi[est])) - (m[d] - np.nanmean(m[est]))
    return pd.DataFrame.from_dict(rows, orient="index", columns=range(DAYS[0], DAYS[1] + 1))


def summarize(at, clusters, B=1000, seed=0):
    """(일별 표, 10일 묶음 표). clusters: event_id → 공지일 (부트스트랩 단위)."""
    daily = pd.DataFrame({"rel_day": at.columns, "n_events": at.notna().sum().to_numpy(), "mean": at.mean().to_numpy()})
    edges = list(range(DAYS[0], DAYS[1] + 1, BIN))
    bins = pd.DataFrame({f"{s}..{min(s + BIN - 1, DAYS[1])}": at.loc[:, s:min(s + BIN - 1, DAYS[1])].mean(axis=1)
                         for s in edges}).dropna()
    if len(bins) >= 2:
        lo, hi = bootstrap_ci(bins.to_numpy(), clusters.loc[bins.index].to_numpy(), B, seed)
    else:
        lo = hi = np.full(bins.shape[1], np.nan)
    tb = pd.DataFrame({"bin": bins.columns, "start": edges, "n_events": len(bins),
                       "n_announce_dates": clusters.loc[bins.index].nunique(), "mean": bins.mean().to_numpy(),
                       "ci_low": lo, "ci_high": hi})
    return daily, tb


def run(data_dir, out_dir, cutoff="2020-01-01", B=1000, seed=0):
    phases = pd.read_parquet(data_dir / "event_phases.parquet")
    features = pd.read_parquet(data_dir / "features.parquet", columns=["ticker", "date", "log_turnover", "is_member"])
    calendar = pd.DatetimeIndex(np.sort(features["date"].unique()))
    ev = announce_index(phases, calendar)
    ann = pd.Series(calendar[ev["a"].clip(0, len(calendar) - 1)], index=ev["event_id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    daily, bins, counts = [], [], {}
    for name, (direction, etype) in GROUPS.items():
        g = ev[(ev["direction"] == direction) & ((ev["event_type"] == etype) if etype else True)]
        at = abnormal_turnover(features, g, calendar, cutoff)
        d, b = summarize(at, ann, B, seed)
        daily.append(d.assign(group=name))
        bins.append(b.assign(group=name))
        counts[name] = {"events": len(g), "used": len(at), "announce_dates": int(ann.loc[at.index].nunique())}
    daily = pd.concat(daily, ignore_index=True)
    bins = pd.concat(bins, ignore_index=True)
    daily[["group"] + [c for c in daily if c != "group"]].to_csv(out_dir / "daily.csv", index=False)
    bins[["group"] + [c for c in bins if c != "group"]].to_csv(out_dir / "bins.csv", index=False)
    meta = {"created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "git_commit": git_commit(),
            "data_dir": str(data_dir), "cutoff": cutoff, "estimation": EST, "days": DAYS, "bin": BIN, "B": B,
            "seed": seed, "measure": "log_turnover minus own estimation mean, minus member-median change",
            "counts": counts, "versions": {"python": sys.version.split()[0], "pandas": pd.__version__}}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return bins, counts


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.evaluate.anticipation")
    ap.add_argument("--data-dir", default="data/dev")
    ap.add_argument("--out", default="data/eval/anticipation")
    ap.add_argument("--cutoff", default="2020-01-01", help="이 날짜 전에 끝나는 이벤트만 쓴다 (테스트 기간을 보지 않음)")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if pd.Timestamp(args.cutoff) > pd.Timestamp("2020-01-01"):
        sys.exit("cutoff가 테스트 기간(2020~)을 넘습니다 (CLAUDE.md 4.1).")
    bins, counts = run(REPO / args.data_dir, REPO / args.out, args.cutoff, args.B, args.seed)
    print(counts)
    print(bins.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
