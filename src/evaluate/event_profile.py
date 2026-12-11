"""연구 질문 1 세부 분석 2차: 음수 민감도의 원인, 편입일 기준 날짜별 흐름 (이슈 #74).

    python -m src.evaluate.event_profile --preds data/preds/wf --data-dir data/dev_wf \
        --final-dir data/eval/walk_forward_final --out data/eval/rq1_profile

테스트 결과를 본 뒤 추가한 사후 분석이다. 이미 저장된 테스트 예측과 주 결과(walk_forward --final 결과의 event_sens.csv)의
이벤트·구간 선택을 그대로 쓰고, 예측·모델·규칙은 바꾸지 않는다 (CLAUDE.md 4.1). 다시 계산한 (이벤트, 구간, 모델)별
예측 수·손실 합이 event_sens.csv와 다르면 멈춘다. 이벤트의 모델은 주 결과처럼 그 이벤트의 윈도우 모델 하나다.

기호: 예측 하나의 x = ln(σ² / σ̂²) (σ² = 실현 Yang–Zhang 분산, σ̂² = exp(pred_log_var)). x > 0 = 과소예측.
QLIKE = e^x − x − 1 이라 손실은 x의 평균(편향)과 흩어짐 모두에서 커진다. 대조군 값은 그날 대조군 종목 평균이다 (7.2).

결과(out, git 제외):
  bias.csv          h·구간·모델별, 주 결과 민감도에 쓰인 이벤트의 평균
                      xE, xE_base           편입 종목 x의 평균 (구간, 기준 구간)
                      d_xE [ci]             xE − xE_base
                      sdE, sdE_base, d_sdE [ci]   이벤트·구간 안 x의 표준편차와 그 변화
                      xC, xC_base, d_xC     대조군(그날 평균) x의 평균과 변화
  realized.csv      h·구간별 실현 변동성 수준 변화 (모델과 무관: 공통 표본이라 모든 모델의 행이 같다)
                      dlnvE = 평균 ln σ²(구간) − 평균 ln σ²(기준 구간), 편입 종목
                      dlnvC = 같은 날 대조군 평균 ln σ²의 변화,  rel = dlnvE − dlnvC [ci]
  profile.csv       h·모델·k별 (k = 예측 시점이 편입일로부터 몇 거래일인지, 타깃 기간은 k+1 ~ k+h)
                      n_events, loss_ratio = ln(편입 종목 평균 QLIKE / 같은 날 대조군 평균 QLIKE),
                      xE, xC (평균 편향), rel_lnv = 평균(ln σ²_E − ln σ²_C)
                    이벤트: 그 h의 주 결과에 들어간 이벤트. 예측: 윈도우 전체(기준 구간 시작 ~ 사후 구간 끝)에 타깃이 들어가는 것.
                    k마다 이벤트 수가 다르다 (공지~편입 길이가 이벤트마다 다름). 신뢰구간 없음, 서술용
  meta.json         입력, B, seed, 이벤트별 공지일의 k(공지 시점) 분포, git commit
신뢰구간: 편입일 단위 부트스트랩 95% (event_sensitivity.bootstrap_means, 주 결과와 같은 B·seed). 다중 비교 보정 없음.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline.__main__ import git_commit
from src.pipeline.windows import PHASE_ORDER, TEST_YEARS

from .event_sensitivity import bootstrap_means, control_windows, target_phases
from .losses import KEY, loss_panel
from .sensitivity import control_flag
from .walk_forward import load_window_preds, split_event_preds, test_targets, years

ROW = ["ticker", "origin_date", "model", "qlike", "x", "lnv"]


def prediction_panel(pred, targets):
    """loss_panel의 공통 표본에 x = ln(σ²/σ̂²)(seed 평균)와 lnv = ln σ²를 붙인다."""
    panel, _ = loss_panel(pred, targets)
    t = targets[~targets["embargo"] & (targets["yz_var"] > 0)][KEY + ["yz_var"]]
    p = pred.merge(t, on=KEY)
    p = p.assign(x=np.log(p["yz_var"]) - p["pred_log_var"], lnv=np.log(p["yz_var"]))
    g = p.groupby(KEY + ["model"], as_index=False).agg(x=("x", "mean"), lnv=("lnv", "first"))
    return panel.merge(g, on=KEY + ["model"], validate="one_to_one")


def event_rows(panel, members, control, ranges):
    """ranges(event_id, ticker, phase, start, end = 예측 시점 범위)에 드는 편입 종목 예측과 같은 날·같은 모델의 대조군 평균.
    열: event_id, phase, model, origin_date, qlike, x, lnv, qC, xC, lnvC. 대조군 판정은 event_losses와 같다."""
    keys = panel[["ticker", "origin_date"]].drop_duplicates().reset_index(drop=True)
    keys["ctrl"] = control_flag(keys, members, control).to_numpy()
    x = panel.merge(keys, on=["ticker", "origin_date"])
    ctrl = x[x["ctrl"]].groupby(["model", "origin_date"], as_index=False).agg(
        qC=("qlike", "mean"), xC=("x", "mean"), lnvC=("lnv", "mean"))
    e = ranges[["event_id", "ticker", "phase", "start", "end"]].merge(panel[ROW], on="ticker")
    e = e[(e["origin_date"] >= e["start"]) & (e["origin_date"] <= e["end"])].merge(ctrl, on=["model", "origin_date"])
    return e.drop(columns=["ticker", "start", "end"])


def whole_window(phases):
    """이벤트마다 기준 구간 시작 ~ 사후 구간 끝을 한 구간("whole")으로."""
    return (phases.groupby(["event_id", "ticker"], as_index=False).agg(start=("start", "min"), end=("end", "max"))
            .assign(phase="whole"))


def collect(preds, data_dir, es, h):
    """h의 주 결과 이벤트에 대해 (구간 행, 윈도우 전체 행). 각 이벤트는 자기 윈도우 모델의 예측만 쓴다."""
    phases = pd.read_parquet(data_dir / "event_phases.parquet")
    members = pd.read_parquet(data_dir / "members.parquet")
    calendar = pd.DatetimeIndex(np.sort(pd.read_parquet(data_dir / "features.parquet", columns=["date"])["date"].unique()))
    targets = test_targets(pd.read_parquet(data_dir / f"targets_h{h}.parquet"))
    control = control_windows(phases, calendar, h)
    g = es[es["horizon"] == h]
    pairs = pd.concat([g[["event_id", "phase"]], g[["event_id"]].assign(phase="baseline")]).drop_duplicates()
    shifted = target_phases(phases, calendar, h).merge(pairs, on=["event_id", "phase"])
    whole = target_phases(whole_window(phases), calendar, h)
    window = g.drop_duplicates("event_id").set_index("event_id")["window"]
    rows, prof = [], []
    for y, p in preds.items():
        ids = window.index[window == y]
        if len(ids) == 0:
            continue
        panel = prediction_panel(years(p[p["horizon"] == h], y, y + 1), targets)
        rows.append(event_rows(panel, members, control, shifted[shifted["event_id"].isin(ids)]))
        prof.append(event_rows(panel, members, control, whole[whole["event_id"].isin(ids)]))
    return pd.concat(rows, ignore_index=True), pd.concat(prof, ignore_index=True), calendar, phases


def check_against(rows, es, h, tol=1e-9):
    """다시 계산한 n·손실 합이 주 결과 event_sens.csv와 같은지 확인한다. 다르면 ValueError."""
    t = rows.groupby(["event_id", "phase", "model"], as_index=False).agg(
        n=("qlike", "size"), sum_E=("qlike", "sum"), sum_C=("qC", "sum"))
    ref = es[es["horizon"] == h]
    m = ref[["event_id", "phase", "model", "n", "sum_E", "sum_C"]].merge(t, on=["event_id", "phase", "model"],
                                                                           how="left", suffixes=("", "_new"))
    bad = (m["n_new"].isna() | (m["n"] != m["n_new"]) | ~np.isclose(m["sum_E"], m["sum_E_new"], rtol=tol, atol=0)
           | ~np.isclose(m["sum_C"], m["sum_C_new"], rtol=tol, atol=0))
    b = t[t["phase"] == "baseline"].drop(columns="phase")
    rb = ref[["event_id", "model", "n_base", "sum_E_base", "sum_C_base"]].drop_duplicates().merge(
        b, on=["event_id", "model"], how="left")
    bad_b = (rb["n"].isna() | (rb["n_base"] != rb["n"]) | ~np.isclose(rb["sum_E_base"], rb["sum_E"], rtol=tol, atol=0)
             | ~np.isclose(rb["sum_C_base"], rb["sum_C"], rtol=tol, atol=0))
    if bad.any() or bad_b.any():
        raise ValueError(f"h={h}: 주 결과와 다른 (이벤트, 구간, 모델) {int(bad.sum())}개, 기준 구간 {int(bad_b.sum())}개")
    return len(m) + len(rb)


def per_event(rows):
    """(이벤트, 구간, 모델)별 평균. 기준 구간 값은 _base 열로 붙인다."""
    t = rows.groupby(["event_id", "phase", "model"], as_index=False).agg(
        xE=("x", "mean"), sdE=("x", "std"), xC=("xC", "mean"), lnvE=("lnv", "mean"), lnvC=("lnvC", "mean"))
    base = t[t["phase"] == "baseline"].drop(columns="phase")
    return t[t["phase"] != "baseline"].merge(base, on=["event_id", "model"], suffixes=("", "_base"))


def _ci(values, clusters, B, seed):
    M = bootstrap_means(values, clusters, B, seed)
    if M is None:
        n = values.shape[1]
        return np.full(n, np.nan), np.full(n, np.nan)
    return np.percentile(M, 2.5, axis=0), np.percentile(M, 97.5, axis=0)


def _ordered(h, phases):
    return [(h, p) for p in PHASE_ORDER[1:] if p in set(phases)]


def bias_table(pe, eff, h, B=1000, seed=0):
    """h·구간·모델별 편향·흩어짐의 이벤트 평균과 기준 구간 대비 변화(신뢰구간)."""
    pe = pe.assign(d_xE=pe["xE"] - pe["xE_base"], d_sdE=pe["sdE"] - pe["sdE_base"], d_xC=pe["xC"] - pe["xC_base"])
    rows = []
    for _, phase in _ordered(h, pe["phase"]):
        g = pe[pe["phase"] == phase]
        out = {}
        for c in ("d_xE", "d_sdE"):
            v = g.pivot(index="event_id", columns="model", values=c).sort_index()
            out[c] = dict(zip(v.columns, zip(*_ci(v.to_numpy(), eff.loc[v.index].to_numpy(), B, seed))))
        means = g.groupby("model")[["xE", "xE_base", "d_xE", "sdE", "sdE_base", "d_sdE", "xC", "xC_base", "d_xC"]].mean()
        for m, r in means.iterrows():
            rows.append({"horizon": h, "phase": phase, "model": m, "n_events": g["event_id"].nunique(), **r.to_dict(),
                         "d_xE_low": out["d_xE"][m][0], "d_xE_high": out["d_xE"][m][1],
                         "d_sdE_low": out["d_sdE"][m][0], "d_sdE_high": out["d_sdE"][m][1]})
    return pd.DataFrame(rows)


def realized_table(pe, eff, h, B=1000, seed=0):
    """h·구간별 실현 변동성 수준 변화. 모든 모델의 값이 같아야 한다(공통 표본)."""
    spread = pe.groupby(["event_id", "phase"])[["lnvE", "lnvE_base", "lnvC", "lnvC_base"]].agg(np.ptp).to_numpy().max()
    if spread > 1e-9:
        raise ValueError(f"모델마다 실현 변동성 행이 다릅니다 (최대 차이 {spread})")
    one = pe[pe["model"] == pe["model"].iloc[0]]
    one = one.assign(dlnvE=one["lnvE"] - one["lnvE_base"], dlnvC=one["lnvC"] - one["lnvC_base"])
    one = one.assign(rel=one["dlnvE"] - one["dlnvC"])
    rows = []
    for _, phase in _ordered(h, one["phase"]):
        g = one[one["phase"] == phase].sort_values("event_id")
        lo, hi = _ci(g[["rel"]].to_numpy(), eff.loc[g["event_id"]].to_numpy(), B, seed)
        rows.append({"horizon": h, "phase": phase, "n_events": len(g), "dlnvE": g["dlnvE"].mean(),
                     "dlnvC": g["dlnvC"].mean(), "rel": g["rel"].mean(), "rel_low": lo[0], "rel_high": hi[0]})
    return pd.DataFrame(rows)


def profile_table(prof, eff, calendar, h):
    """k(예측 시점 − 편입일, 거래일)·모델별 평균. loss_ratio = ln(평균 QLIKE_E / 평균 QLIKE_C)."""
    k = (calendar.get_indexer(pd.DatetimeIndex(prof["origin_date"]))
         - calendar.get_indexer(pd.DatetimeIndex(prof["event_id"].map(eff))))
    p = prof.assign(k=k, rel_lnv=prof["lnv"] - prof["lnvC"])
    t = p.groupby(["model", "k"], as_index=False).agg(
        n_events=("event_id", "nunique"), qE=("qlike", "mean"), qC=("qC", "mean"), xE=("x", "mean"), xC=("xC", "mean"),
        rel_lnv=("rel_lnv", "mean"))
    t["loss_ratio"] = np.log(t["qE"] / t["qC"])
    return t.assign(horizon=h)[["horizon", "model", "k", "n_events", "loss_ratio", "qE", "qC", "xE", "xC", "rel_lnv"]]


def announce_offsets(phases, eff, calendar):
    """이벤트별 공지일의 k (공지~편입 구간 시작 − 편입일, 거래일)."""
    a = phases[(phases["phase"] == "announce_to_effective") & phases["event_id"].isin(eff.index)].set_index("event_id")["start"]
    return pd.Series(calendar.get_indexer(pd.DatetimeIndex(a))
                     - calendar.get_indexer(pd.DatetimeIndex(eff.loc[a.index])), index=a.index)


def run(preds_dir, data_dir, final_dir, out_dir, B=1000, seed=0):
    data_dir, final_dir, out_dir = Path(data_dir), Path(final_dir), Path(out_dir)
    src = json.loads((final_dir / "meta.json").read_text(encoding="utf-8"))
    if src.get("split") != "walk_forward_test":
        raise ValueError(f"walk_forward 테스트 결과 폴더가 아닙니다: {final_dir}")
    es = pd.read_csv(final_dir / "event_sens.csv", parse_dates=["effective"])
    eff = es.drop_duplicates("event_id").set_index("event_id")["effective"]
    preds, _ = split_event_preds(load_window_preds(preds_dir))
    bias, real, prof, checked, offsets = [], [], [], {}, {}
    for h in sorted(es["horizon"].unique()):
        rows, whole, calendar, phases = collect(preds, data_dir, es, int(h))
        checked[int(h)] = check_against(rows, es, h)
        pe = per_event(rows)
        bias.append(bias_table(pe, eff, int(h), B, seed))
        real.append(realized_table(pe, eff, int(h), B, seed))
        prof.append(profile_table(whole, eff, calendar, int(h)))
        o = announce_offsets(phases, eff.loc[es.loc[es["horizon"] == h, "event_id"].unique()], calendar)
        offsets[int(h)] = {"n": int(len(o)), "median": float(o.median()), "min": int(o.min()), "max": int(o.max())}
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(bias, ignore_index=True).to_csv(out_dir / "bias.csv", index=False)
    pd.concat(real, ignore_index=True).to_csv(out_dir / "realized.csv", index=False)
    pd.concat(prof, ignore_index=True).to_csv(out_dir / "profile.csv", index=False)
    meta = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": git_commit(),
            "preds": str(preds_dir), "data_dir": str(data_dir), "final_dir": str(final_dir),
            "final_git_commit": src.get("git_commit"), "final_reportable": src.get("reportable"),
            "test_years": list(TEST_YEARS), "B": B, "seed": seed, "checked_rows_vs_event_sens": checked,
            "announce_k": offsets, "post_hoc": True,
            "note": "테스트 결과를 본 뒤 추가한 사후 분석. 주 결과의 이벤트·구간·모델 예측을 다시 집계, 다중 비교 보정 없음"}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_dir


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.evaluate.event_profile")
    ap.add_argument("--preds", default="data/preds/wf", help="w{테스트 연도}/ 예측 폴더 (walk_forward와 같은 것)")
    ap.add_argument("--data-dir", default="data/dev_wf", help="src.pipeline prepare 결과 폴더")
    ap.add_argument("--final-dir", default="data/eval/walk_forward_final", help="walk_forward --final 결과 폴더")
    ap.add_argument("--out", default="data/eval/rq1_profile")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    print(run(a.preds, a.data_dir, a.final_dir, a.out, a.B, a.seed))


if __name__ == "__main__":
    main()
