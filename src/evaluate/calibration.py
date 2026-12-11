"""연구 질문 1 사후 분석 4차: 보정·편향(전체 테스트)과 변동성 수준별 성능 (이슈 #78).

    python -m src.evaluate.calibration --preds data/preds/wf --data-dir data/dev_wf \
        --final-dir data/eval/walk_forward_final --out data/eval/rq1_calibration

테스트 결과를 본 뒤 추가한 사후 분석이다. 이어 붙인 테스트 예측(주 결과 2절과 같은 공통 표본)을 다시 집계하고,
모델별 행 수·평균 QLIKE가 주 결과 summary.csv와 다르면 멈춘다. 예측·모델·보정 규칙은 바꾸지 않는다 (CLAUDE.md 4.1).

기호: 예측 하나의 r = σ²/σ̂² (σ² = 실현 Yang–Zhang 분산, σ̂² = exp(pred_log_var)), x = ln r.
  QLIKE = r − ln r − 1.  행 평균을 bar로 쓰면
  QLIKE_bar = [r_bar − 1 − ln r_bar] + [ln r_bar − x_bar]  (두 항 모두 ≥ 0, 정확한 분해)
    level = r_bar − 1 − ln r_bar  수준 편향: 모든 예측에 같은 상수 c를 곱해 없앨 수 있는 부분 (최적 c = r_bar)
    disp  = ln r_bar − x_bar      흩어짐: 상수로 없앨 수 없는 부분 (= 최적 상수로 고친 뒤의 QLIKE)
  r_bar = 1이면 QLIKE 기준으로 수준이 맞는다. 평균 분산을 맞춘 예측도 x_bar < 0이다 (Jensen: x_bar ≤ ln r_bar).
  Mincer–Zarnowitz (로그): ln σ² = a + b ln σ̂² + e (모든 행 OLS). b < 1이면 예측의 오르내림이 실제보다 크다.

변동성 상태 (예측 시점 t에 알 수 있는 값, features.parquet의 yz_22 = 구간 t−21 ~ t의 Yang–Zhang 분산):
  market  그날 구성종목(members) yz_22의 중앙값으로 테스트 날짜를 5분위 (분위마다 날짜 수가 같음)
  stock   그날 평가된 종목 안에서 종목 자신의 yz_22 순위 5분위 (yz_22가 없는 행은 이 표에서 빠짐)
  분위 경계는 테스트 기간 전체의 분포로 정한다 (실시간 규칙이 아니라 서술용).

신뢰구간: 날짜 단위 원형 블록 부트스트랩 (블록 BLOCK거래일, compare.block_bootstrap_index). 날짜마다 합계를 낸 뒤
  뽑힌 날짜의 합계로 모든 지표를 다시 계산한다(행 평균 = 합계 비). 다중 비교 보정 없음.

결과(out, git 제외):
  calibration.csv        h·모델별 n, qlike, r_bar, x_bar, sd_x, level, disp, mz_a, mz_b, mz_r2와 신뢰구간(_low, _high)
  calibration_vs_ref.csv h·모델별 REF(HAR)와의 차이 d_qlike, d_level, d_disp (모델 − HAR, 음수 = 그 모델이 작음)와 신뢰구간
  vol_levels.csv         h·state·bin·모델별 n, n_dates, 상태값(yz_22의 연율 변동성 %: state_med 중앙값, state_lo·state_hi 최소·최대.
                         stock은 날짜 안 순위라 분위끼리 범위가 겹친다), qlike, rank,
                         rel_ref = 1 − qlike/qlike_HAR, d_ref [ci], r_bar, x_bar
  meta.json              입력, 주 결과 대조, B, seed, BLOCK, 빠진 행 수, git commit
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline.__main__ import git_commit
from src.pipeline.windows import TEST_YEARS

from .compare import block_bootstrap_index
from .event_profile import prediction_panel
from .walk_forward import load_window_preds, split_event_preds, test_targets, years

BLOCK = 22
REF = "HAR"
NBIN = 5
SUMS = ["n", "q", "r", "x", "xx", "p", "v", "pp", "pv", "vv"]  # p = ln σ̂², v = ln σ²
STATS = ["qlike", "r_bar", "x_bar", "sd_x", "level", "disp", "mz_a", "mz_b", "mz_r2"]


def stitched_panel(preds, targets, h):
    """테스트 연도마다 그 윈도우 모델의 예측을 이어 붙인 공통 표본 + x, lnv, lpred(= ln σ̂²), r."""
    panel = prediction_panel(pd.concat([years(p[p["horizon"] == h], y) for y, p in preds.items()]), targets)
    if (panel["n_seeds"] != 1).any():
        raise ValueError("seed가 여러 개인 모델은 r = exp(x)로 QLIKE를 다시 만들 수 없습니다")
    return panel.assign(lpred=panel["lnv"] - panel["x"], r=np.exp(panel["x"]))


def add_states(panel, features, members):
    """market_bin(날짜), stock_bin(날짜 안 종목 순위)과 상태값(market_v, stock_v = yz_22)을 붙인다."""
    f = features[["ticker", "date", "yz_22"]].rename(columns={"date": "origin_date"})
    m = members.rename(columns={"date": "origin_date"}).merge(f, on=["ticker", "origin_date"])
    mk = m.groupby("origin_date")["yz_22"].median().rename("market_v")
    days = pd.Series(panel["origin_date"].unique())
    mk = mk.reindex(days).dropna()
    mbin = pd.qcut(mk.rank(method="first"), NBIN, labels=False) + 1
    keys = panel[["ticker", "origin_date"]].drop_duplicates().merge(f, on=["ticker", "origin_date"], how="left")
    keys = keys.rename(columns={"yz_22": "stock_v"})
    pct = keys.groupby("origin_date")["stock_v"].rank(method="first", pct=True)
    keys["stock_bin"] = np.ceil(pct * NBIN).clip(1, NBIN)
    out = panel.merge(keys, on=["ticker", "origin_date"], how="left")
    out["market_v"] = out["origin_date"].map(mk)
    out["market_bin"] = out["origin_date"].map(mbin)
    return out


def date_sums(panel, group=None):
    """(날짜, 그룹, 모델)별 합계 배열 (T × G × M × len(SUMS))와 축 이름."""
    g = panel.assign(_g=0 if group is None else panel[group]).dropna(subset=["_g"])
    g = g.assign(xx=g["x"] ** 2, pp=g["lpred"] ** 2, pv=g["lpred"] * g["lnv"], vv=g["lnv"] ** 2)
    s = g.groupby(["origin_date", "_g", "model"]).agg(
        n=("x", "size"), q=("qlike", "sum"), r=("r", "sum"), x=("x", "sum"), xx=("xx", "sum"), p=("lpred", "sum"),
        v=("lnv", "sum"), pp=("pp", "sum"), pv=("pv", "sum"), vv=("vv", "sum"))
    dates, groups, models = (sorted(s.index.get_level_values(i).unique()) for i in range(3))
    full = pd.MultiIndex.from_product([dates, groups, models])
    a = s.reindex(full, fill_value=0.0).to_numpy(dtype=float).reshape(len(dates), len(groups), len(models), len(SUMS))
    return a, dates, groups, models


def stats(tot):
    """합계(… × len(SUMS)) → 지표(… × len(STATS))."""
    k = {c: tot[..., i] for i, c in enumerate(SUMS)}
    with np.errstate(divide="ignore", invalid="ignore"):
        n = k["n"]
        q, rb, xb = k["q"] / n, k["r"] / n, k["x"] / n
        sd = np.sqrt(np.maximum(k["xx"] / n - xb ** 2, 0) * n / (n - 1))
        level = rb - 1 - np.log(rb)
        disp = np.log(rb) - xb
        mp, mv = k["p"] / n, k["v"] / n
        vp, vv, cpv = k["pp"] / n - mp ** 2, k["vv"] / n - mv ** 2, k["pv"] / n - mp * mv
        b = cpv / vp
        a = mv - b * mp
        r2 = cpv ** 2 / (vp * vv)
    return np.stack([q, rb, xb, sd, level, disp, a, b, r2], axis=-1)


def boot_weights(T, B, seed, block=BLOCK):
    """날짜별 추출 횟수 (B × T)."""
    idx = block_bootstrap_index(T, block, B, np.random.default_rng(seed))
    return np.stack([np.bincount(i, minlength=T) for i in idx]).astype(float)


def _ci(rep, axis=0):
    return np.nanpercentile(rep, 2.5, axis=axis), np.nanpercentile(rep, 97.5, axis=axis)


def calibration_tables(a, models, W, h):
    """전체 테스트의 보정 표와 HAR 대비 차이 표."""
    point = stats(a.sum(axis=0))[0]                       # M × S
    rep = stats(np.einsum("bt,tgms->bgms", W, a))[:, 0]   # B × M × S
    lo, hi = _ci(rep)
    t = pd.DataFrame(point, columns=STATS).assign(horizon=h, model=models, n=a.sum(axis=0)[0, :, 0].astype(int))
    for j, c in enumerate(STATS):
        t[c + "_low"], t[c + "_high"] = lo[:, j], hi[:, j]
    ref = models.index(REF)
    cols = [STATS.index(c) for c in ("qlike", "level", "disp")]
    d, drep = point[:, cols] - point[ref, cols], rep[:, :, cols] - rep[:, ref:ref + 1, cols]
    dlo, dhi = _ci(drep)
    v = pd.DataFrame({"horizon": h, "model": models})
    for k, c in enumerate(("qlike", "level", "disp")):
        v["d_" + c], v[f"d_{c}_low"], v[f"d_{c}_high"] = d[:, k], dlo[:, k], dhi[:, k]
    first = ["horizon", "model", "n"]
    return t[first + [c for c in t.columns if c not in first]], v[v["model"] != REF].reset_index(drop=True)


def level_table(panel, state, models, W_all, dates_all, h):
    """state(market|stock) 분위별 모델 손실·순위·HAR 대비 차이·보정."""
    col, vcol = f"{state}_bin", f"{state}_v"
    a, dates, groups, ms = date_sums(panel, col)
    if ms != models:
        raise ValueError("모델 순서가 다릅니다")
    pos = dates_all.get_indexer(pd.DatetimeIndex(dates))
    if (pos < 0).any():
        raise ValueError("부트스트랩 날짜 축에 없는 날짜")
    W = W_all[:, pos]
    point = stats(a.sum(axis=0))                          # G × M × S
    rep = stats(np.einsum("bt,tgms->bgms", W, a))         # B × G × M × S
    qi, ref = STATS.index("qlike"), models.index(REF)
    d, drep = point[..., qi] - point[:, ref:ref + 1, qi], rep[..., qi] - rep[:, :, ref:ref + 1, qi]
    dlo, dhi = _ci(drep)
    rng = panel.dropna(subset=[col]).drop_duplicates(["ticker", "origin_date"]).groupby(col)[vcol].agg(["min", "median", "max"])
    nd = panel.dropna(subset=[col]).groupby(col)["origin_date"].nunique()
    rows = []
    for gi, g in enumerate(groups):
        order = np.argsort(np.argsort(point[gi, :, qi])) + 1
        for mi, m in enumerate(models):
            rows.append({"horizon": h, "state": state, "bin": int(g), "model": m,
                         "n": int(a[:, gi, mi, 0].sum()), "n_dates": int(nd[g]),
                         "state_med": float(np.sqrt(rng.loc[g, "median"] * 252) * 100),
                         "state_lo": float(np.sqrt(rng.loc[g, "min"] * 252) * 100),
                         "state_hi": float(np.sqrt(rng.loc[g, "max"] * 252) * 100),
                         "qlike": point[gi, mi, qi], "rank": int(order[mi]),
                         "rel_ref": 1 - point[gi, mi, qi] / point[gi, ref, qi],
                         "d_ref": d[gi, mi], "d_ref_low": dlo[gi, mi], "d_ref_high": dhi[gi, mi],
                         "r_bar": point[gi, mi, STATS.index("r_bar")], "x_bar": point[gi, mi, STATS.index("x_bar")]})
    return pd.DataFrame(rows)


def check_summary(cal, final_dir, tol=1e-9):
    """모델별 n·평균 QLIKE가 주 결과 summary.csv와 같은지. 다르면 ValueError."""
    s = pd.read_csv(final_dir / "summary.csv")
    m = s.merge(cal[["horizon", "model", "n", "qlike"]], on=["horizon", "model"], suffixes=("", "_new"), how="outer")
    if m.isna().any().any() or (m["n"] != m["n_new"]).any() or not np.allclose(m["qlike"], m["qlike_new"], rtol=tol, atol=0):
        raise ValueError("주 결과 summary.csv와 다릅니다 (공통 표본이 바뀌었을 수 있음)")
    return len(m)


def run(preds_dir, data_dir, final_dir, out_dir, B=1000, seed=0):
    data_dir, final_dir, out_dir = Path(data_dir), Path(final_dir), Path(out_dir)
    src = json.loads((final_dir / "meta.json").read_text(encoding="utf-8"))
    if src.get("split") != "walk_forward_test":
        raise ValueError(f"walk_forward 테스트 결과 폴더가 아닙니다: {final_dir}")
    preds, _ = split_event_preds(load_window_preds(preds_dir))
    features = pd.read_parquet(data_dir / "features.parquet", columns=["ticker", "date", "yz_22"])
    members = pd.read_parquet(data_dir / "members.parquet")[["date", "ticker"]]
    cal, vs, lev, dropped = [], [], [], {}
    for h in sorted(preds[TEST_YEARS[0]]["horizon"].unique()):
        targets = test_targets(pd.read_parquet(data_dir / f"targets_h{h}.parquet"))
        panel = add_states(stitched_panel(preds, targets, int(h)), features, members)
        if not np.allclose(panel["r"] - panel["x"] - 1, panel["qlike"], rtol=1e-9, atol=1e-12):
            raise ValueError("QLIKE ≠ r − ln r − 1")
        a, dates, _, models = date_sums(panel)
        W = boot_weights(len(dates), B, seed)
        c, v = calibration_tables(a, models, W, int(h))
        cal.append(c); vs.append(v)
        for state in ("market", "stock"):
            lev.append(level_table(panel, state, models, W, pd.DatetimeIndex(dates), int(h)))
        dropped[int(h)] = {"stock_bin_missing_rows": int(panel["stock_bin"].isna().sum()),
                           "market_bin_missing_rows": int(panel["market_bin"].isna().sum())}
    cal = pd.concat(cal, ignore_index=True)
    checked = check_summary(cal, final_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cal.to_csv(out_dir / "calibration.csv", index=False)
    pd.concat(vs, ignore_index=True).to_csv(out_dir / "calibration_vs_ref.csv", index=False)
    pd.concat(lev, ignore_index=True).to_csv(out_dir / "vol_levels.csv", index=False)
    meta = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": git_commit(),
            "preds": str(preds_dir), "data_dir": str(data_dir), "final_dir": str(final_dir),
            "final_git_commit": src.get("git_commit"), "final_reportable": src.get("reportable"),
            "checked_summary_rows": checked, "B": B, "seed": seed, "block": BLOCK, "ref": REF, "bins": NBIN,
            "dropped": dropped, "post_hoc": True,
            "note": "테스트 결과를 본 뒤 추가한 사후 분석. 이어 붙인 테스트 예측 재집계, 다중 비교 보정 없음, 보정 규칙은 바꾸지 않음"}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_dir


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.evaluate.calibration")
    ap.add_argument("--preds", default="data/preds/wf", help="w{테스트 연도}/ 예측 폴더 (walk_forward와 같은 것)")
    ap.add_argument("--data-dir", default="data/dev_wf", help="src.pipeline prepare 결과 폴더")
    ap.add_argument("--final-dir", default="data/eval/walk_forward_final", help="walk_forward --final 결과 폴더")
    ap.add_argument("--out", default="data/eval/rq1_calibration")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    print(run(a.preds, a.data_dir, a.final_dir, a.out, a.B, a.seed))


if __name__ == "__main__":
    main()
