"""연구 질문 1 사후 분석 3차: 직전 변동성 예측(naive) 비교 기준 (이슈 #76).

    python -m src.evaluate.naive_benchmark --preds data/preds/wf --data-dir data/dev_wf \
        --final-dir data/eval/walk_forward_final --out data/eval/rq1_naive

테스트 결과를 본 뒤 추가한 사후 분석이다. 주 결과(walk_forward --final)는 다시 실행하지 않고 바꾸지 않는다 (CLAUDE.md 4.1).

직전 변동성 예측 (random walk / naive):  t일의 예측 σ̂²_{t+1:t+h} = 구간 t−h+1 ~ t의 Yang–Zhang 분산
    = features.parquet의 yz_h (타깃과 같은 정의, src.pipeline.features). pred_log_var = ln yz_h. 학습·튜닝·편향 보정 없음.
    yz_h가 결측이거나 0 이하인 (종목, 날짜)는 예측하지 않는다.

저장된 9개 모델의 테스트 예측(윈도우별)에 이 예측을 모델 "Naive"로 더해 주 결과와 같은 평가 코드(walk_forward.evaluate)로
별도 폴더에 평가한다. 공통 표본이 주 결과와 같아야 한다: 9개 모델의 전체 손실(summary.csv)과 이벤트별 예측 수·손실 합
(event_sens.csv)이 주 결과와 다르면 멈춘다.

결과(out, git 제외): walk_forward.evaluate의 파일 전체(모델 10개. MCS는 모델 집합이 달라 주 결과와 다를 수 있음) +
  naive_pairwise.csv   h·구간·모델별 Naive와의 민감도 차이 (model_contrast.pairwise, a = Naive로 방향을 맞춤)
                         diff = S_Naive − S_m,  abs_diff = |S_Naive| − |S_m| (음수: Naive가 0에 더 가까움)
                       와 편입일 부트스트랩 95% 신뢰구간 (주 결과와 같은 B·seed)
  phase_levels.csv     model_contrast.phase_levels (모델 10개)
  meta.json            evaluate의 meta에 post_hoc, naive 정의, 주 결과와의 대조 결과를 더함
다중 비교 보정 없음. 민감도는 인과효과가 아니다 (7.2).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline.__main__ import git_commit

from .model_contrast import pairwise, phase_levels
from .walk_forward import evaluate, load_window_preds, split_event_preds

NAIVE = "Naive"
SUMMARY_KEY = ["split", "horizon", "model"]
ES_KEY = ["horizon", "event_id", "phase", "model"]


def naive_preds(features, h, days, version="naive"):
    """days의 (종목, 날짜)마다 pred_log_var = ln yz_h. yz_h 결측·0 이하는 뺀다. 열: 예측 테이블 (CLAUDE.md 6.2)."""
    f = features[features["date"].isin(days)]
    v = f[f"yz_{h}"]
    f = f[v.notna() & (v > 0)]
    return pd.DataFrame({"ticker": f["ticker"].to_numpy(), "origin_date": f["date"].to_numpy(), "horizon": h,
                         "pred_log_var": np.log(f[f"yz_{h}"].to_numpy(dtype=float)), "model": NAIVE, "seed": 0,
                         "version": version})


def add_naive(preds, features, version="naive"):
    """윈도우별 예측에 같은 날짜들의 Naive 예측을 더한다 (학습이 없어 윈도우마다 값이 같다)."""
    out = {}
    for y, p in preds.items():
        days = p["origin_date"].unique()
        extra = [naive_preds(features, int(h), days, version) for h in sorted(p["horizon"].unique())]
        out[y] = pd.concat([p] + extra, ignore_index=True)
    return out


def check_same(out_dir, final_dir, tol=1e-9):
    """Naive를 뺀 모델의 전체 손실과 이벤트별 손실 합이 주 결과와 같은지. 다르면 ValueError. 돌려주는 것: 비교한 행 수."""
    checked = {}
    for name, key, cols in [("summary", SUMMARY_KEY, ["n", "qlike", "mse"]),
                            ("event_sens", ES_KEY, ["n", "n_base", "sum_E", "sum_C", "sum_E_base", "sum_C_base"])]:
        new = pd.read_csv(out_dir / f"{name}.csv")
        new = new[new["model"] != NAIVE]
        old = pd.read_csv(final_dir / f"{name}.csv")
        m = old[key + cols].merge(new[key + cols], on=key, how="outer", suffixes=("_old", "_new"), indicator=True)
        if (m["_merge"] != "both").any():
            raise ValueError(f"{name}: 주 결과와 행이 다릅니다 ({int((m['_merge'] != 'both').sum())}행)")
        for c in cols:
            a, b = m[f"{c}_old"].to_numpy(dtype=float), m[f"{c}_new"].to_numpy(dtype=float)
            if not np.allclose(a, b, rtol=tol, atol=0):
                raise ValueError(f"{name}.{c}: 주 결과와 다릅니다 (공통 표본이 바뀌었을 수 있음)")
        checked[name] = len(m)
    return checked


def naive_pairwise(es, eff, B=1000, seed=0):
    """Naive와 다른 모델의 쌍 비교. a = Naive, b = 다른 모델이 되도록 방향을 맞춘다."""
    p = pairwise(es, eff, B, seed)
    p = p[(p["a"] == NAIVE) | (p["b"] == NAIVE)].copy()
    flip = p["b"] == NAIVE
    p.loc[flip, ["a", "b"]] = p.loc[flip, ["b", "a"]].to_numpy()
    for v, lo, hi in (("diff", "diff_low", "diff_high"), ("abs_diff", "abs_low", "abs_high")):
        p.loc[flip, v] = -p.loc[flip, v]
        p.loc[flip, [lo, hi]] = -p.loc[flip, [hi, lo]].to_numpy()
    return p.rename(columns={"b": "model"}).drop(columns="a").reset_index(drop=True)


def run(preds_dir, data_dir, final_dir, out_dir, B=1000, seed=0):
    data_dir, final_dir, out_dir = Path(data_dir), Path(final_dir), Path(out_dir)
    src = json.loads((final_dir / "meta.json").read_text(encoding="utf-8"))
    if src.get("split") != "walk_forward_test":
        raise ValueError(f"walk_forward 테스트 결과 폴더가 아닙니다: {final_dir}")
    if out_dir.resolve() == final_dir.resolve():
        raise ValueError("주 결과 폴더에 쓰지 않습니다")
    base, _ = split_event_preds(load_window_preds(preds_dir))
    features = pd.read_parquet(data_dir / "features.parquet", columns=["ticker", "date", "yz_5", "yz_22"])
    commit = git_commit()
    evaluate(add_naive(base, features, commit or "naive"), data_dir, out_dir, B=B, seed=seed)
    checked = check_same(out_dir, final_dir)
    es = pd.read_csv(out_dir / "event_sens.csv", parse_dates=["effective"])
    eff = es.drop_duplicates("event_id").set_index("event_id")["effective"]
    naive_pairwise(es, eff, B, seed).to_csv(out_dir / "naive_pairwise.csv", index=False)
    phase_levels(es).to_csv(out_dir / "phase_levels.csv", index=False)
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    meta.update({"post_hoc": True, "final_dir": str(final_dir), "final_git_commit": src.get("git_commit"),
                 "naive": "pred_log_var = ln yz_h (구간 t−h+1 ~ t의 Yang–Zhang 분산), 학습·튜닝·편향 보정 없음",
                 "checked_vs_final": checked,
                 "note": "테스트 결과를 본 뒤 추가한 사후 분석. 주 결과와 별도. MCS는 모델 10개라 주 결과와 다를 수 있음"})
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return out_dir


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.evaluate.naive_benchmark")
    ap.add_argument("--preds", default="data/preds/wf", help="w{테스트 연도}/ 예측 폴더 (walk_forward와 같은 것)")
    ap.add_argument("--data-dir", default="data/dev_wf", help="src.pipeline prepare 결과 폴더")
    ap.add_argument("--final-dir", default="data/eval/walk_forward_final", help="walk_forward --final 결과 폴더")
    ap.add_argument("--out", default="data/eval/rq1_naive")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    print(run(a.preds, a.data_dir, a.final_dir, a.out, a.B, a.seed))


if __name__ == "__main__":
    main()
