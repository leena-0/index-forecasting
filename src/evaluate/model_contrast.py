"""연구 질문 1 세부 분석: 모델 간 민감도 비교, 구간별 손실 수준, 모델 계열 (이슈 #72).

    python -m src.evaluate.model_contrast --in data/eval/walk_forward_final --out data/eval/rq1_detail

테스트 결과를 본 뒤 추가한 사후 분석이다. src.evaluate.walk_forward가 저장한 주 결과의 이벤트별 민감도(event_sens.csv)만
다시 집계한다. 예측·모델·규칙은 바꾸지 않고 테스트 평가를 다시 실행하지 않는다 (CLAUDE.md 4.1).

기호 (event_sensitivity와 같음): 이벤트 e, 모델 m, 구간 s. L^E_{e,m,s} = sum_E / n, L^C_{e,m,s} = sum_C / n,
기준 구간은 _base. Sens_{e,m,s} = ln(L^E_s / L^E_기준) − ln(L^C_s / L^C_기준),  S_{m,s} = 이벤트 평균.

결과(out, git 제외):
  sens_pairwise.csv    h·구간·모델 쌍(a, b)별
                         diff     = S_a − S_b                (음수: a의 민감도가 더 음수)
                         abs_diff = |S_a| − |S_b|            (음수: a가 0에 더 가까움 = 덜 민감)
                       와 각각의 편입일 단위 부트스트랩 95% 백분위 신뢰구간 (주 결과와 같은 B·seed, 같은 추출을 모든 쌍에 씀)
  phase_levels.csv     h·구간·모델별 손실 수준. 그 구간 민감도에 쓰인 이벤트의 기하평균
                         gm_E = exp(mean_e ln L^E_{e,m,s}), gm_C, gm_E_base, gm_C_base
                         lE = ln(gm_E / gm_E_base), lC = ln(gm_C / gm_C_base), sens = lE − lC (= S_{m,s})
                         rank_E, rank_E_base = 같은 h·구간에서 gm_E, gm_E_base의 모델 순위 (1 = 손실이 가장 낮음)
                       기하평균을 쓰는 이유: 민감도가 로그 비율의 이벤트 평균이라 같은 척도로 맞춘다 (산술평균은 한 이벤트에 좌우될 수 있음, 7.2)
  family_sens.csv      모델 계열(FAMILIES)별 민감도. 이벤트마다 계열 안 모델의 Sens를 평균한 뒤 이벤트 평균, 신뢰구간, 중앙값
  family_pairwise.csv  계열 쌍의 diff·abs_diff와 신뢰구간 (sens_pairwise와 같은 방식)
  meta.json            입력 폴더의 meta(코드 버전, reportable), B, seed, 이 코드의 git commit

해석: 쌍 비교가 많고(모델 36쌍 × h·구간 6개) 다중 비교를 보정하지 않는다. 신뢰구간이 0을 포함하지 않는 쌍도 우연일 수 있다.
민감도는 인과효과가 아니다 (7.2).
"""
import argparse
import json
import subprocess
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline.windows import PHASE_ORDER

from .event_sensitivity import bootstrap_means

FAMILIES = {"econometric": ["EWMA", "HAR", "GARCH"], "tree": ["LightGBM"],
            "deep": ["LSTM", "GRU", "TCN", "Transformer", "GNN"]}


def _phases(es):
    """(h, 구간, 그 구간의 es) — 구간 순서는 PHASE_ORDER."""
    for h in sorted(es["horizon"].unique()):
        for phase in PHASE_ORDER[1:]:
            g = es[(es["horizon"] == h) & (es["phase"] == phase)]
            if not g.empty:
                yield h, phase, g


def _matrix(g, eff, column="model"):
    """이벤트 × 모델(계열) 민감도 행렬과 이벤트의 편입일."""
    v = g.pivot(index="event_id", columns=column, values="sens").sort_index()
    if v.isna().any().any():
        raise ValueError("같은 구간에서 모델마다 이벤트가 다릅니다 (공통 표본이어야 함)")
    return v, eff.loc[v.index].to_numpy()


def pairwise(es, eff, B=1000, seed=0, column="model"):
    """쌍(a, b)별 diff = S_a − S_b, abs_diff = |S_a| − |S_b|와 부트스트랩 95% 신뢰구간.
    eff: event_id → 편입일. 열: horizon, phase, a, b, n_events, n_effective_dates, diff, diff_low, diff_high,
    abs_diff, abs_low, abs_high."""
    rows = []
    for h, phase, g in _phases(es):
        v, clusters = _matrix(g, eff, column)
        S = v.to_numpy().mean(axis=0)
        M = bootstrap_means(v.to_numpy(), clusters, B, seed)
        for i, j in combinations(range(v.shape[1]), 2):
            r = {"horizon": h, "phase": phase, "a": v.columns[i], "b": v.columns[j], "n_events": len(v),
                 "n_effective_dates": len(set(clusters)), "diff": S[i] - S[j], "abs_diff": abs(S[i]) - abs(S[j])}
            if M is None:
                r.update(diff_low=np.nan, diff_high=np.nan, abs_low=np.nan, abs_high=np.nan)
            else:
                d, a = M[:, i] - M[:, j], np.abs(M[:, i]) - np.abs(M[:, j])
                r.update(diff_low=np.percentile(d, 2.5), diff_high=np.percentile(d, 97.5),
                         abs_low=np.percentile(a, 2.5), abs_high=np.percentile(a, 97.5))
            rows.append(r)
    return pd.DataFrame(rows)


def phase_levels(es):
    """h·구간·모델별 편입 종목·대조군 손실의 이벤트 기하평균과 기준 구간 대비 로그 변화, 모델 순위."""
    x = es.assign(lnE=np.log(es["sum_E"] / es["n"]), lnC=np.log(es["sum_C"] / es["n"]),
                  lnE_base=np.log(es["sum_E_base"] / es["n_base"]), lnC_base=np.log(es["sum_C_base"] / es["n_base"]))
    t = x.groupby(["horizon", "phase", "model"], as_index=False).agg(
        n_events=("event_id", "nunique"), lnE=("lnE", "mean"), lnC=("lnC", "mean"),
        lnE_base=("lnE_base", "mean"), lnC_base=("lnC_base", "mean"))
    for c in ("E", "C", "E_base", "C_base"):
        t[f"gm_{c}"] = np.exp(t[f"ln{c}"])
    t["lE"] = t["lnE"] - t["lnE_base"]
    t["lC"] = t["lnC"] - t["lnC_base"]
    t["sens"] = t["lE"] - t["lC"]
    grp = t.groupby(["horizon", "phase"])
    t["rank_E"] = grp["gm_E"].rank(method="min").astype(int)
    t["rank_E_base"] = grp["gm_E_base"].rank(method="min").astype(int)
    t["order"] = t["phase"].map({p: k for k, p in enumerate(PHASE_ORDER)})
    t = t.sort_values(["horizon", "order", "rank_E"], ignore_index=True)
    return t[["horizon", "phase", "model", "n_events", "gm_E", "gm_C", "gm_E_base", "gm_C_base", "lE", "lC", "sens",
              "rank_E", "rank_E_base"]]


def family_frame(es, families=FAMILIES):
    """이벤트 × 구간마다 계열 안 모델의 Sens 평균. 열: horizon, event_id, phase, family, n_models, sens."""
    fam = {m: f for f, ms in families.items() for m in ms}
    missing = set(es["model"]) - set(fam)
    if missing:
        raise ValueError(f"계열이 정해지지 않은 모델: {sorted(missing)}")
    x = es.assign(family=es["model"].map(fam))
    return x.groupby(["horizon", "event_id", "phase", "family"], as_index=False).agg(
        n_models=("model", "nunique"), sens=("sens", "mean"))


def family_sens(fe, eff, B=1000, seed=0):
    """계열별 민감도(이벤트 평균), 부트스트랩 95% 신뢰구간, 중앙값."""
    rows = []
    for h, phase, g in _phases(fe):
        v, clusters = _matrix(g, eff, "family")
        a = v.to_numpy()
        M = bootstrap_means(a, clusters, B, seed)
        models = g.groupby("family")["n_models"].max()
        for j, f in enumerate(v.columns):
            rows.append({"horizon": h, "phase": phase, "family": f, "n_models": int(models[f]), "n_events": len(a),
                         "n_effective_dates": len(set(clusters)), "sens": a[:, j].mean(),
                         "ci_low": np.nan if M is None else np.percentile(M[:, j], 2.5),
                         "ci_high": np.nan if M is None else np.percentile(M[:, j], 97.5),
                         "median": np.median(a[:, j])})
    return pd.DataFrame(rows)


def run(in_dir, out_dir, B=1000, seed=0):
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    es = pd.read_csv(in_dir / "event_sens.csv", parse_dates=["effective"])
    eff = es.drop_duplicates("event_id").set_index("event_id")["effective"]
    out_dir.mkdir(parents=True, exist_ok=True)
    pairwise(es, eff, B, seed).to_csv(out_dir / "sens_pairwise.csv", index=False)
    phase_levels(es).to_csv(out_dir / "phase_levels.csv", index=False)
    fe = family_frame(es)
    family_sens(fe, eff, B, seed).to_csv(out_dir / "family_sens.csv", index=False)
    pairwise(fe, eff, B, seed, column="family").to_csv(out_dir / "family_pairwise.csv", index=False)
    src = json.loads((in_dir / "meta.json").read_text(encoding="utf-8"))
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    meta = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": commit,
            "input": str(in_dir), "input_git_commit": src.get("git_commit"), "input_reportable": src.get("reportable"),
            "B": B, "seed": seed, "families": FAMILIES, "post_hoc": True,
            "note": "테스트 결과를 본 뒤 추가한 사후 분석. 주 결과 event_sens.csv만 다시 집계, 다중 비교 보정 없음"}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_dir


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.evaluate.model_contrast")
    ap.add_argument("--in", dest="in_dir", default="data/eval/walk_forward_final",
                    help="src.evaluate.walk_forward 결과 폴더 (event_sens.csv, meta.json)")
    ap.add_argument("--out", default="data/eval/rq1_detail")
    ap.add_argument("--B", type=int, default=1000, help="부트스트랩 횟수 (주 결과와 같게)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    print(run(a.in_dir, a.out, a.B, a.seed))


if __name__ == "__main__":
    main()
