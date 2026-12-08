"""연구 질문 1 세부 분석(이슈 #72) 단위 테스트 (합성 데이터, 네트워크 없음).

    .venv/Scripts/python -m unittest
"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import model_contrast as mc
from src.evaluate.event_sensitivity import bootstrap_ci, event_sens


def es_table(seed=0, models=("EWMA", "GRU", "HAR"), n_events=6):
    """이벤트 6개(편입일 3개) × 모델 × 구간 2개의 합성 손실 → event_sens 결과."""
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_events):
        for m in models:
            for phase in ("baseline", "short_shock", "post"):
                n = 10
                rows.append({"event_id": e, "phase": phase, "model": m, "n": n,
                             "sum_E": n * rng.uniform(0.2, 2.0), "sum_C": n * rng.uniform(0.2, 1.0)})
    losses = pd.DataFrame(rows)
    use = losses[["event_id", "phase"]].drop_duplicates().assign(reason="")
    es = event_sens(losses, use)
    eff = pd.Series(pd.to_datetime(["2021-06-11", "2021-06-11", "2021-12-10", "2021-12-10", "2022-06-10", "2022-06-10"]
                                   [:n_events]), index=range(n_events))
    es = es.assign(horizon=5, effective=es["event_id"].map(eff))
    return es, eff


class PairwiseTest(unittest.TestCase):
    def test_diff_matches_model_means(self):
        es, eff = es_table()
        p = mc.pairwise(es, eff, B=200)
        means = es.groupby(["phase", "model"])["sens"].mean()
        r = p[(p["phase"] == "post") & (p["a"] == "EWMA") & (p["b"] == "GRU")].iloc[0]
        self.assertAlmostEqual(r["diff"], means["post", "EWMA"] - means["post", "GRU"])
        self.assertAlmostEqual(r["abs_diff"], abs(means["post", "EWMA"]) - abs(means["post", "GRU"]))
        self.assertEqual(len(p), 2 * 3)  # 구간 2개 × 쌍 3개
        self.assertTrue((p["diff_low"] <= p["diff_high"]).all() and (p["n_effective_dates"] == 3).all())

    def test_same_draws_as_model_ci(self):
        """쌍 비교는 모델별 신뢰구간과 같은 편입일 추출을 쓴다: 차이가 상수인 두 모델은 신뢰구간 폭이 0."""
        es, eff = es_table()
        es.loc[es["model"] == "HAR", "sens"] = es.loc[es["model"] == "EWMA", "sens"].to_numpy() + 0.1
        r = mc.pairwise(es, eff, B=200).query("a == 'EWMA' and b == 'HAR'")
        np.testing.assert_allclose(r[["diff", "diff_low", "diff_high"]].to_numpy(), -0.1)
        v = es[es["phase"] == "post"].pivot(index="event_id", columns="model", values="sens")
        lo, hi = bootstrap_ci(v.to_numpy(), eff.loc[v.index].to_numpy(), 200, 0)
        self.assertTrue(np.isfinite(lo).all() and (lo < hi).all())

    def test_one_effective_date_has_no_ci(self):
        es, _ = es_table()
        eff = pd.Series(pd.Timestamp("2021-06-11"), index=range(6))
        p = mc.pairwise(es, eff, B=50)
        self.assertTrue(p["diff_low"].isna().all() and p["diff"].notna().all())

    def test_requires_common_sample(self):
        es, eff = es_table()
        with self.assertRaises(ValueError):
            mc.pairwise(es.drop(es.index[0]), eff, B=10)


class LevelsTest(unittest.TestCase):
    def test_decomposition_and_rank(self):
        es, _ = es_table()
        t = mc.phase_levels(es)
        means = es.groupby(["phase", "model"])["sens"].mean()
        for _, r in t.iterrows():
            self.assertAlmostEqual(r["sens"], means[r["phase"], r["model"]])
            self.assertAlmostEqual(r["lE"], np.log(r["gm_E"] / r["gm_E_base"]))
        g = es[(es["phase"] == "post") & (es["model"] == "GRU")]
        self.assertAlmostEqual(t.query("phase == 'post' and model == 'GRU'")["gm_E"].iloc[0],
                               np.exp(np.log(g["sum_E"] / g["n"]).mean()))
        post = t[t["phase"] == "post"].sort_values("gm_E")
        self.assertEqual(post["rank_E"].tolist(), [1, 2, 3])
        self.assertEqual(t["phase"].drop_duplicates().tolist(), ["short_shock", "post"])


class FamilyTest(unittest.TestCase):
    def test_family_mean(self):
        es, eff = es_table(models=("EWMA", "HAR", "GRU", "LSTM", "LightGBM"))
        fe = mc.family_frame(es)
        x = es[(es["event_id"] == 0) & (es["phase"] == "post")].set_index("model")["sens"]
        y = fe[(fe["event_id"] == 0) & (fe["phase"] == "post")].set_index("family")["sens"]
        self.assertAlmostEqual(y["econometric"], (x["EWMA"] + x["HAR"]) / 2)
        self.assertAlmostEqual(y["deep"], (x["GRU"] + x["LSTM"]) / 2)
        self.assertAlmostEqual(y["tree"], x["LightGBM"])
        s = mc.family_sens(fe, eff, B=100)
        self.assertEqual(s.set_index(["phase", "family"]).loc[("post", "deep"), "n_models"], 2)
        self.assertEqual(len(mc.pairwise(fe, eff, B=50, column="family")), 2 * 3)

    def test_unknown_model(self):
        es, _ = es_table(models=("EWMA", "Mystery"))
        with self.assertRaises(ValueError):
            mc.family_frame(es)


class RunTest(unittest.TestCase):
    def test_outputs(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            es, _ = es_table(models=("EWMA", "GRU", "LightGBM"))
            (tmp / "in").mkdir()
            es.to_csv(tmp / "in" / "event_sens.csv", index=False)
            (tmp / "in" / "meta.json").write_text(json.dumps({"git_commit": "abc", "reportable": True}), encoding="utf-8")
            mc.run(tmp / "in", tmp / "out", B=50)
            for f in ("sens_pairwise", "phase_levels", "family_sens", "family_pairwise"):
                self.assertFalse(pd.read_csv(tmp / "out" / f"{f}.csv").empty, f)
            meta = json.loads((tmp / "out" / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual((meta["input_git_commit"], meta["post_hoc"], meta["B"]), ("abc", True, 50))
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
