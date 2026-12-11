"""연구 질문 1 사후 분석 3차(이슈 #76) 단위 테스트 (합성 데이터, 네트워크 없음).

    .venv/Scripts/python -m unittest
"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import naive_benchmark as nb
from src.evaluate import walk_forward as wf
from src.pipeline.windows import TEST_YEARS
from tests.test_event_sensitivity import CAL, make_phases


class NaivePredsTest(unittest.TestCase):
    def test_log_of_past_yz_and_skips_missing(self):
        d = pd.to_datetime(["2021-01-04", "2021-01-05", "2021-01-06"])
        f = pd.DataFrame({"ticker": "A", "date": d, "yz_5": [0.0004, np.nan, 0.0], "yz_22": [0.0009, 0.001, 0.002]})
        p = nb.naive_preds(f, 5, d[:2])
        self.assertEqual(len(p), 1)
        self.assertAlmostEqual(p["pred_log_var"].iloc[0], np.log(0.0004))
        self.assertEqual((p["model"].iloc[0], p["horizon"].iloc[0]), (nb.NAIVE, 5))
        self.assertEqual(len(nb.naive_preds(f, 22, d)), 3)


class RunTest(unittest.TestCase):
    """walk_forward 테스트와 같은 합성 자료(종목 A 편입, B·C 대조군, 실현 분산 1). 주 결과는 M1·M2, Naive = ln yz_5."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        tickers = ["A", "B", "C"]
        make_phases([(0, "A", "2020-11-18", "2020-12-11"), (1, "A", "2019-11-18", "2019-12-13")],
                    tickers).to_parquet(self.tmp / "event_phases.parquet")
        pd.DataFrame([(d, t) for d in CAL for t in tickers], columns=["date", "ticker"]).to_parquet(
            self.tmp / "members.parquet")
        self.features = pd.concat([pd.DataFrame({"ticker": k, "date": CAL, "yz_5": np.exp(0.1), "yz_22": 1.0})
                                   for k in tickers], ignore_index=True)
        self.features.loc[self.features["ticker"] == "A", "yz_5"] = np.exp(0.3)
        self.features.to_parquet(self.tmp / "features.parquet")
        (self.tmp / "meta.json").write_text(json.dumps({"reportable": False, "hold_reasons": ["t"]}), encoding="utf-8")
        t = pd.concat([pd.DataFrame({"ticker": k, "origin_date": CAL, "horizon": 5, "yz_var": 1.0}) for k in tickers])
        t.loc[t["origin_date"] > CAL[-6], "yz_var"] = np.nan
        t.assign(split="train", embargo=True).to_parquet(self.tmp / "targets_h5.parquet")
        for i, y in enumerate(TEST_YEARS):
            d = self.tmp / "preds" / f"w{y}"
            d.mkdir(parents=True)
            days = CAL[(CAL.year >= y - 1) & (CAL.year <= y + 1)]
            for m, k in (("M1", 1.0), ("M2", 2.0)):
                p = pd.concat([pd.DataFrame({"ticker": x, "origin_date": days}) for x in tickers])
                bad = np.where((p["ticker"] == "A") & (p["origin_date"].dt.year == 2021), 0.5, 0.0)
                p.assign(horizon=5, pred_log_var=k * 0.1 * (i + 1) + bad, model=m, seed=0, version="v").to_parquet(
                    d / f"{m}_h5.parquet", index=False)
        wf.evaluate(wf.load_window_preds(self.tmp / "preds"), self.tmp, self.tmp / "final", B=50)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def run_naive(self):
        return nb.run(self.tmp / "preds", self.tmp, self.tmp / "final", self.tmp / "out", B=50)

    def test_same_as_main_plus_naive(self):
        out = self.run_naive()
        s = pd.read_csv(out / "summary.csv").set_index("model")
        old = pd.read_csv(self.tmp / "final" / "summary.csv").set_index("model")
        np.testing.assert_allclose(s.loc[["M1", "M2"], "qlike"], old.loc[["M1", "M2"], "qlike"])
        q = lambda v: np.exp(-v) + v - 1  # 실현 분산 1, 예측 ln σ̂² = v (A 0.3, B·C 0.1)
        self.assertAlmostEqual(s.loc["Naive", "qlike"], (q(0.3) + 2 * q(0.1)) / 3)  # 날짜마다 세 종목이 모두 평가된다
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        self.assertTrue(meta["post_hoc"])
        self.assertGreater(meta["checked_vs_final"]["event_sens"], 0)

    def test_pairwise_oriented_to_naive(self):
        out = self.run_naive()
        p = pd.read_csv(out / "naive_pairwise.csv")
        es = pd.read_csv(out / "event_sens.csv")
        S = es.groupby(["phase", "model"])["sens"].mean()
        self.assertEqual(sorted(p["model"].unique()), ["M1", "M2"])
        for _, r in p.iterrows():
            self.assertAlmostEqual(r["diff"], S[r["phase"], "Naive"] - S[r["phase"], r["model"]])
            self.assertAlmostEqual(r["abs_diff"], abs(S[r["phase"], "Naive"]) - abs(S[r["phase"], r["model"]]))
            if np.isfinite(r["diff_low"]):
                self.assertLessEqual(r["diff_low"], r["diff_high"])
                self.assertLessEqual(r["abs_low"], r["abs_high"])

    def test_changed_common_sample_stops(self):
        f = self.features.copy()
        f.loc[(f["ticker"] == "B") & (f["date"].dt.year == 2022), "yz_5"] = np.nan
        f.to_parquet(self.tmp / "features.parquet")
        with self.assertRaises(ValueError):
            self.run_naive()

    def test_refuses_main_result_dir(self):
        with self.assertRaises(ValueError):
            nb.run(self.tmp / "preds", self.tmp, self.tmp / "final", self.tmp / "final", B=10)


if __name__ == "__main__":
    unittest.main()
