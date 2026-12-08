"""연구 질문 1 세부 분석 2차(이슈 #74) 단위 테스트 (합성 데이터, 네트워크 없음).

    .venv/Scripts/python -m unittest
"""
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import event_profile as ep
from src.evaluate import walk_forward as wf
from src.evaluate.event_sensitivity import target_phases
from src.evaluate.losses import qlike
from src.pipeline.windows import TEST_YEARS
from tests.test_event_sensitivity import CAL, make_phases


class EventProfileTest(unittest.TestCase):
    """walk_forward 테스트와 같은 합성 자료: 종목 A(편입, 2020-12-11), B·C(대조군). 실현 분산은 모두 1.
    윈도우 y 모델 M1의 예측 분산은 exp(0.1·(y−2019)), A의 2021년 예측만 ln 0.5 더 크다."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        tickers = ["A", "B", "C"]
        self.ph = make_phases([(0, "A", "2020-11-18", "2020-12-11"), (1, "A", "2019-11-18", "2019-12-13")], tickers)
        self.ph.to_parquet(self.tmp / "event_phases.parquet")
        pd.DataFrame([(d, t) for d in CAL for t in tickers], columns=["date", "ticker"]).to_parquet(
            self.tmp / "members.parquet")
        pd.DataFrame({"date": CAL}).to_parquet(self.tmp / "features.parquet")
        (self.tmp / "meta.json").write_text(json.dumps({"reportable": False, "hold_reasons": ["t"]}), encoding="utf-8")
        t = pd.concat([pd.DataFrame({"ticker": k, "origin_date": CAL, "horizon": 5, "yz_var": 1.0}) for k in tickers])
        t.loc[t["origin_date"] > CAL[-6], "yz_var"] = np.nan
        t.assign(split="train", embargo=True).to_parquet(self.tmp / "targets_h5.parquet")
        self.lv = {y: 0.1 * (i + 1) for i, y in enumerate(TEST_YEARS)}
        for y in TEST_YEARS:
            d = self.tmp / "preds" / f"w{y}"
            d.mkdir(parents=True)
            days = CAL[(CAL.year >= y - 1) & (CAL.year <= y + 1)]
            for m, k in (("M1", 1.0), ("M2", 2.0)):
                p = pd.concat([pd.DataFrame({"ticker": x, "origin_date": days}) for x in tickers])
                bad = np.where((p["ticker"] == "A") & (p["origin_date"].dt.year == 2021), 0.5, 0.0)
                p.assign(horizon=5, pred_log_var=k * self.lv[y] + bad, model=m, seed=0, version="v").to_parquet(
                    d / f"{m}_h5.parquet", index=False)
        wf.evaluate(wf.load_window_preds(self.tmp / "preds"), self.tmp, self.tmp / "final", B=50)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def run_profile(self):
        return ep.run(self.tmp / "preds", self.tmp, self.tmp / "final", self.tmp / "out", B=50)

    def test_bias_realized_and_check(self):
        out = self.run_profile()
        bias = pd.read_csv(out / "bias.csv").set_index(["phase", "model"])
        q = target_phases(self.ph, CAL, 5)
        q = q[(q["event_id"] == 0) & (q["phase"] == "post")].iloc[0]
        days = CAL[(CAL >= q["start"]) & (CAL <= q["end"])]
        x = np.array([-(self.lv[2020] + (0.5 if d.year == 2021 else 0.0)) for d in days])  # 윈도우 2020 모델
        r = bias.loc[("post", "M1")]
        self.assertAlmostEqual(r["xE"], x.mean())
        self.assertAlmostEqual(r["xE_base"], -self.lv[2020])
        self.assertAlmostEqual(r["d_xE"], x.mean() + self.lv[2020])
        self.assertAlmostEqual(r["sdE_base"], 0.0)
        self.assertAlmostEqual(r["d_xC"], 0.0)
        self.assertAlmostEqual(bias.loc[("post", "M2"), "xC"], -2 * self.lv[2020])
        real = pd.read_csv(out / "realized.csv")
        np.testing.assert_allclose(real[["dlnvE", "dlnvC", "rel"]].to_numpy(), 0.0, atol=1e-12)
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        self.assertGreater(meta["checked_rows_vs_event_sens"]["5"], 0)
        self.assertEqual(meta["announce_k"]["5"]["n"], 1)
        self.assertEqual(meta["announce_k"]["5"]["max"], -17)  # 2020-11-18 → 2020-12-11은 17거래일 전

    def test_profile_k(self):
        prof = pd.read_csv(self.run_profile() / "profile.csv").query("model == 'M1'").set_index("k")
        eff = CAL.get_loc(pd.Timestamp("2020-12-11"))
        k2021 = CAL.get_loc(CAL[CAL.year == 2021][0]) - eff
        self.assertAlmostEqual(prof.loc[0, "loss_ratio"], 0.0)       # 편입일(2020)은 A와 대조군이 같음
        self.assertAlmostEqual(prof.loc[k2021, "loss_ratio"],
                               math.log(float(qlike(1.0, math.exp(self.lv[2020] + 0.5)))
                                        / float(qlike(1.0, math.exp(self.lv[2020])))))
        self.assertTrue((prof["n_events"] == 1).all())
        self.assertLess(prof.index.min(), -100)

    def test_mismatch_with_main_result_stops(self):
        es = pd.read_csv(self.tmp / "final" / "event_sens.csv")
        es.loc[0, "sum_E"] *= 1.01
        es.to_csv(self.tmp / "final" / "event_sens.csv", index=False)
        with self.assertRaises(ValueError):
            self.run_profile()

    def test_requires_walk_forward_result(self):
        (self.tmp / "final" / "meta.json").write_text(json.dumps({"split": "val"}), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.run_profile()


if __name__ == "__main__":
    unittest.main()
