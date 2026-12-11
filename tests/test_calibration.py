"""연구 질문 1 사후 분석 4차(이슈 #78) 단위 테스트 (합성 데이터, 네트워크 없음).

    .venv/Scripts/python -m unittest
"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import calibration as cb
from src.evaluate import walk_forward as wf
from src.evaluate.losses import qlike
from src.pipeline.windows import TEST_YEARS
from tests.test_event_sensitivity import CAL, make_phases


def toy_panel(seed=0, n_days=60, n_tickers=8, models=("HAR", "M1")):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2021-01-04", periods=n_days)
    rows = []
    for d in days:
        for t in range(n_tickers):
            lnv = rng.normal(-8, 0.5)
            for k, m in enumerate(models):
                lpred = -8.2 + 0.8 * (lnv + 8) + rng.normal(0, 0.3 + 0.2 * k)
                x = lnv - lpred
                rows.append({"ticker": f"T{t}", "origin_date": d, "model": m, "x": x, "lnv": lnv, "lpred": lpred,
                             "r": np.exp(x), "qlike": float(qlike(np.exp(lnv), np.exp(lpred)))})
    return pd.DataFrame(rows)


class StatsTest(unittest.TestCase):
    def test_decomposition_and_mz(self):
        p = toy_panel()
        a, dates, groups, models = cb.date_sums(p)
        s = pd.DataFrame(cb.stats(a.sum(axis=0))[0], columns=cb.STATS, index=models)
        for m in models:
            g = p[p["model"] == m]
            self.assertAlmostEqual(s.loc[m, "qlike"], g["qlike"].mean())
            self.assertAlmostEqual(s.loc[m, "level"] + s.loc[m, "disp"], g["qlike"].mean())
            self.assertAlmostEqual(s.loc[m, "r_bar"], g["r"].mean())
            self.assertAlmostEqual(s.loc[m, "sd_x"], g["x"].std())
            b, a0 = np.polyfit(g["lpred"], g["lnv"], 1)
            self.assertAlmostEqual(s.loc[m, "mz_b"], b)
            self.assertAlmostEqual(s.loc[m, "mz_a"], a0)
            self.assertAlmostEqual(s.loc[m, "mz_r2"], np.corrcoef(g["lpred"], g["lnv"])[0, 1] ** 2)
            self.assertGreaterEqual(s.loc[m, "level"], 0)

    def test_scaling_moves_only_level(self):
        """모든 예측에 상수를 곱하면(ln σ̂² + c) 흩어짐 항은 그대로, 수준 항만 바뀐다."""
        p = toy_panel()
        q = p.assign(lpred=p["lpred"] + 0.4, x=p["x"] - 0.4)
        q = q.assign(r=np.exp(q["x"]), qlike=np.exp(q["x"]) - q["x"] - 1)
        s0 = cb.stats(cb.date_sums(p)[0].sum(axis=0))[0]
        s1 = cb.stats(cb.date_sums(q)[0].sum(axis=0))[0]
        i, j = cb.STATS.index("disp"), cb.STATS.index("level")
        np.testing.assert_allclose(s0[:, i], s1[:, i])
        self.assertFalse(np.allclose(s0[:, j], s1[:, j]))

    def test_bootstrap_ci_and_ref(self):
        p = toy_panel()
        a, dates, _, models = cb.date_sums(p)
        W = cb.boot_weights(len(dates), 200, 0)
        self.assertTrue((W.sum(axis=1) == len(dates)).all())
        cal, vs = cb.calibration_tables(a, models, W, 5)
        self.assertTrue(((cal["qlike_low"] <= cal["qlike"]) & (cal["qlike"] <= cal["qlike_high"])).all())
        r = vs.iloc[0]
        self.assertEqual(r["model"], "M1")
        q = cal.set_index("model")["qlike"]
        self.assertAlmostEqual(r["d_qlike"], q["M1"] - q["HAR"])
        self.assertAlmostEqual(r["d_qlike"], r["d_level"] + r["d_disp"])


class StatesTest(unittest.TestCase):
    def test_bins(self):
        p = toy_panel(n_days=50)
        days = p["origin_date"].unique()
        f = pd.DataFrame([(f"T{t}", d, (t + 1) * 1e-4 * (1 + i / 50)) for i, d in enumerate(days) for t in range(8)],
                         columns=["ticker", "date", "yz_22"])
        mem = f[["date", "ticker"]]
        s = cb.add_states(p, f, mem)
        per_day = s.drop_duplicates("origin_date").groupby("market_bin").size()
        self.assertEqual(per_day.tolist(), [10] * 5)
        self.assertTrue((s.groupby("origin_date")["market_bin"].nunique() == 1).all())
        self.assertEqual(s.loc[s["ticker"] == "T0", "stock_bin"].unique().tolist(), [1])
        self.assertEqual(s.loc[s["ticker"] == "T7", "stock_bin"].unique().tolist(), [5])
        a = s.drop_duplicates("origin_date").sort_values("origin_date")["market_bin"].to_numpy()
        self.assertTrue((np.diff(a) >= 0).all())  # 시장 상태가 날마다 커지는 합성 자료


class RunTest(unittest.TestCase):
    """walk_forward 합성 자료로 끝까지 실행: summary.csv 대조, 결과 파일, 불일치 시 멈춤."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        tickers = ["A", "B", "C", "D", "E"]
        make_phases([(0, "A", "2020-11-18", "2020-12-11")], tickers).to_parquet(self.tmp / "event_phases.parquet")
        pd.DataFrame([(d, t) for d in CAL for t in tickers], columns=["date", "ticker"]).to_parquet(
            self.tmp / "members.parquet")
        rng = np.random.default_rng(1)
        pd.concat([pd.DataFrame({"ticker": k, "date": CAL, "yz_22": rng.uniform(1e-4, 9e-4, len(CAL)), "yz_5": 1e-4})
                   for k in tickers], ignore_index=True).to_parquet(self.tmp / "features.parquet")
        (self.tmp / "meta.json").write_text(json.dumps({"reportable": False, "hold_reasons": ["t"]}), encoding="utf-8")
        t = pd.concat([pd.DataFrame({"ticker": k, "origin_date": CAL, "horizon": 5,
                                     "yz_var": rng.lognormal(-8, 0.5, len(CAL))}) for k in tickers])
        t.loc[t["origin_date"] > CAL[-6], "yz_var"] = np.nan
        t.assign(split="train", embargo=True).to_parquet(self.tmp / "targets_h5.parquet")
        for y in TEST_YEARS:
            d = self.tmp / "preds" / f"w{y}"
            d.mkdir(parents=True)
            days = CAL[(CAL.year >= y - 1) & (CAL.year <= y + 1)]
            for m, sd in (("HAR", 0.3), ("M1", 0.5)):
                p = pd.concat([pd.DataFrame({"ticker": x, "origin_date": days}) for x in tickers])
                p.assign(horizon=5, pred_log_var=-8 + rng.normal(0, sd, len(p)), model=m, seed=0,
                         version="v").to_parquet(d / f"{m}_h5.parquet", index=False)
        wf.evaluate(wf.load_window_preds(self.tmp / "preds"), self.tmp, self.tmp / "final", B=20)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_outputs_match_summary(self):
        out = cb.run(self.tmp / "preds", self.tmp, self.tmp / "final", self.tmp / "out", B=30)
        cal = pd.read_csv(out / "calibration.csv").set_index("model")
        s = pd.read_csv(self.tmp / "final" / "summary.csv").set_index("model")
        np.testing.assert_allclose(cal.loc[s.index, "qlike"], s["qlike"])
        lev = pd.read_csv(out / "vol_levels.csv")
        self.assertEqual(sorted(lev["state"].unique()), ["market", "stock"])
        self.assertEqual(sorted(lev["bin"].unique()), [1, 2, 3, 4, 5])
        har = lev[lev["model"] == "HAR"]
        np.testing.assert_allclose(har[["rel_ref", "d_ref"]].to_numpy(), 0.0, atol=1e-12)
        mk = lev[(lev["state"] == "market") & (lev["model"] == "HAR")]
        self.assertEqual(int(mk["n"].sum()), int(cal.loc["HAR", "n"]))
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        self.assertTrue(meta["post_hoc"])

    def test_mismatch_stops(self):
        s = pd.read_csv(self.tmp / "final" / "summary.csv")
        s.loc[0, "qlike"] *= 1.01
        s.to_csv(self.tmp / "final" / "summary.csv", index=False)
        with self.assertRaises(ValueError):
            cb.run(self.tmp / "preds", self.tmp, self.tmp / "final", self.tmp / "out", B=10)


if __name__ == "__main__":
    unittest.main()
