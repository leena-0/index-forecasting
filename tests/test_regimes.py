"""공매도 제도 구간별 분해 단위 테스트 (합성 데이터, 이슈 #64).

    .venv/Scripts/python -m unittest
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate.regimes import load_regimes, regime_of, sensitivity_by_regime, summary_by_regime, target_regime

CAL = pd.bdate_range("2019-01-01", "2025-12-31")


class RegimeConfigTest(unittest.TestCase):
    def test_repo_config(self):
        r = load_regimes()
        self.assertEqual(r["name"].tolist(), ["allowed_pre2020", "ban_2020", "constituents_only", "ban_2023",
                                              "allowed_2025"])
        self.assertEqual(r["start"].iloc[1:].dt.strftime("%Y-%m-%d").tolist(),
                         ["2020-03-16", "2021-05-03", "2023-11-06", "2025-03-31"])
        self.assertTrue(pd.isna(r["start"].iloc[0]))

    def test_rejects_unsorted(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.yaml"
            p.write_text("regimes:\n  - {name: a, rule: x}\n  - {name: b, rule: y, start: 2021-01-04}\n"
                         "  - {name: c, rule: z, start: 2020-01-02}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_regimes(p)

    def test_regime_of_boundaries(self):
        r = load_regimes()
        d = pd.to_datetime(["2020-03-13", "2020-03-16", "2021-04-30", "2021-05-03", "2023-11-03", "2023-11-06",
                            "2025-03-28", "2025-03-31"])
        self.assertEqual(list(regime_of(d, r)), ["allowed_pre2020", "ban_2020", "ban_2020", "constituents_only",
                                                 "constituents_only", "ban_2023", "ban_2023", "allowed_2025"])


class TargetRegimeTest(unittest.TestCase):
    def test_target_inside_regime(self):
        r = load_regimes()
        start = CAL.get_loc(pd.Timestamp("2020-03-16"))
        for h in (5, 22):
            # 타깃 t+1 ~ t+h: 마지막 날이 경계 전날이면 앞 구간, 첫날이 경계일이면 뒤 구간, 그 사이는 빈칸
            origins = CAL[[start - h - 1, start - h, start - 1, start]]
            self.assertEqual(list(target_regime(origins, CAL, h, r)), ["allowed_pre2020", "", "ban_2020", "ban_2020"])

    def test_outside_calendar(self):
        r = load_regimes()
        origins = pd.DatetimeIndex([CAL[-3], pd.Timestamp("2020-03-14")])  # 달력 끝 / 휴일(달력에 없음)
        self.assertEqual(list(target_regime(origins, CAL, 5, r)), ["", ""])


class RegimeTablesTest(unittest.TestCase):
    def test_summary_drops_straddling(self):
        r = load_regimes()
        days = CAL[(CAL >= "2020-01-01") & (CAL <= "2021-12-31")]
        panel = pd.DataFrame([(t, d, 5, m, q, 2 * q) for d in days for t in ("A", "B") for m, q in (("M1", 1.0), ("M2", 3.0))],
                             columns=["ticker", "origin_date", "horizon", "model", "qlike", "mse"])
        s, dropped = summary_by_regime(panel, CAL, r)
        self.assertEqual(s["regime"].unique().tolist(), ["allowed_pre2020", "ban_2020", "constituents_only"])
        self.assertEqual(dropped, {5: 2 * 2 * 4})  # 경계 2개 × 종목 2개 × 걸친 시점 h−1 = 4개
        m1 = s[s["model"] == "M1"]
        self.assertEqual(int(m1["n"].sum()) + dropped[5], 2 * len(days))
        self.assertTrue((s.loc[s["model"] == "M2", "qlike"] == 3.0).all())
        self.assertTrue((s["mse"] == 2 * s["qlike"]).all())
        self.assertEqual(s.loc[s["regime"] == "ban_2020", "rule"].iloc[0], "full_ban")

    def test_sensitivity_grouped_by_effective_date(self):
        r = load_regimes()
        events = pd.DataFrame({"event_id": [0, 1, 2], "effective": pd.to_datetime(["2020-06-26", "2020-12-11", "2021-06-11"])})
        es = pd.DataFrame([(e, "post", m, s) for e, s in ((0, 0.1), (1, 0.3), (2, -0.2)) for m in ("M1", "M2")],
                          columns=["event_id", "phase", "model", "sens"])
        es = es.assign(n=10, sum_E=10.0, sum_C=10.0, n_base=10, sum_E_base=10.0, sum_C_base=10.0)
        t = sensitivity_by_regime(es, events, r, B=20)
        self.assertEqual(t.columns[:2].tolist(), ["regime", "rule"])
        g = t[t["model"] == "M1"].set_index("regime")
        self.assertEqual(g.index.tolist(), ["ban_2020", "constituents_only"])
        self.assertEqual(g.loc["ban_2020", "n_events"], 2)
        self.assertAlmostEqual(g.loc["ban_2020", "sens"], 0.2)
        self.assertAlmostEqual(g.loc["constituents_only", "sens"], -0.2)
        self.assertTrue(np.isnan(g.loc["constituents_only", "ci_low"]))  # 편입일 1개면 신뢰구간 없음

    def test_sensitivity_empty(self):
        events = pd.DataFrame({"event_id": [0], "effective": pd.to_datetime(["2020-06-26"])})
        t = sensitivity_by_regime(pd.DataFrame(columns=["event_id", "phase", "model", "sens"]), events, load_regimes())
        self.assertTrue(t.empty)


if __name__ == "__main__":
    unittest.main()
