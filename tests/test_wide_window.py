"""±250영업일 윈도우 견고성 단위 테스트 (합성 데이터, 이슈 #68).

    .venv/Scripts/python -m unittest
"""
import math
import unittest

import numpy as np
import pandas as pd

from src.evaluate.wide_window import wide_phases, wide_select, wide_sensitivity
from src.pipeline.windows import event_phases

CAL = pd.bdate_range("2015-01-01", "2024-12-31")
CFG = {"baseline": {"anchor": "announce", "range": [-120, -61]}, "anticipation": {"anchor": "announce", "range": [-60, -1]},
       "short_shock": {"anchor": "effective", "range": [0, 21]}, "post": {"anchor": "effective", "range": [22, 120]}}
SPLIT = {"train_end": "2021-12-31", "val_end": "2023-12-31"}
TICKERS = ["A", "B", "C", "D", "K1", "K2"]
# (event_id, ticker, 공지일, 적용일): A는 두 이벤트가 ±250 안, B는 사용, C는 테스트 전 시작, D는 as_of 이후까지
EVENTS = [(0, "A", "2022-05-20", "2022-06-10"), (1, "A", "2023-02-17", "2023-03-10"), (2, "B", "2022-05-20", "2022-06-10"),
          (3, "C", "2020-05-22", "2020-06-12"), (4, "D", "2024-05-24", "2024-06-14")]


def make_phases():
    ev = pd.DataFrame(EVENTS, columns=["event_id", "ticker", "announce_date", "effective_date"])
    for c in ("announce_date", "effective_date"):
        ev[c] = pd.to_datetime(ev[c])
    ev = ev.assign(event_type="정기변경", direction="편입", announce_source="file")
    prices = pd.concat([pd.DataFrame({"date": CAL, "ticker": t}) for t in TICKERS])
    return event_phases(ev, CAL, prices, CFG, SPLIT)


class WideWindowTest(unittest.TestCase):
    def setUp(self):
        self.ph = make_phases()

    def test_phases_and_overlap(self):
        w = wide_phases(self.ph, CAL).set_index(["event_id", "phase"])
        i = CAL.get_loc(pd.Timestamp("2022-06-10"))
        self.assertEqual(w.loc[(2, "baseline"), "start"], CAL[i - 250])
        self.assertEqual(w.loc[(2, "baseline"), "end"], CAL[i - 1])
        self.assertEqual(w.loc[(2, "post"), "start"], CAL[i])
        self.assertEqual(w.loc[(2, "post"), "end"], CAL[i + 249])
        overlap = w.xs("baseline", level="phase")["baseline_overlaps_prev"]
        self.assertEqual(overlap.to_dict(), {0: True, 1: True, 2: False, 3: False, 4: False})
        self.assertFalse(w.loc[(4, "post"), "complete"])

    def test_select(self):
        ev = wide_select(wide_phases(self.ph, CAL), CAL).set_index("event_id")
        self.assertEqual(ev.loc[2, "excluded"], "")
        self.assertEqual(ev.loc[3, "excluded"], "테스트 기간 전에 시작")
        self.assertTrue(ev.loc[4, "excluded"].startswith("달력 밖"))
        self.assertEqual(ev.loc[2, "window"], 2021)

    def test_sensitivity(self):
        h = 5
        days = CAL[CAL.year >= 2020]
        first_post = CAL[CAL.get_loc(pd.Timestamp("2022-06-10")) - 1]  # 타깃이 적용일부터 시작하는 첫 예측 시점
        panel = pd.DataFrame([(t, d) for d in days for t in TICKERS], columns=["ticker", "origin_date"])
        panel = panel.assign(model="M", qlike=np.where((panel["ticker"] == "B") & (panel["origin_date"] >= first_post),
                                                       2.0, 1.0))
        members = pd.DataFrame([(d, t) for d in days for t in TICKERS], columns=["date", "ticker"])
        sens, use = wide_sensitivity(panel, members, self.ph, CAL, h, B=20)
        self.assertEqual(sens["phase"].tolist(), ["post"])
        self.assertEqual(int(sens["n_events"].iloc[0]), 1)
        self.assertAlmostEqual(sens["sens"].iloc[0], math.log(2.0))
        reasons = use[use["phase"] == "post"].set_index("event_id")["reason"]
        self.assertEqual(reasons[2], "")
        self.assertTrue(reasons[0].startswith("기준 구간이 같은 종목"))
        self.assertEqual(reasons[3], "테스트 기간 전에 시작")

    def test_short_post_is_excluded(self):
        h = 5
        days = CAL[(CAL.year >= 2020) & (CAL <= "2022-09-30")]  # 비교 구간 예측이 절반에 못 미침
        panel = pd.DataFrame([(t, d) for d in days for t in TICKERS], columns=["ticker", "origin_date"]).assign(
            model="M", qlike=1.0)
        members = pd.DataFrame([(d, t) for d in days for t in TICKERS], columns=["date", "ticker"])
        sens, use = wide_sensitivity(panel, members, self.ph, CAL, h, B=20)
        self.assertTrue(sens.empty)
        self.assertEqual(use.set_index(["event_id", "phase"]).loc[(2, "post"), "reason"], "비교 구간 예측 비율 부족")


if __name__ == "__main__":
    unittest.main()
