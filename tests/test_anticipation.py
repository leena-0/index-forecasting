"""−60영업일 경계 확인 단위 테스트 (합성 데이터, 이슈 #68).

    .venv/Scripts/python -m unittest
"""
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import anticipation as an

CAL = pd.bdate_range("2015-01-01", "2020-12-31")
TICKERS = ["A", "B", "K1", "K2", "K3"]


def features(jump_from=-40, size=1.0, event_ticker="A", a_date="2018-11-23"):
    f = pd.DataFrame([(t, d) for t in TICKERS for d in CAL], columns=["ticker", "date"])
    f["log_turnover"], f["is_member"] = -5.0, True
    a = CAL.get_loc(pd.Timestamp(a_date))
    up = (f["ticker"] == event_ticker) & (f["date"] >= CAL[a + jump_from])
    f.loc[up, "log_turnover"] += size
    f.loc[f["date"] >= "2018-10-01", "log_turnover"] += 0.3  # 시장 전체 변화는 빠져야 한다
    return f


def events(rows):
    return pd.DataFrame(rows, columns=["event_id", "ticker", "direction", "event_type", "a"])


class AnticipationTest(unittest.TestCase):
    def test_abnormal_turnover(self):
        a = CAL.get_loc(pd.Timestamp("2018-11-23"))
        at = an.abnormal_turnover(features(), events([(0, "A", "편입", "정기변경", a)]), CAL, "2020-01-01")
        self.assertEqual(at.index.tolist(), [0])
        self.assertAlmostEqual(at.loc[0, -41], 0.0)
        self.assertAlmostEqual(at.loc[0, -40], 1.0)
        self.assertAlmostEqual(at.loc[0, 19], 1.0)

    def test_cutoff_and_history(self):
        late = CAL.get_loc(pd.Timestamp("2019-12-20"))  # +19일이 2020년
        early = CAL.get_loc(pd.Timestamp("2015-06-01"))  # 추정 구간이 달력 시작 전
        ev = events([(0, "A", "편입", "정기변경", late), (1, "B", "편입", "정기변경", early)])
        self.assertTrue(an.abnormal_turnover(features(), ev, CAL, "2020-01-01").empty)

    def test_run_bins(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            f = features()
            f.to_parquet(tmp / "features.parquet")
            rows = []
            for k, (t, a_date) in enumerate([("A", "2018-11-23"), ("B", "2018-11-23")]):
                a = CAL.get_loc(pd.Timestamp(a_date))
                rows.append({"event_id": k, "ticker": t, "event_type": "정기변경", "direction": "편입",
                             "phase": "anticipation", "start": CAL[a - 60], "end": CAL[a - 1]})
            pd.DataFrame(rows).to_parquet(tmp / "event_phases.parquet")
            bins, counts = an.run(tmp, tmp / "out", B=50)
            g = bins[bins["group"] == "regular_inclusion"].set_index("start")
            self.assertEqual(counts["regular_inclusion"]["used"], 2)
            self.assertAlmostEqual(g.loc[-50, "mean"], 0.0)
            self.assertAlmostEqual(g.loc[-40, "mean"], 0.5)  # A만 +1
            self.assertTrue(np.isnan(g.loc[-40, "ci_low"]))  # 공지일이 하나라 신뢰구간 없음
            self.assertTrue((tmp / "out" / "daily.csv").exists())
        finally:
            shutil.rmtree(tmp)

    def test_cutoff_guard(self):
        with self.assertRaises(SystemExit):
            an.main(["--cutoff", "2021-01-01"])


if __name__ == "__main__":
    unittest.main()
