"""월말 PDF 비중을 가격수익률로만 drift하는 규칙."""

import unittest

import numpy as np
import pandas as pd

from src.rq2_portfolio.core import PortfolioError
from src.rq2_portfolio.price_drift import build_price_drift, start_of_day_weights


class PriceDriftTest(unittest.TestCase):
    def test_snapshot_weight_is_before_its_date_return(self):
        days = pd.bdate_range("2024-01-02", periods=3)
        snapshots = pd.DataFrame({"snapshot_date": [days[0], days[0], days[2], days[2]],
                                  "ticker": ["000001", "000002", "000001", "000002"],
                                  "equity_weight_pct": [60.0, 40.0, 50.0, 50.0]})
        returns = pd.DataFrame({"date": [days[0], days[0], days[1], days[1], days[2], days[2]],
                                "ticker": ["000001", "000002"] * 3,
                                "return": [0.10, 0.0, 0.0, 0.20, 0.0, 0.0]})
        daily, quality, missing = build_price_drift(snapshots, returns, days)
        first = daily[daily.date.eq(days[0])].set_index("ticker")
        self.assertAlmostEqual(first.loc["000001", "weight_before_return"], 0.6)
        self.assertAlmostEqual(first.loc["000001", "weight_after_return"], 0.66 / 1.06)
        second = daily[daily.date.eq(days[1])].set_index("ticker")
        self.assertAlmostEqual(second.loc["000001", "weight_before_return"], 0.66 / 1.06)
        third = daily[daily.date.eq(days[2])].set_index("ticker")
        self.assertAlmostEqual(third.loc["000001", "weight_before_return"], 0.5)
        self.assertTrue(quality.after_complete.all())
        self.assertFalse(quality.availability_verified.any())
        self.assertTrue(missing.empty)

    def test_start_of_day_weights_use_previous_close_valuation(self):
        # 주식수 10, 10 · 전일 종가 100, 100 · 당일 종가 110, 90 (PDF 시가총액 비중 55:45)
        snapshots = pd.DataFrame({"snapshot_date": ["2024-01-02"] * 2, "ticker": ["000001", "000002"],
                                  "valuation": [1000.0, 1000.0], "market_value": [1100.0, 900.0],
                                  "equity_weight_pct": [55.0, 45.0]})
        out = start_of_day_weights(snapshots).set_index("ticker")
        self.assertAlmostEqual(out.loc["000001", "equity_weight_pct"], 50.0)
        self.assertAlmostEqual(out.loc["000001", "close_weight_pct"], 55.0)
        # D일 수익률(+10%, −10%)을 반영하면 PDF의 시가총액 비중으로 돌아간다
        days = pd.bdate_range("2024-01-02", periods=1)
        returns = pd.DataFrame({"date": [days[0]] * 2, "ticker": ["000001", "000002"], "return": [0.10, -0.10]})
        daily, _, _ = build_price_drift(out.reset_index(), returns, days)
        after = daily.set_index("ticker").weight_after_return
        self.assertAlmostEqual(after["000001"], 0.55)

    def test_start_of_day_weights_rejects_missing_valuation(self):
        snapshots = pd.DataFrame({"snapshot_date": ["2024-01-02"], "ticker": ["000001"],
                                  "valuation": [np.nan], "equity_weight_pct": [100.0]})
        with self.assertRaises(PortfolioError):
            start_of_day_weights(snapshots)

    def test_missing_return_blocks_whole_day_until_next_snapshot(self):
        days = pd.bdate_range("2024-01-02", periods=4)
        snapshots = pd.DataFrame({"snapshot_date": [days[0], days[0], days[3], days[3]],
                                  "ticker": ["000001", "000002"] * 2,
                                  "equity_weight_pct": [60.0, 40.0, 50.0, 50.0]})
        returns = pd.DataFrame({"date": [d for d in days for _ in range(2)],
                                "ticker": ["000001", "000002"] * 4,
                                "return": [0.0, 0.0, np.nan, 0.0, 0.0, 0.0, 0.0, 0.0]})
        daily, quality, missing = build_price_drift(snapshots, returns, days)
        self.assertEqual(missing[["date", "ticker", "reason"]].to_dict("records"),
                         [{"date": days[1], "ticker": "000001", "reason": "return_missing"}])
        self.assertTrue(daily.loc[daily.date.eq(days[1]), "weight_after_return"].isna().all())
        self.assertTrue(daily.loc[daily.date.eq(days[2]), "weight_before_return"].isna().all())
        self.assertTrue(daily.loc[daily.date.eq(days[3]), "weight_before_return"].notna().all())
        self.assertEqual(quality.loc[2, "reason"], "prior_drift_incomplete")

    def test_krx_no_trade_carries_weight_and_resume_revalues_across_gap(self):
        days = pd.bdate_range("2024-01-02", periods=4)
        snapshots = pd.DataFrame({"snapshot_date": [days[0], days[0]],
                                  "ticker": ["000001", "000002"],
                                  "equity_weight_pct": [50.0, 50.0]})
        returns = pd.DataFrame({"date": [d for d in days for _ in range(2)],
                                "ticker": ["000001", "000002"] * 4,
                                "return": [0.0, 0.0, np.nan, 0.0, np.nan, 0.0, 0.0, 0.0],
                                "adjusted_close": [100.0, 100.0, np.nan, 100.0,
                                                   120.0, 100.0, 120.0, 100.0]})
        evidence = pd.DataFrame({"date": [days[1]], "ticker": ["000001"],
                                 "evidence_status": ["no_trade_observed"]})
        daily, quality, missing = build_price_drift(snapshots, returns, days,
                                                    no_trade_evidence=evidence)
        self.assertTrue(missing.empty)
        self.assertEqual(int(quality["no_trade_carried"].sum()), 1)
        self.assertEqual(int(quality["cross_gap_revalued"].sum()), 1)
        resumed = daily[daily.date.eq(days[2])].set_index("ticker")
        self.assertAlmostEqual(resumed.loc["000001", "weight_after_return"], 1.2 / 2.2)

    def test_resume_stays_unresolved_if_any_intervening_day_lacks_no_trade_evidence(self):
        days = pd.bdate_range("2024-01-02", periods=4)
        snapshots = pd.DataFrame({"snapshot_date": [days[0]], "ticker": ["000001"],
                                  "equity_weight_pct": [100.0]})
        returns = pd.DataFrame({"date": days, "ticker": ["000001"] * 4,
                                "return": [0.0, np.nan, np.nan, np.nan],
                                "adjusted_close": [100.0, np.nan, np.nan, 120.0]})
        evidence = pd.DataFrame({"date": [days[1]], "ticker": ["000001"],
                                 "evidence_status": ["no_trade_observed"]})
        _, quality, missing = build_price_drift(snapshots, returns, days,
                                                no_trade_evidence=evidence)
        self.assertFalse(quality.loc[2, "after_complete"])
        self.assertFalse(quality.loc[3, "before_complete"])
        self.assertEqual(missing.loc[0, "date"], days[2])


if __name__ == "__main__":
    unittest.main()
