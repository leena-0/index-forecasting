"""RQ2 두 전략의 공통 회계와 거래정지·재개 합성 사례."""

import unittest

import numpy as np
import pandas as pd

from src.rq2_portfolio import Portfolio, PortfolioError, adjusted_weights
from src.rq2_portfolio.preflight import classify_missing_returns


class PortfolioTest(unittest.TestCase):
    def test_adjustment_and_same_close_execution(self):
        base = {"000001": 0.5, "000002": 0.5}
        adjusted = adjusted_weights(base, {"000002"}, {"000001": 1.0, "000002": 2.0})
        self.assertAlmostEqual(adjusted["000001"], 2 / 3)
        self.assertAlmostEqual(adjusted["000002"], 1 / 3)
        unchanged = Portfolio()
        strategy = Portfolio()
        day1 = {"000001": 100.0, "000002": 100.0}
        self.assertAlmostEqual(unchanged.close(day1, target=base)["net_return"], 0)
        self.assertAlmostEqual(strategy.close(day1, target=adjusted)["net_return"], 0)
        day2 = {"000001": 110.0, "000002": 90.0}
        comparison = unchanged.close(day2)
        treatment = strategy.close(day2)
        self.assertAlmostEqual(comparison["net_return"], 0)
        self.assertAlmostEqual(treatment["net_return"], 1 / 30)
        self.assertAlmostEqual(sum(treatment["weights"].values()), 1)
        self.assertAlmostEqual(sum(comparison["weights"].values()), 1)

    def test_missing_new_prediction_uses_factor_one(self):
        base = {"000001": 0.7, "000002": 0.3}
        self.assertEqual(adjusted_weights(base, {"000002"}, {"000001": 1.0}), base)
        with self.assertRaisesRegex(PortfolioError, "중앙값"):
            adjusted_weights(base, {"000002"}, {})

    def test_halt_keeps_units_and_last_price_then_resume_revalues(self):
        portfolio = Portfolio()
        portfolio.close({"000001": 100.0, "000002": 100.0}, target={"000001": 0.5, "000002": 0.5})
        held = portfolio.units["000001"]
        frozen = portfolio.close(
            {"000001": None, "000002": 120.0},
            halted={"000001"},
            target={"000001": 0.8, "000002": 0.2},
        )
        self.assertAlmostEqual(frozen["gross_nav"], 1.1)
        self.assertNotIn("000001", frozen["trades"])
        self.assertEqual(portfolio.units["000001"], held)
        self.assertAlmostEqual(frozen["weights"]["000001"], 0.5 / 1.1)
        stale = portfolio.close({"000001": 999.0, "000002": 120.0}, halted={"000001"})
        self.assertAlmostEqual(stale["nav"], 1.1)
        resumed = portfolio.close({"000001": 80.0, "000002": 120.0})
        self.assertAlmostEqual(resumed["gross_nav"], 1.0)
        self.assertAlmostEqual(resumed["net_return"], 1.0 / 1.1 - 1)

    def test_cost_and_missing_price_checks(self):
        portfolio = Portfolio()
        first = portfolio.close({"000001": 100.0}, target={"000001": 1.0}, commission=0.01)
        self.assertGreater(first["cost"], 0)
        self.assertGreaterEqual(portfolio.cash, 0)
        self.assertAlmostEqual(sum(first["weights"].values()), 1)
        with self.assertRaisesRegex(PortfolioError, "당일 가격 행"):
            portfolio.close({})

    def test_continuous_merger_revalues_at_listing_close_without_trade(self):
        portfolio = Portfolio()
        portfolio.close({"old": 100.0}, target={"old": 1.0})
        portfolio.close({"old": None}, halted={"old"})
        bridge = portfolio.apply_merger_continuous(
            "old", "new", shares_per_old_share=0.5, old_raw_close=100.0,
            successor_raw_close=150.0, successor_adjusted_close=75.0)
        self.assertAlmostEqual(bridge["successor_value_at_listing_close"], 0.75)
        self.assertAlmostEqual(bridge["successor_adjusted_units_added"], 0.01)
        self.assertNotIn("old", portfolio.units)
        listing = portfolio.close({"new": 75.0})
        self.assertAlmostEqual(listing["net_return"], -0.25)
        self.assertEqual(listing["trades"], {})
        self.assertAlmostEqual(sum(listing["weights"].values()), 1)

    def test_continuous_merger_requires_old_holding_and_valid_prices(self):
        portfolio = Portfolio()
        with self.assertRaises(PortfolioError):
            portfolio.apply_merger_continuous(
                "old", "new", shares_per_old_share=0.5, old_raw_close=100,
                successor_raw_close=150, successor_adjusted_close=75)
        portfolio.close({"old": 100}, target={"old": 1.0})
        before = portfolio.units.copy()
        with self.assertRaises(PortfolioError):
            portfolio.apply_merger_continuous(
                "old", "new", shares_per_old_share=0.5, old_raw_close=0,
                successor_raw_close=150, successor_adjusted_close=75)
        self.assertEqual(portfolio.units, before)

    def test_continuous_merger_adds_to_existing_successor_holding(self):
        portfolio = Portfolio()
        portfolio.close({"old": 100.0, "new": 50.0}, target={"old": 0.5, "new": 0.5})
        prior_successor_units = portfolio.units["new"]
        bridge = portfolio.apply_merger_continuous(
            "old", "new", shares_per_old_share=0.5, old_raw_close=100.0,
            successor_raw_close=60.0, successor_adjusted_close=30.0)
        self.assertAlmostEqual(portfolio.units["new"],
                               prior_successor_units + bridge["successor_adjusted_units_added"])
        result = portfolio.close({"new": 30.0})
        self.assertAlmostEqual(result["nav"], 0.45)

    def test_price_audit_distinguishes_missing_close_from_reopen_return(self):
        dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
        members = pd.DataFrame({"date": dates, "ticker": "000001"})
        returns = members.assign(adjusted_close=[100.0, np.nan, 90.0],
                                 **{"return": [np.nan, np.nan, np.nan]})
        audit = classify_missing_returns(members, returns)
        self.assertEqual(audit["reason"].tolist(), [
            "first_price_observation", "valid_close_absent", "after_invalid_close"
        ])


if __name__ == "__main__":
    unittest.main()
