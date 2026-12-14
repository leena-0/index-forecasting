"""원종가 정수 주식 매매와 단주 현금 지급 대기 회계."""

import unittest
from decimal import Decimal

import pandas as pd

from src.rq2_portfolio.core import PortfolioError
from src.rq2_portfolio.physical import IntegerPortfolio
from src.rq2_portfolio.timing import MergerEvent, TargetInput, regular_orders, run_pair


class PhysicalPortfolioTest(unittest.TestCase):
    def test_integer_merger_keeps_fractional_cash_unspendable_until_payment(self):
        portfolio = IntegerPortfolio(115650)
        portfolio.close({"old": 38550}, target={"old": 1.0})
        self.assertEqual(portfolio.shares["old"], 3)
        portfolio.close({"old": None}, halted={"old"})
        settlement = portfolio.apply_merger_integer(
            "old", "new", shares_per_old_share="0.4023542", successor_listing_close="106000")
        self.assertEqual(settlement["successor_shares"], 1)
        self.assertEqual(settlement["fractional_cash_receivable"], Decimal("21948.6356000"))
        listing = portfolio.close({"new": 106000})
        self.assertAlmostEqual(listing["nav"], 127948.6356)
        self.assertEqual(portfolio.cash, 0)
        self.assertEqual(portfolio.receivables["old"], Decimal("21948.6356000"))
        portfolio.pay_receivable("old")
        self.assertEqual(portfolio.cash, Decimal("21948.6356000"))
        self.assertEqual(portfolio.receivables, {})

    def test_integer_portfolio_rejects_fractional_initial_capital(self):
        with self.assertRaises(PortfolioError):
            IntegerPortfolio(1.5)

    def test_pair_auto_applies_merger_with_integer_positions(self):
        days = pd.bdate_range("2024-01-02", periods=5)
        order = regular_orders(days, 5, days[0])
        target = {days[1]: TargetInput({"old": 1.0},
                                        days[1].tz_localize("Asia/Seoul") + pd.Timedelta(hours=9))}
        prices = {days[0]: {"old": 100.0}, days[1]: {"old": 100.0},
                  days[2]: {"old": None}, days[3]: {"old": None, "new": 150.0},
                  days[4]: {"new": 150.0}}
        event = MergerEvent(days[3], "old", "new", 0.5, 100.0, 150.0)
        result = run_pair(days, prices, order, target, {days[0]: {}}, [],
                          halted_by_date={days[2]: {"old"}}, merger_events=[event],
                          initial_capital_won=300, price_basis="raw")
        self.assertEqual(result.loc[3, "merger_conversions_applied"], 2)
        self.assertAlmostEqual(result.loc[3, "baseline_nav"], 225.0)
        self.assertAlmostEqual(result.loc[3, "adjusted_nav"], 225.0)
        self.assertAlmostEqual(result.loc[3, "baseline_return"], -0.25)
        with self.assertRaisesRegex(PortfolioError, "raw 가격"):
            run_pair(days, prices, order, target, {days[0]: {}}, [],
                     halted_by_date={days[2]: {"old"}}, merger_events=[event],
                     initial_capital_won=300)


if __name__ == "__main__":
    unittest.main()
