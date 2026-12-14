"""주문일 종가와 거래 불가 종목 동결의 보유 여부를 점검한다."""

import unittest

import pandas as pd

from src.rq2_portfolio.holdings_screen import simulate_support
from src.rq2_portfolio.timing import Order


class HoldingsScreenTest(unittest.TestCase):
    def test_halted_holding_survives_target_removal_until_trade_resumes(self):
        days = pd.bdate_range("2024-01-02", periods=5)
        orders = [Order(days[0], days[1], days[2], "regular"),
                  Order(days[1], days[2], days[3], "regular"),
                  Order(days[2], days[3], days[4], "regular")]
        targets = {days[1]: {"000001"}, days[2]: {"000002"}, days[3]: {"000002"}}
        tradable = {days[1]: {"000001"}, days[2]: {"000002"},
                    days[3]: {"000001", "000002"}}
        events = {days[2]: {"000001"}, days[3]: {"000001"}}
        result = simulate_support(days, orders, targets, tradable, events)
        self.assertEqual(result["held_before_close"].tolist(), [True, True])
        self.assertEqual(result["held_after_close"].tolist(), [True, False])


if __name__ == "__main__":
    unittest.main()
