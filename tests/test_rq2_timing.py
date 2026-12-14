"""RQ2 정보·체결 시점과 120거래일 조정 기간."""

import unittest

import pandas as pd

from src.rq2_portfolio import PortfolioError
from src.rq2_portfolio.timing import (
    Entry,
    TargetInput,
    active_entries,
    combine_orders,
    entry_order,
    regular_orders,
    run_pair,
)


class TimingTest(unittest.TestCase):
    def test_regular_order_effect_begins_two_sessions_after_signal(self):
        days = pd.bdate_range("2024-01-02", periods=8)
        orders = regular_orders(days, 5, days[0])
        self.assertEqual([(o.signal_date, o.execution_date, o.return_start_date) for o in orders],
                         [(days[0], days[1], days[2]), (days[5], days[6], days[7])])

    def test_entry_order_precedes_first_day_and_uses_prior_signal(self):
        days = pd.bdate_range("2024-01-02", periods=7)
        entry = Entry("000002", days[2])
        first_day = entry_order(days, entry, known_date=days[0])
        self.assertEqual((first_day.signal_date, first_day.execution_date, first_day.return_start_date),
                         (days[0], days[1], days[2]))
        with self.assertRaisesRegex(PortfolioError, "공지"):
            entry_order(days, entry, known_date=days[1])
        combined = combine_orders(regular_orders(days, 5, days[0]), [first_day])
        self.assertEqual(len(combined), 1)
        self.assertEqual(combined[0].kind, "entry")

    def test_adjustment_is_active_exactly_120_trading_days(self):
        days = pd.bdate_range("2024-01-02", periods=124)
        entry = Entry("000002", days[2])
        self.assertEqual(active_entries(days, [entry], days[121]), {"000002"})
        self.assertEqual(active_entries(days, [entry], days[122]), set())

    def test_pair_uses_same_close_and_only_next_day_return_differs(self):
        days = pd.bdate_range("2024-01-02", periods=7)
        entry = Entry("000002", days[2])
        orders = combine_orders(regular_orders(days, 5, days[0]),
                                [entry_order(days, entry, known_date=days[0])])
        base = {"000001": 0.5, "000002": 0.5}
        known = days[1].tz_localize("Asia/Seoul") + pd.Timedelta(hours=9)
        target = {days[1]: TargetInput(base, known)}
        volatility = {days[0]: {"000001": 1.0, "000002": 2.0}}
        prices = {day: {"000001": 100.0, "000002": 100.0} for day in days}
        prices[days[2]] = {"000001": 110.0, "000002": 90.0}
        for day in days[3:]:
            prices[day] = prices[days[2]]
        result = run_pair(days, prices, orders, target, volatility, [entry])
        self.assertAlmostEqual(result.loc[1, "baseline_return"], 0)
        self.assertAlmostEqual(result.loc[1, "adjusted_return"], 0)
        self.assertAlmostEqual(result.loc[2, "baseline_return"], 0)
        self.assertAlmostEqual(result.loc[2, "adjusted_return"], 1 / 30)
        self.assertEqual(result.loc[1, "order_kind"], "entry")
        late = {days[1]: TargetInput(base, days[1].tz_localize("Asia/Seoul") + pd.Timedelta(hours=16))}
        with self.assertRaisesRegex(PortfolioError, "종가 전에 공개"):
            run_pair(days, prices, orders, late, volatility, [entry])
        at_close = {days[1]: TargetInput(base, days[1].tz_localize("Asia/Seoul") + pd.Timedelta(hours=15, minutes=30))}
        with self.assertRaisesRegex(PortfolioError, "종가 전에 공개"):
            run_pair(days, prices, orders, at_close, volatility, [entry])


if __name__ == "__main__":
    unittest.main()
