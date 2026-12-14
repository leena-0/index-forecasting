"""가격 결측 연속 구간과 재개 관측을 구분한다."""

import unittest

import pandas as pd

from src.rq2_portfolio.preflight import audit_price_gap_runs


class PriceGapRunTest(unittest.TestCase):
    def test_gap_and_resume_remain_accounting_review(self):
        days = pd.bdate_range("2024-01-02", periods=6)
        missing = pd.DataFrame({"date": [days[1], days[2], days[4]],
                                "ticker": ["000001"] * 3})
        members = pd.DataFrame({"date": days, "ticker": ["000001"] * 6})
        returns = pd.DataFrame({"date": days, "ticker": ["000001"] * 6,
                                "adjusted_close": [100.0, None, None, 110.0, None, 120.0],
                                "verified_action_type": ["", "", "", "split", "", ""],
                                "requires_holdings_rule": [False, False, False, True, False, False]})
        terminal = pd.DataFrame(columns=["ticker", "event_type", "settlement_status"])
        runs = audit_price_gap_runs(missing, members, returns, days, terminal)
        self.assertEqual(len(runs), 2)
        self.assertEqual(runs.loc[0, "member_missing_days"], 2)
        self.assertEqual(runs.loc[0, "next_valid_close_date"], days[3])
        self.assertEqual(runs.loc[0, "verified_actions_through_resume"], "split")
        self.assertEqual(runs.loc[0, "accounting_status"], "resume_and_action_review")
        self.assertEqual(runs.loc[1, "accounting_status"], "resume_review")

    def test_first_valid_close_inside_missing_return_run_is_resume(self):
        days = pd.bdate_range("2024-01-02", periods=4)
        missing = pd.DataFrame({"date": [days[1], days[2]], "ticker": ["000001"] * 2})
        members = pd.DataFrame({"date": days, "ticker": ["000001"] * 4})
        returns = pd.DataFrame({"date": days, "ticker": ["000001"] * 4,
                                "adjusted_close": [100.0, None, 110.0, 111.0],
                                "verified_action_type": [""] * 4,
                                "requires_holdings_rule": [False] * 4})
        terminal = pd.DataFrame(columns=["ticker", "event_type", "settlement_status"])
        run = audit_price_gap_runs(missing, members, returns, days, terminal).iloc[0]
        self.assertEqual(run["next_valid_close_date"], days[2])


if __name__ == "__main__":
    unittest.main()
