"""편입 첫날 주문에 사용할 수 있는 PDF 날짜와 비중 열을 확인한다."""

import unittest

import pandas as pd

from src.rq2_portfolio.event_pdf import audit_first_day_weights
from src.rq2_portfolio.price_drift import build_price_drift


class FirstDayPdfAuditTest(unittest.TestCase):
    def test_a_close_uses_a_pdf_before_return_and_never_b_pdf(self):
        days = pd.bdate_range("2024-01-02", periods=3)
        snapshots = pd.DataFrame({"snapshot_date": [days[1], days[1], days[2], days[2]],
                                  "ticker": ["000001", "000002"] * 2,
                                  "equity_weight_pct": [80.0, 20.0, 40.0, 60.0],
                                  "source_file": ["A.csv"] * 2 + ["B.csv"] * 2,
                                  "source_sha256": ["A"] * 2 + ["B"] * 2})
        returns = pd.DataFrame({"date": [days[1], days[1], days[2], days[2]],
                                "ticker": ["000001", "000002"] * 2,
                                "return": [0.0, 1.0, 0.0, 0.0]})
        daily, _, _ = build_price_drift(snapshots, returns, days)
        transitions = pd.DataFrame({"effective_date": [days[2]], "added_count": [1],
                                    "removed_count": [1], "added": ["000002"]})
        audit = audit_first_day_weights(transitions, days, daily).iloc[0]
        self.assertEqual(audit["weight_date"], days[1])
        self.assertEqual(audit["weight_column"], "weight_before_return")
        self.assertEqual(audit["source_file"], "A.csv")
        self.assertAlmostEqual(audit["new_ticker_weight_in_A"], 0.2)

    def test_first_day_candidate_requires_prior_notice_and_a_pdf_weight(self):
        days = pd.bdate_range("2024-01-02", periods=5)
        snapshots = pd.DataFrame({"snapshot_date": [days[3], days[3], days[4], days[4]],
                                  "ticker": ["000001", "000002"] * 2,
                                  "equity_weight_pct": [80.0, 20.0, 40.0, 60.0],
                                  "source_file": ["A.csv"] * 2 + ["B.csv"] * 2,
                                  "source_sha256": ["A"] * 2 + ["B"] * 2})
        returns = pd.DataFrame({"date": [days[3], days[3], days[4], days[4]],
                                "ticker": ["000001", "000002"] * 2,
                                "return": [0.0] * 4})
        daily, _, _ = build_price_drift(snapshots, returns, days)
        transitions = pd.DataFrame({"effective_date": [days[4]], "added_count": [1],
                                    "removed_count": [1], "added": ["000002"]})
        notice = pd.DataFrame({"변경적용일": [days[4]], "공지일": [days[2]],
                               "링크": ["https://example.org/notice"]})
        audit = audit_first_day_weights(transitions, days, daily, notice).iloc[0]
        self.assertEqual(audit["signal_date"], days[2])
        self.assertTrue(audit["notice_known_by_signal"])
        self.assertTrue(audit["first_day_adjustment_candidate"])
        self.assertEqual(audit["notice_source_url"], "https://example.org/notice")

        notice.loc[0, "공지일"] = days[3]
        late = audit_first_day_weights(transitions, days, daily, notice).iloc[0]
        self.assertFalse(late["notice_known_by_signal"])
        self.assertFalse(late["first_day_adjustment_candidate"])

        transitions.loc[0, "added"] = "000003"
        absent = audit_first_day_weights(transitions, days, daily, notice).iloc[0]
        self.assertFalse(absent["first_day_adjustment_candidate"])


if __name__ == "__main__":
    unittest.main()
