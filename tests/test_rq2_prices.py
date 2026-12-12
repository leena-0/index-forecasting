"""RQ2 수정종가 수익률과 출처별 보완 규칙."""
import unittest

import numpy as np
import pandas as pd

from src.rq2_prices.actions import triage_base_adjustments, validate_split_bonus
from src.rq2_prices.core import (
    adjusted_returns,
    combine_returns,
    normalize_ohlcv,
    validate_fallback,
)
from src.rq2_prices.corrections import apply_price_corrections


class Rq2PricesTest(unittest.TestCase):
    def test_base_adjustment_triage_does_not_infer_event_type(self):
        cases = pd.DataFrame({"ticker": ["000001"], "date": pd.to_datetime(["2023-12-27"]),
                              "close": [50.0], "raw_return": [-0.5], "base_price": [50.0],
                              "adjusted_return": [0.0], "krx_base_return": [0.0],
                              "base_adjustment": [True]})
        verified = pd.DataFrame(columns=["ticker", "event_date", "event_type", "status", "source_url"])
        result = triage_base_adjustments(cases, verified)
        self.assertEqual(result.classification_status.iloc[0], "needs_disclosure")
        self.assertTrue(pd.isna(result.verified_type.iloc[0]))
        self.assertEqual(result.calendar_hint.iloc[0], "late_december")
        self.assertEqual(result.review_priority.iloc[0], "large_reference_change")

    def test_split_bonus_validation_distinguishes_halt_gap(self):
        days = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
        events = pd.DataFrame([{"ticker": "000001", "company": "A", "event_type": "stock_split",
                                "event_date": "2024-01-04", "record_date": "2024-01-04",
                                "shares_after_per_before": 5, "source_url": "https://example.org"}])
        prices = pd.DataFrame({"ticker": "000001", "date": days,
                               "adjusted_close": [100, np.nan, 99]})
        krx = pd.DataFrame({"ticker": "000001", "date": days,
                            "close": [500, np.nan, 99], "base_price": [500, np.nan, 100]})
        result = validate_split_bonus(events, prices, krx, days)
        self.assertEqual(result.status.iloc[0], "cross_gap_diagnostic_only")
        self.assertFalse(result.daily_return_eligible.iloc[0])
        self.assertAlmostEqual(result.raw_cross_event_return.iloc[0], -0.802)
        self.assertAlmostEqual(result.adjusted_cross_event_return.iloc[0], -0.01)
        self.assertAlmostEqual(result.krx_base_return.iloc[0], -0.01)
        events.loc[0, "event_date"] = "2024-01-03"
        prices.loc[1, "adjusted_close"] = 99
        krx.loc[1, ["close", "base_price"]] = [99, 100]
        self.assertEqual(validate_split_bonus(events, prices, krx, days).status.iloc[0], "pass")

    def test_bonus_reference_factor_excludes_treasury_shares(self):
        days = pd.to_datetime(["2020-07-07", "2020-07-08"])
        events = pd.DataFrame([{"ticker": "145020", "company": "휴젤", "event_type": "bonus_issue",
                                "event_date": "2020-07-08", "record_date": "2020-07-09",
                                "shares_after_per_before": 3, "pre_issue_shares": 4319765,
                                "issued_shares": 8350370, "source_url": "https://example.org"}])
        prices = pd.DataFrame({"ticker": "145020", "date": days,
                               "adjusted_close": [177600, 176700]})
        krx = pd.DataFrame({"ticker": "145020", "date": days,
                            "close": [520800, 176700], "base_price": [520800, 177600]})
        result = validate_split_bonus(events, prices, krx, days)
        self.assertEqual(result.status.iloc[0], "pass")
        self.assertEqual(result.reference_factor_basis.iloc[0],
                         "issued_shares_over_total_pre_issue_shares")
        self.assertGreater(abs(result.implied_share_factor.iloc[0] / 3 - 1), 0.01)

    def test_price_correction_fixes_event_boundary_without_changing_raw(self):
        dates = pd.to_datetime(["2023-12-27", "2023-12-28", "2024-01-02"])
        prices = pd.DataFrame({"ticker": "425040", "date": dates,
                               "adjusted_close": [26500.0, 51600.0, 25100.0],
                               "volume": 1, "price_source": "pykrx_adjusted"})
        rules = pd.DataFrame([{"ticker": "425040", "start": "2023-12-28", "end": "2023-12-28",
                               "anchor_date": "2023-12-28", "expected_anchor_close": 51600,
                               "factor": 0.5, "reason": "verified bonus issue", "source_url": "https://example.org"}])
        corrected, audit = apply_price_corrections(prices, rules)
        self.assertEqual(prices.adjusted_close.tolist(), [26500, 51600, 25100])
        self.assertEqual(corrected.adjusted_close.tolist(), [26500, 25800, 25100])
        self.assertEqual(audit.rows.iloc[0], 1)
        returns = adjusted_returns(corrected, dates)
        self.assertAlmostEqual(returns.adjusted_return.iloc[1], 25800 / 26500 - 1)
        self.assertAlmostEqual(returns.adjusted_return.iloc[2], 25100 / 25800 - 1)
        self.assertEqual(returns.return_price_source.iloc[1], "pykrx_adjusted_corrected")
        self.assertEqual(returns.return_price_source.iloc[2], "pykrx_adjusted_corrected")
        rules.loc[0, "expected_anchor_close"] = 52000
        with self.assertRaisesRegex(ValueError, "재검증"):
            apply_price_corrections(prices, rules)

    def test_normalize_and_consecutive_returns(self):
        frame = pd.DataFrame({"종가": [100, 110, 120], "거래량": [10, 10, 10]},
                             index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-05"]))
        prices = normalize_ohlcv(frame, "000001")
        days = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
        result = adjusted_returns(prices, days)
        self.assertTrue(np.isnan(result.adjusted_return.iloc[0]))
        self.assertAlmostEqual(result.adjusted_return.iloc[1], 0.1)
        self.assertTrue(np.isnan(result.adjusted_return.iloc[2]))

    def test_fallback_requires_overlap_and_prefers_adjusted(self):
        days = pd.date_range("2024-01-01", periods=21)
        adjusted = pd.DataFrame({"ticker": "000001", "date": days,
                                 "price_source": "pykrx_adjusted", "adjusted_close": 100.0,
                                 "adjusted_return": [np.nan] + [0.01] * 20})
        adjusted.loc[10, "adjusted_return"] = np.nan
        adjusted.loc[10, "adjusted_close"] = np.nan
        krx = pd.DataFrame({"ticker": "000001", "date": days,
                            "krx_ret": [np.nan] + [np.log1p(0.01)] * 20,
                            "base_adjustment": False, "corp_action": False, "base_price_valid": True})
        eligibility = validate_fallback(adjusted, krx, min_overlap=19)
        self.assertTrue(eligibility.fallback_allowed.iloc[0])
        result = combine_returns(adjusted, krx, eligibility)
        self.assertEqual(result.source.iloc[10], "krx_base_price")
        self.assertAlmostEqual(result["return"].iloc[10], 0.01)
        self.assertEqual(result.source.iloc[11], "pykrx_adjusted")
        eligibility.loc[0, "fallback_allowed"] = False
        self.assertEqual(combine_returns(adjusted, krx, eligibility).source.iloc[10], "missing")
        eligibility.loc[0, "fallback_allowed"] = True
        krx.loc[10, "base_adjustment"] = True
        self.assertEqual(combine_returns(adjusted, krx, eligibility).source.iloc[10], "missing")

    def test_present_price_without_prior_return_is_not_fallback(self):
        days = pd.to_datetime(["2024-01-02", "2024-01-03"])
        adjusted = pd.DataFrame({"ticker": "000001", "date": days,
                                 "adjusted_close": [100.0, 101.0],
                                 "adjusted_return": [np.nan, 0.01],
                                 "price_source": "pykrx_adjusted"})
        krx = pd.DataFrame({"ticker": "000001", "date": days,
                            "krx_ret": np.log1p([0.02, 0.01]),
                            "base_price_valid": True, "base_adjustment": False,
                            "corp_action": False})
        eligibility = pd.DataFrame({"ticker": ["000001"], "fallback_allowed": [True]})
        result = combine_returns(adjusted, krx, eligibility)
        self.assertEqual(result.source.iloc[0], "missing")
        self.assertTrue(np.isnan(result["return"].iloc[0]))
        self.assertEqual(result.source.iloc[1], "pykrx_adjusted")

    def test_discrepancy_is_not_replaced_by_automatic_fallback(self):
        day = pd.Timestamp("2024-01-02")
        adjusted = pd.DataFrame({"ticker": ["000001"], "date": [day],
                                 "adjusted_close": [100.0], "adjusted_return": [0.2]})
        krx = pd.DataFrame({"ticker": ["000001"], "date": [day],
                            "krx_ret": [np.log1p(0.01)], "base_price_valid": [True],
                            "base_adjustment": [False], "corp_action": [False]})
        eligibility = pd.DataFrame({"ticker": ["000001"], "fallback_allowed": [True]})
        result = combine_returns(adjusted, krx, eligibility)
        self.assertEqual(result.source.iloc[0], "missing")
        self.assertEqual(result.quality_flag.iloc[0], "adjusted_krx_discrepancy")

    def test_large_discrepancy_requires_verified_override(self):
        day = pd.Timestamp("2024-01-02")
        adjusted = pd.DataFrame({"ticker": ["425040"], "date": [day], "adjusted_close": [100.0],
                                 "adjusted_return": [-0.5], "price_source": ["pykrx_adjusted"]})
        krx = pd.DataFrame({"ticker": ["425040"], "date": [day], "krx_ret": [np.log1p(-0.03)],
                            "base_price_valid": [True], "base_adjustment": [True], "corp_action": [True]})
        eligibility = pd.DataFrame({"ticker": ["425040"], "fallback_allowed": [False]})
        blocked = combine_returns(adjusted, krx, eligibility)
        self.assertEqual(blocked.source.iloc[0], "missing")
        self.assertEqual(blocked.quality_flag.iloc[0], "adjusted_krx_discrepancy")
        overrides = pd.DataFrame({"ticker": ["425040"], "date": [day],
                                  "reason": ["verified bonus issue"], "source_url": ["https://example.org/disclosure"]})
        repaired = combine_returns(adjusted, krx, eligibility, overrides)
        self.assertEqual(repaired.source.iloc[0], "krx_verified_override")
        self.assertAlmostEqual(repaired["return"].iloc[0], -0.03)


if __name__ == "__main__":
    unittest.main()
