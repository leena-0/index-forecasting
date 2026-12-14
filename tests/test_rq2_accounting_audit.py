"""검증된 수정종가 사건과 미해결 정산을 구분한다."""

import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.rq2_portfolio.core import PortfolioError
from src.rq2_portfolio.preflight import (
    audit_holdings_proxy_exposure,
    audit_terminal_exposure,
    classify_holdings_review,
)
from src.rq2_portfolio.settlement_audit import audit_merger_terms, settle_integer_shares


class AccountingAuditTest(unittest.TestCase):
    def test_merger_settlement_keeps_fractional_cash_exact(self):
        result = settle_integer_shares(3, "0.4023542", "106000")
        self.assertEqual(result.successor_shares, 1)
        self.assertEqual(result.fractional_share, Decimal("0.2070626"))
        self.assertEqual(result.fractional_cash, Decimal("21948.6356000"))

    def test_merger_settlement_rejects_synthetic_fractional_units(self):
        with self.assertRaises(PortfolioError):
            settle_integer_shares(0.5, "0.4023542", "106000")

    def test_holdings_review_prioritizes_observed_proxy_exposure(self):
        day = pd.Timestamp("2024-01-03")
        review = pd.DataFrame({"date": [day, day], "ticker": ["000001", "000002"],
                               "accounting_status": ["action_type_or_rule_pending"] * 2})
        weights = pd.DataFrame({"date": [day], "ticker": ["000002"],
                                "weight_before_return": [0.12],
                                "return_method": ["observed_daily_return"],
                                "anchor_date": [day]})
        audit = audit_holdings_proxy_exposure(review, weights)
        self.assertEqual(audit["ticker"].tolist(), ["000002", "000001"])
        self.assertEqual(audit["proxy_exposed"].tolist(), [True, False])

    def test_merger_cash_basis_uses_unadjusted_krx_listing_close(self):
        with TemporaryDirectory() as directory:
            day = pd.Timestamp("2024-01-03")
            pd.DataFrame({"ISU_CD": ["000001"], "TDD_CLSPRC": [5000]}).to_parquet(
                Path(directory) / "date=20240102.parquet", index=False)
            pd.DataFrame({"ISU_CD": ["000002"], "TDD_CLSPRC": [12345]}).to_parquet(
                Path(directory) / "date=20240103.parquet", index=False)
            exposure = pd.DataFrame({"ticker": ["000001"], "company": ["소멸회사"],
                                     "last_active_date": [pd.Timestamp("2024-01-02")],
                                     "proxy_weight_before_return": [0.01],
                                     "shares_per_old_share": [0.5],
                                     "exposure_priority": ["direct_exposure_needs_settlement"]})
            terms = pd.DataFrame({"old_ticker": ["000001"], "successor_ticker": ["000002"],
                                  "new_share_listing_date": [day],
                                  "fractional_cash_basis": ["successor_listing_close"],
                                  "source_url": ["https://example.org/merger"]})
            audit = audit_merger_terms(exposure, terms, Path(directory),
                                       old_daily_dir=Path(directory)).iloc[0]
            self.assertEqual(audit["successor_listing_close"], 12345)
            self.assertEqual(audit["settlement_price_status"], "listing_close_observed")
            self.assertEqual(audit["old_last_active_raw_close"], 5000)
            self.assertAlmostEqual(audit["continuous_entitlement_return"], 0.5 * 12345 / 5000 - 1)

    def test_merger_audit_finds_kospi_successor_when_kosdaq_file_lacks_row(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            kosdaq, kospi = root / "kosdaq", root / "kospi"
            kosdaq.mkdir()
            kospi.mkdir()
            day = pd.Timestamp("2024-01-12")
            pd.DataFrame({"ISU_CD": ["123456"], "TDD_CLSPRC": [100]}).to_parquet(
                kosdaq / "date=20240112.parquet", index=False)
            pd.DataFrame({"ISU_CD": ["068270"], "TDD_CLSPRC": [196900]}).to_parquet(
                kospi / "date=20240112.parquet", index=False)
            exposure = pd.DataFrame({"ticker": ["091990"], "company": ["셀트리온헬스케어"],
                                     "last_active_date": [pd.Timestamp("2023-12-15")],
                                     "proxy_weight_before_return": [0.01],
                                     "shares_per_old_share": [0.4492620],
                                     "exposure_priority": ["direct_exposure_needs_settlement"]})
            terms = pd.DataFrame({"old_ticker": ["091990"], "successor_ticker": ["068270"],
                                  "new_share_listing_date": [day],
                                  "fractional_cash_basis": ["successor_listing_close"],
                                  "source_url": ["https://example.org/merger"]})
            audit = audit_merger_terms(exposure, terms, [kosdaq, kospi]).iloc[0]
            self.assertEqual(audit["successor_listing_close"], 196900)
            self.assertEqual(audit["settlement_price_status"], "listing_close_observed")

    def test_only_continuous_validated_split_is_covered_by_synthetic_units(self):
        days = pd.bdate_range("2024-01-02", periods=3)
        review = pd.DataFrame({"date": days, "ticker": ["000001", "000002", "000003"],
                               "verified_action_type": ["bonus_issue", "stock_split", ""]})
        validation = pd.DataFrame({"event_date": days[:2], "ticker": ["000001", "000002"],
                                   "status": ["pass", "cross_gap_diagnostic_only"],
                                   "daily_return_eligible": [True, False], "source_url": ["a", "b"]})
        result = classify_holdings_review(review, validation)
        self.assertEqual(result["accounting_status"].tolist(),
                         ["synthetic_adjusted_units_covered", "synthetic_adjusted_units_cross_gap_covered",
                          "action_type_or_rule_pending"])

    def test_terminal_exposure_does_not_clear_prior_frozen_holdings(self):
        day = pd.Timestamp("2024-01-02")
        terminal = pd.DataFrame({"ticker": ["000001", "000002"], "last_active_date": [day, day]})
        members = pd.DataFrame({"date": [day], "ticker": ["000001"]})
        weights = pd.DataFrame({"date": [day], "ticker": ["000001"], "anchor_date": [day],
                                "weight_before_return": [0.1], "source_file": ["a.csv"],
                                "source_sha256": ["hash"]})
        result = audit_terminal_exposure(terminal, members, weights)
        self.assertEqual(result["exposure_priority"].tolist(),
                         ["direct_exposure_needs_settlement",
                          "no_direct_exposure_check_prior_frozen_holdings"])


if __name__ == "__main__":
    unittest.main()
