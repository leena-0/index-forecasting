"""합병 후 유가증권 종목 가격 수집 범위."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.rq2_portfolio.kospi_successors import required_kospi_keys


class KospiSuccessorTest(unittest.TestCase):
    def test_only_successors_absent_from_kosdaq_are_requested(self):
        with TemporaryDirectory() as directory:
            daily = Path(directory)
            dates = pd.bdate_range("2024-01-02", periods=4)
            pd.DataFrame({"ISU_CD": ["144510"]}).to_parquet(
                daily / "date=20240102.parquet", index=False)
            pd.DataFrame({"ISU_CD": ["123456"]}).to_parquet(
                daily / "date=20240103.parquet", index=False)
            audit = pd.DataFrame({"new_share_listing_date": dates[:2],
                                  "successor_ticker": ["144510", "068270"]})
            required = required_kospi_keys(audit, dates, daily, sessions_after_listing=2)
            self.assertEqual(list(required), list(dates[1:4]))
            self.assertTrue(all(tickers == {"068270"} for tickers in required.values()))


if __name__ == "__main__":
    unittest.main()
