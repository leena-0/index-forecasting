"""KRX 무거래 근거는 거래량과 시가·고가·저가를 함께 요구한다."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.rq2_portfolio.krx_evidence import load_no_trade_evidence


class KrxEvidenceTest(unittest.TestCase):
    def test_distinguishes_no_trade_from_traded_and_absent_row(self):
        date = pd.Timestamp("2024-01-02")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "date=20240102.parquet"
            pd.DataFrame({"ISU_CD": ["000001", "000002"], "TDD_CLSPRC": [100, 110],
                          "TDD_OPNPRC": [0, 100], "TDD_HGPRC": [0, 110],
                          "TDD_LWPRC": [0, 99], "ACC_TRDVOL": [0, 1000]}).to_parquet(path)
            keys = pd.DataFrame({"date": [date] * 3,
                                 "ticker": ["000001", "000002", "000003"]})
            result = load_no_trade_evidence(keys, Path(directory))
        self.assertEqual(result["evidence_status"].tolist(),
                         ["no_trade_observed", "traded", "krx_row_absent"])


if __name__ == "__main__":
    unittest.main()
