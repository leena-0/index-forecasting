import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.rq2_portfolio.backtest import run
from src.rq2_portfolio.benchmark import run_benchmark
from src.rq2_portfolio.metrics import event_dates, prepare_daily, summarize


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.dates = pd.bdate_range("2020-01-01", periods=5)
        self.prices = {d: {"A": 100.0 * 1.01 ** i, "B": 50.0 * 0.99 ** i} for i, d in enumerate(self.dates)}

    def test_return_uses_weights_set_at_previous_close(self):
        weights = {d: {"A": 0.5, "B": 0.5} for d in self.dates}
        weights[self.dates[3]] = {"A": 1.0}
        bench = run_benchmark(self.dates, self.prices, weights, start_return_date=self.dates[1])
        np.testing.assert_allclose(bench.benchmark_return.iloc[0], 0.5 * 0.01 + 0.5 * -0.01)
        # 3일째 수익률은 2일째 종가에 A 100%로 맞춘 보유에서 나온다.
        np.testing.assert_allclose(bench.benchmark_return.iloc[2], 0.01)

    def test_halted_target_is_frozen_not_sold(self):
        prices = {d: dict(p) for d, p in self.prices.items()}
        prices[self.dates[2]]["B"] = None
        weights = {d: {"A": 0.5, "B": 0.5} for d in self.dates}
        bench = run_benchmark(self.dates, prices, weights, start_return_date=self.dates[1],
                              halted_by_date={self.dates[2]: {"B"}})
        # B는 정지일에 직전 가격으로 평가된다.
        np.testing.assert_allclose(bench.benchmark_return.iloc[1], 0.5 * 0.01)
        self.assertTrue(np.isfinite(bench.benchmark_return).all())


class MetricsTest(unittest.TestCase):
    def test_summary_definitions(self):
        dates = pd.bdate_range("2020-01-01", periods=4)
        daily = pd.DataFrame({
            "date": dates,
            "baseline_nav": [1.0, 1.01, 0.9999, 1.009899],
            "adjusted_nav": [1.0, 1.02, 1.0098, 1.019898],
            "baseline_return": [0.0, 0.01, -0.01, 0.01],
            "adjusted_return": [0.0, 0.02, -0.01, 0.01],
            "baseline_cost": [0.0, 0.0, 0.0, 0.0],
            "adjusted_cost": [0.0, 0.0, 0.0, 0.0],
            "baseline_turnover": [0.0, 0.2, 0.0, 0.0],
            "adjusted_turnover": [0.0, 0.4, 0.0, 0.0],
            "weight_gap": [0.0, 0.1, 0.1, 0.1],
        })
        bench = pd.DataFrame({"date": dates, "benchmark_return": [0.0, 0.01, -0.01, 0.01]})
        frame = prepare_daily(daily)
        out = summarize(frame, bench, dates, first_trade_date=pd.Timestamp("2019-12-31"),
                        horizon=5)
        self.assertAlmostEqual(out["net_vol_baseline"], daily.baseline_return.std() * np.sqrt(252))
        self.assertAlmostEqual(out["net_te_baseline"], 0.0)
        self.assertAlmostEqual(out["net_te_adjusted"],
                               (daily.adjusted_return - bench.benchmark_return).std() * np.sqrt(252))
        # 한쪽 회전율 = ½ Σ|거래|, 연율 = 합 / (일수/252)
        self.assertAlmostEqual(out["turnover_annual_extra"], (0.2 - 0.1) / (4 / 252))
        self.assertAlmostEqual(out["weight_gap_mean"], 0.075)
        self.assertGreater(out["risk_dm_mean_diff"], 0)  # A안 제곱 수익률이 더 큼

    def test_risk_dm_matches_rq1_dm(self):
        from src.evaluate.compare import dm_test
        from src.rq2_portfolio.metrics import risk_dm_test
        rng = np.random.default_rng(0)
        a, b = rng.normal(0, 0.01, 300), rng.normal(0, 0.012, 300)
        mine = risk_dm_test(a, b, lag=4)
        ref = dm_test(a ** 2, b ** 2, h=5)  # RQ1 dm_test의 시차 = h − 1
        self.assertAlmostEqual(mine["stat"], ref["stat"])
        self.assertLess(mine["stat"], 0)

    def test_cost_rate_uses_pre_trade_value(self):
        daily = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=2), "baseline_nav": [1.0, 0.99],
                              "adjusted_nav": [1.0, 0.99], "baseline_return": [0.0, -0.01],
                              "adjusted_return": [0.0, -0.01], "baseline_cost": [0.0, 0.01],
                              "adjusted_cost": [0.0, 0.01], "baseline_turnover": [0.0, 1.0],
                              "adjusted_turnover": [0.0, 1.0]})
        frame = prepare_daily(daily)
        self.assertAlmostEqual(frame.baseline_cost_rate.iloc[1], 0.01)
        self.assertAlmostEqual(frame.baseline_gross_return.iloc[1], 0.0)

    def test_event_dates_window(self):
        calendar = pd.bdate_range("2020-01-01", periods=30)
        window = event_dates(calendar, [calendar[5], pd.Timestamp("2019-01-01")], length=3)
        self.assertEqual(list(window), list(calendar[5:8]))


class TestPeriodGuard(unittest.TestCase):
    def test_test_period_requires_final(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs").mkdir()
            (root / "configs/rq2.yaml").write_text("final: false\nevent_window_days: 22\ncommission: {base: 0.0}\n")
            with self.assertRaises(SystemExit):
                run(root, "test")


if __name__ == "__main__":
    unittest.main()
