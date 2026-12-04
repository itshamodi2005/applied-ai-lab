import unittest
import numpy as np
from portfolio.tickets import TRAIN, HOLDOUT, train_model, route_ticket, evaluate
from portfolio.forecast import demo_data, backtest, forecast, mae


class TicketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = train_model()

    def test_examples_are_disjoint(self):
        self.assertFalse(set(sum(TRAIN.values(), [])) & set(sum(HOLDOUT.values(), [])))

    def test_known_ticket(self):
        result = route_ticket(self.model, "I forgot my password")
        self.assertEqual(result["suggested_queue"], "Account")
        self.assertAlmostEqual(sum(result["scores"].values()), 1)

    def test_manual_review(self):
        self.assertTrue(route_ticket(self.model, "unknown text", 1.0)["needs_review"])
        with self.assertRaises(ValueError):
            route_ticket(self.model, "  ")

    def test_evaluation_shape(self):
        result = evaluate(self.model)
        self.assertEqual(result["count"], 12)
        self.assertEqual(result["matrix"].shape, (4, 4))


class ForecastTests(unittest.TestCase):
    def test_forecast(self):
        predictions = forecast(demo_data(), 7)
        self.assertEqual(len(predictions), 7)
        self.assertTrue(np.all(np.isfinite(predictions) & (predictions >= 0)))

    def test_backtest(self):
        series = demo_data()
        result = backtest(series)
        self.assertEqual(len(result), 28)
        self.assertTrue(result.index.equals(series.index[-28:]))
        self.assertTrue(all(v >= 0 for v in mae(result).values()))

    def test_no_future_leakage(self):
        series = demo_data()
        original = backtest(series)
        changed = series.copy()
        changed.iloc[-28:] += 1000
        new = backtest(changed)
        np.testing.assert_allclose(original["ridge"].iloc[:7], new["ridge"].iloc[:7])
        np.testing.assert_allclose(original["seasonal_naive"].iloc[:7], new["seasonal_naive"].iloc[:7])


if __name__ == "__main__":
    unittest.main()
