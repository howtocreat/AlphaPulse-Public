from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from alphapulse.engine import (  # noqa: E402
    assert_paper_only,
    classify_realized_return,
    decide_paper_action,
    multiclass_brier_score,
    normalize_probabilities,
    synthesize_consensus,
)
from alphapulse.models import AgentOpinion, WatchlistItem  # noqa: E402
from alphapulse.pipeline import run_demo_hourly_tick  # noqa: E402
from alphapulse.storage import ForecastStore  # noqa: E402
from alphapulse.volatility import return_distribution  # noqa: E402


class AlphaPulseCoreTests(unittest.TestCase):
    def test_paper_only_guard_rejects_live_trading(self) -> None:
        assert_paper_only(False)
        with self.assertRaises(RuntimeError):
            assert_paper_only(True)

    def test_probability_normalization_sums_to_one(self) -> None:
        u, f, d = normalize_probabilities(60, 25, 15)
        self.assertAlmostEqual(u + f + d, 1.0, places=4)
        u0, f0, d0 = normalize_probabilities(0, 0, 0)
        self.assertAlmostEqual(u0 + f0 + d0, 1.0, places=4)

    def test_consensus_and_brier_calibration(self) -> None:
        opinions = [
            AgentOpinion("bull_researcher", 0.70, 0.20, 0.10, 0.80, "Strong earnings"),
            AgentOpinion("bear_risk_officer", 0.30, 0.40, 0.30, 0.60, "Macro headwind"),
        ]
        u, f, d = synthesize_consensus(opinions)
        self.assertGreater(u, d)
        action, weight = decide_paper_action(u, d)
        self.assertIn(action, {"PAPER_LONG", "HOLD_CASH", "PAPER_TRIM", "PAPER_EXIT"})
        self.assertGreaterEqual(weight, 0.0)
        self.assertEqual(decide_paper_action(0.32, 0.33), ("PAPER_TRIM", 0.0))

        perfect_score = multiclass_brier_score(1.0, 0.0, 0.0, classify_realized_return(2.1))
        poor_score = multiclass_brier_score(0.1, 0.2, 0.7, classify_realized_return(2.1))
        self.assertEqual(perfect_score, 0.0)
        self.assertGreater(poor_score, 1.0)

    def test_sqlite_roundtrip_via_demo_tick(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ForecastStore(Path(tmp) / "test.db")
            watchlist = [WatchlistItem("NVDA", "NVIDIA", "Semiconductors")]
            created = run_demo_hourly_tick(store, watchlist)
            self.assertEqual(len(created), 1)
            loaded = store.list_recent(limit=5)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].symbol, "NVDA")
            self.assertEqual(len(loaded[0].opinions), 3)

    def test_adaptive_volatility_can_emit_eligible_paper_targets(self) -> None:
        up, _, down = return_distribution(0.5, 1, 0.43).probabilities
        action, weight = decide_paper_action(up, down)
        self.assertEqual(action, "PAPER_LONG")
        self.assertAlmostEqual(weight, 0.05)
        self.assertEqual(decide_paper_action(down, up), ("PAPER_EXIT", 0))
        self.assertEqual(decide_paper_action(0.40, 0.10), ("HOLD_CASH", 0))


if __name__ == "__main__":
    unittest.main()
