from __future__ import annotations

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


ROOT = Path(sys._MEIPASS) if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alphapulse.dashboard import WatchlistConfig, create_app
from alphapulse.local_server import serve_local
from alphapulse.storage import ForecastStore


def main() -> int:
    parser = argparse.ArgumentParser(description="Open the offline AlphaPulse dashboard.")
    parser.add_argument("--port", default=18765, type=int, help="Loopback port (default: 18765)")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("the port must be between 1 and 65535")
    config = ROOT / "config" / "watchlist.json"
    with TemporaryDirectory(prefix="alphapulse-demo-") as directory:
        data = Path(directory)
        store = ForecastStore(data / "sample.db")
        store.protect_dataset(sample=True)
        app = create_app(
            store, WatchlistConfig(config, data / "watchlist.json"), sample=True, schedule=False,
        )
        return serve_local(app, args.port, browser=True, sample=True, reuse=False)


if __name__ == "__main__":
    raise SystemExit(main())
