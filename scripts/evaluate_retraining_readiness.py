"""
Evaluate whether we have enough new live decisions to consider retraining.

This script does not retrain or replace the live model.
It protects us from changing the model based on too little live data.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


DATASET_PATH = Path("data/live/live_learning_decisions_dataset.csv")


MIN_DECISIONS = 500
MIN_TRADE_SIGNALS = 50
MIN_DAYS = 5


def main() -> None:
    if not DATASET_PATH.exists():
        raise SystemExit(
            f"Missing {DATASET_PATH}. Run scripts/build_live_learning_dataset.py first."
        )

    df = pd.read_csv(DATASET_PATH)
    df["decision_time_utc"] = pd.to_datetime(df["decision_time_utc"], utc=True)

    total_decisions = len(df)
    trade_signals = int(df["final_signal"].isin(["BUY", "SELL"]).sum())
    days = max(1, df["decision_time_utc"].dt.date.nunique())

    ready = (
        total_decisions >= MIN_DECISIONS
        and trade_signals >= MIN_TRADE_SIGNALS
        and days >= MIN_DAYS
    )

    print("=" * 80)
    print("Retraining readiness check")
    print("=" * 80)
    print(f"Total decisions:       {total_decisions} / {MIN_DECISIONS}")
    print(f"BUY/SELL signals:      {trade_signals} / {MIN_TRADE_SIGNALS}")
    print(f"Calendar days covered: {days} / {MIN_DAYS}")
    print("-" * 80)
    print(f"Ready to research retraining: {'YES' if ready else 'NO'}")
    print("=" * 80)

    if not ready:
        print("Keep collecting live decisions. Do not retrain/promote yet.")
    else:
        print("Enough data to start offline retraining research. Do not auto-replace live model.")


if __name__ == "__main__":
    main()
