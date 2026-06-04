"""
Build a live-learning dataset from logged M5 decisions.

This does not retrain or change the live model.
It prepares evidence for future v4/v5 research.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


DECISIONS_PATH = Path("logs/live_m5_decisions.csv")
OUTPUT_PATH = Path("data/live/live_learning_decisions_dataset.csv")
REPORT_PATH = Path("data/reports/live_learning_dataset_summary.json")


def main() -> None:
    if not DECISIONS_PATH.exists():
        raise SystemExit(f"No decision log found yet: {DECISIONS_PATH}")

    decisions = pd.read_csv(DECISIONS_PATH)
    decisions["decision_time_utc"] = pd.to_datetime(decisions["decision_time_utc"], utc=True)

    decisions = decisions.sort_values("decision_time_utc").drop_duplicates(
        subset=["decision_time_utc", "symbol"],
        keep="last",
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    decisions.to_csv(OUTPUT_PATH, index=False)

    summary = {
        "rows": int(len(decisions)),
        "start": str(decisions["decision_time_utc"].min()) if len(decisions) else None,
        "end": str(decisions["decision_time_utc"].max()) if len(decisions) else None,
        "signals": decisions["final_signal"].value_counts(dropna=False).to_dict(),
        "ml_bias": decisions["ml_bias"].value_counts(dropna=False).to_dict(),
        "good_hour_true": int((decisions["good_hour"] == True).sum()) if "good_hour" in decisions else 0,
        "output": str(OUTPUT_PATH),
    }

    pd.Series(summary).to_json(REPORT_PATH, indent=2)

    print("Live-learning dataset built.")
    print(summary)


if __name__ == "__main__":
    main()
