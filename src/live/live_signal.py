"""
Candidate B live signal wrapper.

Keeps the existing v1 ML signal engine, then adds Candidate B rule:

If selected BUY/SELL quality is below 0.67,
require context_edge >= -10.

BUY context_edge  = buy_context_quality_score  - sell_context_quality_score
SELL context_edge = sell_context_quality_score - buy_context_quality_score
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.live.live_signal_v1 import LiveSignalEngine as V1LiveSignalEngine


class LiveSignalEngine(V1LiveSignalEngine):
    def __init__(self, live_config_path: str | Path = "config/live.yaml") -> None:
        super().__init__(live_config_path)

        signal_config = self.config["signal"]
        weak_filter = signal_config.get("weak_quality_context_filter", {}) or {}

        self.weak_context_filter_enabled = bool(weak_filter.get("enabled", True))
        self.weak_quality_ceiling = float(weak_filter.get("weak_quality_ceiling", 0.67))
        self.min_context_edge = float(weak_filter.get("min_context_edge", -10.0))

    def _context_values(self, latest_features: pd.DataFrame, direction: str) -> dict:
        row = latest_features.iloc[-1]

        buy_context = float(row.get("buy_context_quality_score", 0.0))
        sell_context = float(row.get("sell_context_quality_score", 0.0))

        if direction == "BUY":
            direction_context = buy_context
            opposite_context = sell_context
        elif direction == "SELL":
            direction_context = sell_context
            opposite_context = buy_context
        else:
            direction_context = 0.0
            opposite_context = 0.0

        return {
            "buy_context_quality_score": buy_context,
            "sell_context_quality_score": sell_context,
            "direction_context": direction_context,
            "opposite_context": opposite_context,
            "context_edge": direction_context - opposite_context,
        }

    def predict(self, latest_features: pd.DataFrame) -> dict:
        signal = super().predict(latest_features)

        direction = str(signal.get("direction", "SKIP"))
        quality = float(signal.get("quality", 0.0))

        context = self._context_values(latest_features, direction)

        passed = True
        reason = "no directional trade"

        if self.weak_context_filter_enabled and direction in {"BUY", "SELL"}:
            if quality >= self.weak_quality_ceiling:
                reason = f"quality {quality:.3f} >= weak ceiling {self.weak_quality_ceiling:.2f}"
            elif context["context_edge"] >= self.min_context_edge:
                reason = (
                    f"allowed: weak quality {quality:.3f}; "
                    f"context edge {context['context_edge']:.2f} >= {self.min_context_edge:.2f}"
                )
            else:
                passed = False
                reason = (
                    f"blocked: weak quality {quality:.3f}; "
                    f"context edge {context['context_edge']:.2f} < {self.min_context_edge:.2f}"
                )
                signal["direction"] = "SKIP"

        signal.update({
            "weak_context_filter_enabled": self.weak_context_filter_enabled,
            "weak_quality_ceiling": self.weak_quality_ceiling,
            "min_context_edge": self.min_context_edge,
            "candidate_b_filter_passed": passed,
            "candidate_b_filter_reason": reason,
            **context,
        })

        return signal
