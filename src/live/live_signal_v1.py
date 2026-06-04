"""
Live ML signal engine.

Supports both numeric model classes:
    -1 = SELL
     0 = UNCLEAR
     1 = BUY

and string model classes:
    "SELL", "UNCLEAR", "BUY"
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def normalise_class_label(value) -> str:
    """
    Convert model class labels into BUY / SELL / UNCLEAR.

    Handles:
    - numeric labels: -1, 0, 1
    - string labels: SELL, UNCLEAR, BUY
    - lowercase variants
    """
    text = str(value).strip().upper()

    if text in {"-1", "SELL", "SHORT"}:
        return "SELL"

    if text in {"0", "UNCLEAR", "NEUTRAL", "SKIP"}:
        return "UNCLEAR"

    if text in {"1", "BUY", "LONG"}:
        return "BUY"

    return "UNKNOWN"


class LiveSignalEngine:
    def __init__(self, live_config_path: str | Path = "config/live.yaml") -> None:
        self.config = load_yaml(live_config_path)["live"]
        model_path = Path(self.config["model"]["model_path"])

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}. Run model preparation first."
            )

        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.feature_columns = bundle["feature_columns"]

        signal_config = self.config["signal"]
        self.buy_threshold = float(signal_config["buy_probability_threshold"])
        self.sell_threshold = float(signal_config["sell_probability_threshold"])
        self.max_unclear = float(signal_config["max_unclear_probability"])

    def predict(self, latest_features: pd.DataFrame) -> dict:
        missing = [column for column in self.feature_columns if column not in latest_features.columns]

        if missing:
            raise ValueError(f"Live features missing model columns: {missing[:20]}")

        x = latest_features[self.feature_columns]

        raw_prediction = self.model.predict(x)[0]
        prediction_label = normalise_class_label(raw_prediction)

        probabilities = self.model.predict_proba(x)[0]
        classes = list(self.model.classes_)

        prob_sell = 0.0
        prob_unclear = 0.0
        prob_buy = 0.0

        for index, class_value in enumerate(classes):
            label = normalise_class_label(class_value)

            if label == "SELL":
                prob_sell = float(probabilities[index])
            elif label == "UNCLEAR":
                prob_unclear = float(probabilities[index])
            elif label == "BUY":
                prob_buy = float(probabilities[index])

        direction = "SKIP"
        quality = max(prob_buy, prob_sell)

        if prob_unclear <= self.max_unclear:
            if prob_buy >= self.buy_threshold and prob_buy > prob_sell:
                direction = "BUY"
                quality = prob_buy
            elif prob_sell >= self.sell_threshold and prob_sell > prob_buy:
                direction = "SELL"
                quality = prob_sell

        if direction == "BUY":
            probability_edge = prob_buy - prob_sell
        elif direction == "SELL":
            probability_edge = prob_sell - prob_buy
        else:
            probability_edge = abs(prob_buy - prob_sell)

        return {
            "prediction": str(raw_prediction),
            "prediction_label": prediction_label,
            "direction": direction,
            "quality": float(quality),
            "probability_edge": float(probability_edge),
            "prob_buy": prob_buy,
            "prob_sell": prob_sell,
            "prob_unclear": prob_unclear,
            "buy_threshold": self.buy_threshold,
            "sell_threshold": self.sell_threshold,
            "max_unclear": self.max_unclear,
        }
