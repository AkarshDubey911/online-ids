"""Causal online preprocessing: safe parsing, deterministic categories, running scaling."""
import hashlib
import math
from river import preprocessing

LABELS = {"BENIGN", "BENIGN TRAFFIC", "NORMAL", "0"}


def is_attack(label) -> bool:
    return str(label).strip().upper() not in LABELS


class OnlinePreprocessor:
    """Replace missing/bad values, hash categories, and update mean/std incrementally."""
    def __init__(self):
        self.scaler = preprocessing.StandardScaler()
        self.numeric_keys: set[str] = set()

    @staticmethod
    def _category(value) -> float:
        digest = hashlib.blake2b(str(value).strip().lower().encode(), digest_size=4).digest()
        return int.from_bytes(digest, "big") / 2**32

    def encode(self, row: dict) -> dict[str, float]:
        result = {}
        for key, value in row.items():
            if key.lower() in {"label", "class", "attack"} or value is None:
                continue
            if isinstance(value, float) and not math.isfinite(value):
                continue
            try:
                result[str(key)] = float(value)
                self.numeric_keys.add(str(key))
            except (TypeError, ValueError):
                result[str(key)] = self._category(value)
        return result

    def transform_then_learn(self, x: dict[str, float]) -> dict[str, float]:
        """Scale with history available before this record; then update the scaler."""
        scaled = self.scaler.transform_one(x)
        self.scaler.learn_one(x)
        return {k: (v if math.isfinite(v) else 0.0) for k, v in scaled.items()}
