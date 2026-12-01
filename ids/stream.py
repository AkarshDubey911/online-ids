"""Run a deterministic single-record-at-a-time prequential stream."""
import time
import pandas as pd
from .models import build_models, OnlineEvaluator
from .preprocessing import OnlinePreprocessor, is_attack


def run_stream(data: pd.DataFrame, selected=None, max_rows=5000, class_weight=3.0):
    models = build_models()
    if selected:
        models = {k: v for k, v in models.items() if k in selected}
    evaluators = OnlineEvaluator()
    preprocessors = {name: OnlinePreprocessor() for name in models}
    traffic, events = [], []
    counts = {"normal": 0, "attack": 0}
    for i, row in enumerate(data.iloc[:max_rows].to_dict(orient="records")):
        raw_y = row.get("Label", "BENIGN")
        y = is_attack(raw_y)
        counts["attack" if y else "normal"] += 1
        for name, model in models.items():
            start = time.perf_counter()
            x = preprocessors[name].encode(row)
            x = preprocessors[name].transform_then_learn(x)
            proba = model.predict_proba_one(x).get(True, 0.0)
            pred = model.predict_one(x)
            pred = bool(pred) if pred is not None else False
            latency = (time.perf_counter() - start) * 1000
            was_drift = evaluators.detectors[name].drift_detected
            evaluators.record(name, y, pred, proba, i + 1, latency)
            if evaluators.detectors[name].drift_detected and not was_drift:
                events.append({"record": i + 1, "model": name, "event": "ADWIN drift detected"})
            # Online cost-sensitive learning gives attacks greater influence.
            model.learn_one(x, y, w=class_weight if y else 1.0)
            traffic.append({"record": i + 1, "model": name, "label": str(raw_y),
                            "prediction": "ATTACK" if pred else "BENIGN", "confidence": proba})
    return pd.DataFrame(evaluators.rows), pd.DataFrame(traffic), pd.DataFrame(events), counts
