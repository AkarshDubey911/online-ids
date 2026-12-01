"""Online classifiers and metrics; all classifiers predict before seeing each label."""
from collections import deque
from river import tree, forest, linear_model, preprocessing, optim, metrics, drift


def build_models():
    return {
        "Hoeffding Tree": tree.HoeffdingTreeClassifier(grace_period=100, delta=1e-5),
        "Hoeffding Adaptive Tree": tree.HoeffdingAdaptiveTreeClassifier(seed=42),
        "Adaptive Random Forest": forest.ARFClassifier(n_models=5, seed=42),
        "Online Logistic Regression": preprocessing.StandardScaler() | linear_model.LogisticRegression(optimizer=optim.SGD(.03)),
    }


class OnlineEvaluator:
    """Maintains prequential metrics, rolling windows and an ADWIN error detector."""
    def __init__(self, window=100):
        self.metrics = {name: {"accuracy": metrics.Accuracy(), "precision": metrics.Precision(),
                               "recall": metrics.Recall(), "f1": metrics.F1(),
                               "auc": metrics.ROCAUC()}
                        for name in build_models()}
        self.confusions = {name: {"tn": 0, "fp": 0} for name in self.metrics}
        self.errors = {name: deque(maxlen=window) for name in self.metrics}
        self.detectors = {name: drift.ADWIN() for name in self.metrics}
        self.rows = []

    def record(self, name, y, pred, proba, index, latency_ms):
        m = self.metrics[name]
        for key in ("accuracy", "precision", "recall", "f1"):
            m[key].update(y, pred)
        m["auc"].update(y, proba)
        confusion = self.confusions[name]
        if not y and not pred:
            confusion["tn"] += 1
        elif not y and pred:
            confusion["fp"] += 1
        error = int(y != pred)
        self.errors[name].append(error)
        detector = self.detectors[name]
        detector.update(error)
        tn = confusion["tn"]
        fp = confusion["fp"]
        fpr = fp / (fp + tn) if fp + tn else 0.0
        self.rows.append({"record": index, "model": name, "accuracy": m["accuracy"].get(),
                          "precision": m["precision"].get(), "recall": m["recall"].get(),
                          "f1": m["f1"].get(), "roc_auc": m["auc"].get(), "fpr": fpr,
                          "window_error": sum(self.errors[name]) / len(self.errors[name]),
                          "latency_ms": latency_ms, "prediction": pred, "actual": y,
                          "drift": bool(detector.drift_detected)})
