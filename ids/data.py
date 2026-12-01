"""Load CIC-IDS2017 records or generate a reproducible labeled demo stream."""
from pathlib import Path
import numpy as np
import pandas as pd

LABELS = ("Label", "label", "class", "Class", "attack", "Attack")
TIME_COLUMNS = ("Timestamp", "timestamp", "Flow Duration")


def load_csvs(paths: list[str], limit: int | None = None) -> pd.DataFrame:
    """Read CSV files, normalize column names, and sort by timestamp if available."""
    frames = []
    for path in paths:
        part = pd.read_csv(path, low_memory=False)
        part.columns = [str(c).strip() for c in part.columns]
        label_col = next((c for c in LABELS if c in part.columns), None)
        if label_col is None:
            raise ValueError(f"No label column found in {path}; expected CIC-IDS2017 'Label'.")
        if label_col != "Label":
            part = part.rename(columns={label_col: "Label"})
        frames.append(part)
    if not frames:
        raise ValueError("Choose at least one CIC-IDS2017 CSV file.")
    data = pd.concat(frames, ignore_index=True)
    data.columns = [str(c).strip() for c in data.columns]
    time_col = next((c for c in TIME_COLUMNS if c in data.columns), None)
    if time_col == "Timestamp":
        data[time_col] = pd.to_datetime(data[time_col], errors="coerce", dayfirst=True)
        data = data.sort_values(time_col, kind="stable", na_position="last")
    elif time_col:
        data[time_col] = pd.to_numeric(data[time_col], errors="coerce")
        data = data.sort_values(time_col, kind="stable", na_position="last")
    if limit:
        data = data.iloc[:limit]
    return data.reset_index(drop=True)


def demo_stream(n: int = 1200, seed: int = 7) -> pd.DataFrame:
    """Create normal traffic, common attacks, then a new attack family after drift."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        late = i >= int(n * .62)
        attack_prob = .10 if not late else .24
        attack = rng.random() < attack_prob
        family = ("BENIGN" if not attack else
                  (rng.choice(["DoS", "PortScan"]) if not late else rng.choice(["DoS", "Bot"])))
        is_attack = family != "BENIGN"
        rows.append({"Timestamp": i, "Flow Duration": max(1, rng.lognormal(8, 1.2)),
                     "Tot Fwd Pkts": max(1, rng.poisson(10 if not is_attack else 45)),
                     "Tot Bwd Pkts": max(0, rng.poisson(12 if not is_attack else 2)),
                     "Flow IAT Mean": max(.01, rng.lognormal(5, 1.3) if not is_attack else rng.lognormal(2.4, .8)),
                     "Destination Port": int(rng.choice([53, 80, 443, 22, 8080, 4444]) if is_attack else rng.choice([80, 443, 53, 22])),
                     "Protocol": str(rng.choice(["TCP", "UDP", "ICMP"])), "Service": str(rng.choice(["web", "dns", "ssh", "other"])),
                     "Label": family})
    return pd.DataFrame(rows)
