app link [https://optimized-time-series-storage-and-anomaly-detection-4dcub2atcl.streamlit.app/]
# Time-Series Store with Anomaly Detection

A simple time-series database built from scratch in Python for storing and querying hourly electricity meter readings. Instead of scanning the whole dataset for every query, it uses a **Skip List** index to answer time-range queries quickly, and layers a **statistical anomaly detector** on top to flag unusual spikes and drops.

Course project for **DS603 — Data Structures & Algorithms in Python**.

---

## What It Does

1. **Stores time-stamped readings** keyed by `(building_id, timestamp)` inside a custom **Skip List** (`O(log n + k)` range queries instead of `O(n)` linear scans).
2. **Benchmarks query speed** against a brute-force linear scan on 262,719 real readings across 192 buildings.
3. **Detects anomalies** using fast range queries to compute each building's normal baseline (mean and standard deviation) and flag spikes, drops, stuck values (`1.0`), and gap edges.
4. **Interactive Streamlit app** to explore readings, view flagged anomalies, and compare Skip List vs brute-force performance live.

---

## Dataset

- **Source:** [Kaggle Energy Anomaly Detection](https://www.kaggle.com/competitions/energy-anomaly-detection/data)
- **Readings:** 262,719 hourly meter readings across 192 buildings (`data/store_data.csv`)
- **Time span:** 12 blocks of ~5 days each across 2016
- **Labels:** 3,144 readings (~1.2%) marked as anomalies (`data/ground_truth.csv`)

---

## How the DSA Part Works

### 1. Skip List Index (`skiplist.py`)
A skip list is a sorted linked list with multiple "express lanes" built using random heights (`p = 0.5`).
- To search or start a range query, we walk right along the top lane until the next key is too big, then drop down a level and repeat.
- At level 0, all items are sorted, so a range query `(lo, hi)` jumps to `lo` in `O(log n)` steps and walks forward until `hi` in `O(k)` steps.

### 2. Time-Series Store (`timeseries_store.py`)
Each reading is stored under the tuple key `(building_id, epoch_seconds)`. Because Python compares tuples element by element, all readings for a building sit together in sorted time order. A query like *"all readings for building 107 between t1 and t2"* becomes a single range query from `(107, t1)` to `(107, t2)`.

### 3. Anomaly Detection (`anomaly_detector.py`)
The detector fetches a building's history with a range query, computes its mean and standard deviation (overall or per hour of day), and flags readings whose z-score `|(value - mean) / std|` exceeds `k`. It also supports dataset-specific rules for stuck `1.0` readings, readings next to short data gaps, and neighbouring hours.

---

## Results

### Query Speed (Skip List vs Linear Scan)

![Benchmark: skip list vs linear scan](benchmark_plot.png)

On 262,719 readings, the skip list answers range queries in roughly **6–17 µs** compared to **10–14 ms** for a linear scan (**~800x to 2,000x faster**). Exact numbers are saved in `benchmark_results.csv`.

### Anomaly Detection Accuracy

Evaluated by tuning thresholds on half the buildings (96) and testing on the other half (96):

| Method | Precision | Recall | F1 | Event Recall |
|---|---|---|---|---|
| Building z-score (`k=2.5`) | 0.270 | 0.210 | 0.236 | 0.242 |
| Hourly z-score (`k=3`) | 0.349 | 0.226 | 0.274 | 0.239 |
| Stuck-value rule (`== 1.0`) | 1.000 | 0.299 | 0.461 | 0.096 |
| Hourly z-score + stuck-value (`k=5`) | 0.927 | 0.314 | 0.469 | 0.135 |
| **Stuck-value + gap-edge (`gap<=6h`)** | **0.896** | **0.437** | **0.588** | **0.616** |
| Hourly z-score + stuck-value + gap-edge | 0.855 | 0.445 | 0.585 | 0.629 |

*(Across 10 random train/test splits, stuck-value + gap-edge averages F1 = 0.63.)*

---

## How to Run

Install dependencies (Python 3.9+):

```bash
pip install -r requirements.txt
```

Make sure `data/store_data.csv` and `data/ground_truth.csv` are in the `data/` folder, then run:

```bash
# Run all 64 tests
python -m pytest

# Run the skip list vs linear scan benchmark
python benchmark.py

# Run anomaly detection evaluation
python anomaly_detector.py

# Launch the interactive Streamlit app
streamlit run app.py
```

### Quick Python Example

```python
from timeseries_store import TimeSeriesStore
from anomaly_detector import AnomalyDetector

store = TimeSeriesStore.from_csv("data/store_data.csv", seed=42)

# Range query for building 107
readings = store.query(107, "2016-01-01 09:00", "2016-01-02 08:00")

# Detect anomalies in a window
detector = AnomalyDetector(store, method="hourly", k=3.0)
for a in detector.detect(159, "2016-08-01", "2016-08-05 23:00"):
    print(a.time, a.value, a.kind, round(a.score, 1))
```

---

## Project Files

- `skiplist.py` — Skip List data structure from scratch
- `timeseries_store.py` — Time-series storage and range query wrapper
- `brute_force.py` — Linear-scan baseline for benchmarking and verification
- `benchmark.py` — Speed & correctness benchmark script
- `anomaly_detector.py` — Anomaly detection and precision/recall/F1 evaluation
- `ui_helpers.py` & `app.py` — Interactive Streamlit dashboard
- `test_skiplist.py`, `test_anomaly.py`, `test_ui.py` — Automated test suite (64 tests)
- `docs/` — Extra notes on each component
