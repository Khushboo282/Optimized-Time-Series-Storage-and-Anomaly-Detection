import argparse
import csv
import math
import random
import statistics
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from timeseries_store import (
    TimeSeriesStore,
    epoch_to_datetime,
    timestamps_to_epochs,
    to_epoch,
)

HOUR = 3600
K_VALUES = [2, 2.5, 3, 3.5, 4, 5, 6, 8, 10]
GAP_VALUES = [6, 12, 24, 48]

CONFIGURATIONS = [
    ("building z-score", "building", False, False, 0),
    ("hourly z-score", "hourly", False, False, 0),
    ("stuck-value rule only (==1.0)", None, True, False, 0),
    ("building z-score + stuck-value", "building", True, False, 0),
    ("hourly z-score + stuck-value", "hourly", True, False, 0),
    ("stuck-value + gap-edge", None, True, True, 0),
    ("hourly z-score + stuck-value + gap-edge", "hourly", True, True, 0),
    ("HIGH-RECALL: stuck + gap-edge + 1h neighbours", None, True, True, 1),
]


def mean_and_std(values):
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return mean, math.sqrt(variance)


def hour_of_day(epoch):
    return (epoch // HOUR) % 24


@dataclass
class Baseline:
    mean: float
    std: float
    n: int
    hourly: dict


def compute_baseline(readings):
    values_by_hour = {}
    for epoch, value in readings:
        h = hour_of_day(epoch)
        if h not in values_by_hour:
            values_by_hour[h] = []
        values_by_hour[h].append(value)

    hourly = {}
    for hour, values in values_by_hour.items():
        mean, std = mean_and_std(values)
        hourly[hour] = (mean, std, len(values))

    all_values = [value for _, value in readings]
    mean, std = mean_and_std(all_values)
    return Baseline(mean, std, len(readings), hourly)


def calculate_z_score(baseline, method, epoch, value, min_hour_count=10):
    if method is None:
        return 0.0
    if method not in ("building", "hourly"):
        raise ValueError("Unknown baseline method")

    mean, std = baseline.mean, baseline.std
    if method == "hourly":
        hour_mean, hour_std, count = baseline.hourly.get(hour_of_day(epoch), (0, 0, 0))
        if count >= min_hour_count and hour_std > 0:
            mean, std = hour_mean, hour_std

    if std == 0:
        return 0.0
    return (value - mean) / std


@dataclass
class Reading:
    epoch: int
    value: float
    building_z: float
    hourly_z: float
    gap_hours: float


def short_gap_hours(epoch, previous, following):
    gaps = []
    if previous is not None:
        gaps.append(epoch - previous)
    if following is not None:
        gaps.append(following - epoch)

    short_gaps = [gap / HOUR for gap in gaps if gap >= 2 * HOUR]
    if not short_gaps:
        return math.inf
    return min(short_gaps)


def prepare_readings(readings, baseline, min_hour_count=10):
    prepared = []
    for i, (epoch, value) in enumerate(readings):
        previous = readings[i - 1][0] if i > 0 else None
        following = readings[i + 1][0] if i + 1 < len(readings) else None
        gap_hours = short_gap_hours(epoch, previous, following)
        b_z = calculate_z_score(baseline, "building", epoch, value)
        h_z = calculate_z_score(baseline, "hourly", epoch, value, min_hour_count)
        prepared.append(Reading(epoch, value, b_z, h_z, gap_hours))
    return prepared


def reading_z_score(reading, method):
    if method == "hourly":
        return reading.hourly_z
    if method == "building":
        return reading.building_z
    return 0.0


def find_flags(readings, method, k, sentinel_value, max_gap_hours, neighbour_hours):
    flags = {}
    for reading in readings:
        z = reading_z_score(reading, method)
        kind = None

        if sentinel_value is not None and reading.value == sentinel_value:
            kind = "stuck-value"
        elif abs(z) > k:
            kind = "spike" if z > 0 else "drop"
        elif max_gap_hours is not None and reading.gap_hours <= max_gap_hours:
            kind = "gap-edge"

        if kind is not None:
            flags[reading.epoch] = (kind, z)

    # optionally flag readings right next to an already-flagged reading
    if neighbour_hours and flags:
        primary_times = sorted(flags)
        reach = neighbour_hours * HOUR
        for reading in readings:
            if reading.epoch in flags:
                continue
            i = bisect_left(primary_times, reading.epoch - reach)
            if i < len(primary_times) and primary_times[i] <= reading.epoch + reach:
                flags[reading.epoch] = ("neighbour", reading_z_score(reading, method))

    return flags


@dataclass
class Anomaly:
    building_id: int
    time: object
    value: float
    score: float
    kind: str

    @property
    def reason(self):
        if self.kind == "stuck-value":
            return f"Reading equals the placeholder value {self.value:g}"
        if self.kind == "gap-edge":
            return "Reading is next to a short gap in the data"
        if self.kind == "neighbour":
            return "Reading is close to another flagged reading"
        direction = "above" if self.score > 0 else "below"
        return f"{self.kind}: {abs(self.score):.1f} standard deviations {direction} normal"


class AnomalyDetector:
    def __init__(self, store, method="hourly", k=4.0, sentinel_value=1.0,
                 min_hour_count=10, max_gap_hours=6, neighbour_hours=0):
        if method not in ("hourly", "building", None):
            raise ValueError("Unknown baseline method")
        if k <= 0:
            raise ValueError("k must be positive")
        if max_gap_hours is not None and max_gap_hours < 2:
            raise ValueError("Maximum gap must be at least two hours")
        if neighbour_hours < 0:
            raise ValueError("Neighbour hours cannot be negative")

        self.store = store
        self.method = method
        self.k = k
        self.sentinel_value = sentinel_value
        self.min_hour_count = min_hour_count
        self.max_gap_hours = max_gap_hours
        self.neighbour_hours = neighbour_hours

        self.histories = {}
        self.baselines = {}
        self.prepared = {}
        self.flags = {}

    def refresh(self, building_id=None):
        caches = (self.histories, self.baselines, self.prepared, self.flags)
        for cache in caches:
            if building_id is None:
                cache.clear()
            else:
                cache.pop(building_id, None)

    def history(self, building_id):
        if building_id not in self.histories:
            span = self.store.span(building_id)
            if span is None:
                return []
            rows = self.store.query_raw(building_id, to_epoch(span[0]), to_epoch(span[1]))
            self.histories[building_id] = [(key[1], value) for key, value in rows]
        return self.histories[building_id]

    def baseline(self, building_id):
        if building_id not in self.baselines:
            readings = self.history(building_id)
            if not readings:
                return None
            self.baselines[building_id] = compute_baseline(readings)
        return self.baselines[building_id]

    def prepare_building(self, building_id):
        if building_id not in self.prepared:
            baseline = self.baseline(building_id)
            if baseline is None:
                return []
            self.prepared[building_id] = prepare_readings(
                self.history(building_id), baseline, self.min_hour_count
            )
        return self.prepared[building_id]

    def next_to_short_gap(self, building_id, epoch):
        if self.max_gap_hours is None:
            return False
        readings = self.history(building_id)
        epochs = [row[0] for row in readings]
        i = bisect_left(epochs, epoch)
        previous = epochs[i - 1] if i > 0 else None
        if i < len(epochs) and epochs[i] == epoch:
            i += 1
        following = epochs[i] if i < len(epochs) else None
        return short_gap_hours(epoch, previous, following) <= self.max_gap_hours

    def find_building_flags(self, building_id):
        if building_id not in self.flags:
            self.flags[building_id] = find_flags(
                self.prepare_building(building_id),
                self.method,
                self.k,
                self.sentinel_value,
                self.max_gap_hours,
                self.neighbour_hours,
            )
        return self.flags[building_id]

    def detect(self, building_id, start, end):
        start, end = to_epoch(start), to_epoch(end)
        if start > end or self.store.span(building_id) is None:
            return []

        rows = self.store.query_raw(building_id, start, end)
        if not rows:
            return []

        flags = self.find_building_flags(building_id)
        result = []
        for (_, epoch), value in rows:
            if epoch in flags:
                kind, z = flags[epoch]
                result.append(Anomaly(building_id, epoch_to_datetime(epoch), value, z, kind))
        return result

    def detect_history(self, building_id):
        span = self.store.span(building_id)
        if span is None:
            return []
        return self.detect(building_id, span[0], span[1])

    def flagged_keys(self, building_ids=None):
        if building_ids is None:
            building_ids = self.store.buildings()
        keys = set()
        for building in building_ids:
            for epoch in self.find_building_flags(building):
                keys.add((building, epoch))
        return keys


def load_ground_truth(csv_path):
    data = pd.read_csv(csv_path, usecols=["building_id", "timestamp", "anomaly"])
    data = data[data["anomaly"] == 1]
    return set(zip(data["building_id"], timestamps_to_epochs(data["timestamp"])))


def filter_buildings(keys, building_ids):
    allowed = set(building_ids)
    return {key for key in keys if key[0] in allowed}


@dataclass
class Scores:
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float

    @property
    def flagged(self):
        return self.tp + self.fp


def calculate_metrics(predicted, truth):
    tp = len(predicted & truth)
    fp = len(predicted - truth)
    fn = len(truth - predicted)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return Scores(tp, fp, fn, precision, recall, f1)


def anomaly_runs(truth):
    # group consecutive hourly anomalies per building into events
    runs = []
    for key in sorted(truth):
        if runs and key[0] == runs[-1][-1][0] and key[1] - runs[-1][-1][1] == HOUR:
            runs[-1].append(key)
        else:
            runs.append([key])
    return runs


def event_recall(predicted, runs):
    if not runs:
        return 0.0
    caught = sum(1 for run in runs if any(key in predicted for key in run))
    return caught / len(runs)


def split_buildings(building_ids, seed=42):
    ids = sorted(set(building_ids))
    random.Random(seed).shuffle(ids)
    half = len(ids) // 2
    return sorted(ids[:half]), sorted(ids[half:])


def prepare_predictions(store):
    detector = AnomalyDetector(store)
    readings = {}
    for building in store.buildings():
        readings[building] = detector.prepare_building(building)

    predictions = {}
    for name, method, use_sentinel, use_gap, neighbours in CONFIGURATIONS:
        candidates = {}
        k_choices = K_VALUES if method else [None]
        gap_choices = GAP_VALUES if use_gap else [None]

        for k in k_choices:
            for gap in gap_choices:
                flags = set()
                k_val = k if k is not None else math.inf
                sentinel = 1.0 if use_sentinel else None
                for building, rows in readings.items():
                    found = find_flags(rows, method, k_val, sentinel, gap, neighbours)
                    for epoch in found:
                        flags.add((building, epoch))
                candidates[k, gap] = flags

        predictions[name] = candidates
    return predictions


def tune_and_test(candidates, truth, tune_ids, test_ids, name, sweep_rows=None):
    tune_truth = filter_buildings(truth, tune_ids)
    test_truth = filter_buildings(truth, test_ids)

    best_k = None
    best_gap = None
    best_f1 = -1.0

    for (k, gap), flags in candidates.items():
        metrics = calculate_metrics(filter_buildings(flags, tune_ids), tune_truth)
        if sweep_rows is not None:
            sweep_rows.append({
                "config": name,
                "k": k,
                "max_gap_hours": gap,
                "tune_precision": round(metrics.precision, 4),
                "tune_recall": round(metrics.recall, 4),
                "tune_f1": round(metrics.f1, 4),
            })
        if metrics.f1 > best_f1:
            best_k, best_gap, best_f1 = k, gap, metrics.f1

    predicted = filter_buildings(candidates[best_k, best_gap], test_ids)
    test_metrics = calculate_metrics(predicted, test_truth)
    return best_k, best_gap, best_f1, predicted, test_metrics


def save_results(path, rows):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_robustness(predictions, truth, buildings, splits):
    if splits <= 0:
        return
    results = {name: [] for name in predictions}
    for seed in range(splits):
        tune_ids, test_ids = split_buildings(buildings, seed)
        runs = anomaly_runs(filter_buildings(truth, test_ids))
        for name, candidates in predictions.items():
            _, _, _, flagged, metrics = tune_and_test(candidates, truth, tune_ids, test_ids, name)
            results[name].append((metrics.precision, metrics.recall, metrics.f1, event_recall(flagged, runs)))

    print(f"\nRobustness across {splits} splits (mean [min-max])")
    for name, score_list in results.items():
        print(name)
        for metric, values in zip(("Precision", "Recall", "F1", "Event recall"), zip(*score_list)):
            print(f"  {metric}: {statistics.mean(values):.3f} [{min(values):.3f}-{max(values):.3f}]")


def evaluate_store(store, truth, seed=42, splits=10, out_dir="."):
    buildings = store.buildings()
    tune_ids, test_ids = split_buildings(buildings, seed)
    test_runs = anomaly_runs(filter_buildings(truth, test_ids))

    print(f"{len(store):,} readings, {len(truth):,} labelled anomalies")
    print(f"{len(tune_ids)} tuning buildings, {len(test_ids)} testing buildings")

    predictions = prepare_predictions(store)
    result_rows = []
    sweep_rows = []

    for name, method, use_sentinel, _, neighbours in CONFIGURATIONS:
        k, gap, tune_f1, flagged, metrics = tune_and_test(
            predictions[name], truth, tune_ids, test_ids, name, sweep_rows
        )
        detector = AnomalyDetector(
            store,
            method=method,
            k=k if k is not None else 1.0,
            sentinel_value=1.0 if use_sentinel else None,
            max_gap_hours=gap,
            neighbour_hours=neighbours,
        )
        if detector.flagged_keys(test_ids) != flagged:
            raise AssertionError(f"Detector and evaluation disagree: {name}")

        result_rows.append({
            "config": name,
            "k": k,
            "max_gap_hours": gap,
            "neighbour_hours": neighbours,
            "tune_f1": round(tune_f1, 4),
            "test_precision": round(metrics.precision, 4),
            "test_recall": round(metrics.recall, 4),
            "test_f1": round(metrics.f1, 4),
            "test_event_recall": round(event_recall(flagged, test_runs), 4),
            "flagged": metrics.flagged,
            "tp": metrics.tp,
            "fp": metrics.fp,
            "fn": metrics.fn,
        })

    print(pd.DataFrame(result_rows).to_string(index=False))
    check_robustness(predictions, truth, buildings, splits)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_results(out_dir / "anomaly_results.csv", result_rows)
    save_results(out_dir / "anomaly_tuning_sweep.csv", sweep_rows)
    return result_rows


def run_evaluation(store_csv, truth_csv, seed=42, splits=10, out_dir="."):
    store = TimeSeriesStore.from_csv(store_csv, seed=seed)
    truth = load_ground_truth(truth_csv)
    return evaluate_store(store, truth, seed, splits, out_dir)


def run_self_test():
    assert mean_and_std([2, 4, 6]) == (4.0, 2.0)
    baseline = Baseline(10, 2, 100, {})
    assert calculate_z_score(baseline, "building", 0, 16) == 3
    assert calculate_z_score(baseline, "building", 0, 4) == -3

    rows = [(1, h * HOUR, 10.0) for h in (0, 1, 2, 3, 6, 7, 8)]
    rows[1] = (1, HOUR, 1.0)
    store = TimeSeriesStore.from_rows(rows, seed=42)
    detector = AnomalyDetector(store, method=None, max_gap_hours=3, neighbour_hours=1)
    flags = detector.find_building_flags(1)

    assert flags[HOUR][0] == "stuck-value"
    assert flags[3 * HOUR][0] == flags[6 * HOUR][0] == "gap-edge"
    assert flags[0][0] == "neighbour"
    assert detector.detect(99, 0, HOUR) == []
    assert detector.detect(1, HOUR, 0) == []
    assert detector.detect(1, 0, 0)[0].kind == "neighbour"

    metrics = calculate_metrics({(1, 0), (1, HOUR)}, {(1, 0), (1, 2 * HOUR)})
    assert metrics.precision == metrics.recall == metrics.f1 == 0.5
    assert event_recall({(1, 0)}, anomaly_runs({(1, 0), (1, HOUR)})) == 1.0
    print("Self-test passed")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Electricity consumption anomaly detection")
    parser.add_argument("--store-csv", default=here / "data" / "store_data.csv")
    parser.add_argument("--truth-csv", default=here / "data" / "ground_truth.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--splits", type=int, default=10)
    parser.add_argument("--out-dir", default=here)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
    else:
        run_evaluation(args.store_csv, args.truth_csv, args.seed, args.splits, args.out_dir)
