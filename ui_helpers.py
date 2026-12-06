import csv
import os
import time

import altair as alt
import pandas as pd

from anomaly_detector import hour_of_day
from brute_force import BruteForceList
from timeseries_store import to_epoch

HERE = os.path.dirname(os.path.abspath(__file__))
SECONDS_PER_HOUR = 3600

KIND_COLORS = {
    "spike": "#d62728",
    "drop": "#9467bd",
    "stuck-value": "#ff7f0e",
    "gap-edge": "#2ca02c",
    "neighbour": "#8c8c8c",
}


def candidate_dirs(extra=()):
    dirs = [
        *extra,
        os.path.join(HERE, "data"),
        HERE,
        os.path.join(HERE, "processed data"),
        os.path.join(os.getcwd(), "data"),
        os.getcwd(),
        os.path.join(os.path.dirname(HERE), "data"),
    ]
    seen = set()
    ordered = []
    for d in dirs:
        d = os.path.abspath(d)
        if d not in seen:
            seen.add(d)
            ordered.append(d)
    return ordered


def find_data_file(filename, env_var=None, extra_dirs=()):
    if env_var and os.environ.get(env_var) and os.path.isfile(os.environ[env_var]):
        return os.environ[env_var]
    for directory in candidate_dirs(extra_dirs):
        path = os.path.join(directory, filename)
        if os.path.isfile(path):
            return path
    return None


def data_blocks(epochs, gap_seconds=7 * 24 * SECONDS_PER_HOUR):
    # group readings into contiguous blocks separated by multi-week gaps
    blocks = []
    for e in epochs:
        if blocks and e - blocks[-1][1] <= gap_seconds:
            blocks[-1] = (blocks[-1][0], e)
        else:
            blocks.append((e, e))
    return blocks


def series_frame(readings, gap_seconds=2 * SECONDS_PER_HOUR):
    # add a blank row across gaps so the line chart doesn't bridge missing hours
    rows = []
    previous = None
    for when, value in readings:
        if previous is not None and (when - previous).total_seconds() > gap_seconds:
            rows.append({"time": previous + (when - previous) / 2, "value": None})
        rows.append({"time": when, "value": value})
        previous = when
    return pd.DataFrame(rows, columns=["time", "value"])


def normal_range(baseline, method, epoch, k, min_hour_count=10):
    if method is None:
        return None
    mean, std = baseline.mean, baseline.std
    if method == "hourly":
        h_mean, h_std, h_n = baseline.hourly.get(hour_of_day(epoch), (0.0, 0.0, 0))
        if h_n >= min_hour_count and h_std > 0:
            mean, std = h_mean, h_std
    if std == 0:
        return None
    return mean - k * std, mean + k * std


def band_frame(readings, baseline, method, k,
               gap_seconds=2 * SECONDS_PER_HOUR, min_hour_count=10):
    rows = []
    previous = None
    for when, _ in readings:
        rng = normal_range(baseline, method, to_epoch(when), k, min_hour_count)
        if rng is None:
            continue
        if previous is not None and (when - previous).total_seconds() > gap_seconds:
            rows.append({"time": previous + (when - previous) / 2, "lo": None, "hi": None})
        rows.append({"time": when, "lo": rng[0], "hi": rng[1]})
        previous = when
    return pd.DataFrame(rows, columns=["time", "lo", "hi"])


def build_explore_chart(readings, anomalies, baseline, method, k, truth_points=()):
    layers = []
    if method is not None and baseline is not None:
        band = band_frame(readings, baseline, method, k)
        if not band.empty:
            band_layer = alt.Chart(band).mark_area(opacity=0.18, color="#4c78a8").encode(
                x="time:T", y="lo:Q", y2="hi:Q"
            )
            layers.append(band_layer)

    line_layer = alt.Chart(series_frame(readings)).mark_line(color="#4c78a8").encode(
        x=alt.X("time:T", title="Time"),
        y=alt.Y("value:Q", title="Meter reading"),
    )
    layers.append(line_layer)

    if anomalies:
        flagged = pd.DataFrame([
            {
                "time": a.time,
                "value": a.value,
                "kind": a.kind,
                "z": round(a.score, 2),
                "why": a.reason,
            }
            for a in anomalies
        ])
        points_layer = alt.Chart(flagged).mark_point(filled=True, size=90, opacity=1).encode(
            x="time:T",
            y="value:Q",
            color=alt.Color(
                "kind:N",
                title="Flagged as",
                scale=alt.Scale(domain=list(KIND_COLORS), range=list(KIND_COLORS.values())),
            ),
            tooltip=["time:T", "value:Q", "kind:N", "z:Q", "why:N"],
        )
        layers.append(points_layer)

    if len(truth_points) > 0:
        gt = pd.DataFrame(list(truth_points), columns=["time", "value"])
        truth_layer = alt.Chart(gt).mark_point(
            shape="diamond", filled=False, size=260, strokeWidth=2, color="black"
        ).encode(
            x="time:T",
            y="value:Q",
            tooltip=["time:T", "value:Q"],
        )
        layers.append(truth_layer)

    return alt.layer(*layers)


def time_best_us(func, repeats, rounds=3):
    best = float("inf")
    for _ in range(rounds):
        start = time.perf_counter()
        for _ in range(repeats):
            func()
        elapsed = (time.perf_counter() - start) / repeats
        if elapsed < best:
            best = elapsed
    return best * 1e6


def load_brute_force(csv_path):
    brute = BruteForceList()
    with open(csv_path, mode="r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            brute.insert(
                ts=int(row["ts"]),
                timestamp=row["timestamp"],
                value=float(row["meter_reading"]),
                building_id=int(row["building_id"]),
            )
    return brute


def to_brute_ts(epoch):
    # CSV 'ts' column is binned into 1,000-second steps
    return epoch // 1000


def brute_range(brute, building_id, start_epoch, end_epoch):
    return brute.range_query(
        to_brute_ts(start_epoch),
        to_brute_ts(end_epoch),
        building_id=building_id,
    )


def brute_keys(results):
    return {(r.building_id, to_epoch(r.timestamp)) for r in results}
