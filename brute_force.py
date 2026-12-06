import time
from dataclasses import dataclass


@dataclass
class BruteForcePoint:
    ts: int
    timestamp: str
    value: float
    building_id: int


class BruteForceList:
    def __init__(self):
        self._points = []

    def insert(self, ts, timestamp, value, building_id):
        point = BruteForcePoint(ts, timestamp, value, building_id)
        self._points.append(point)

    def range_query(self, start_ts, end_ts, building_id):
        started = time.perf_counter()
        matches = []
        for point in self._points:
            if point.building_id == building_id and start_ts <= point.ts <= end_ts:
                matches.append(point)
        matches.sort(key=lambda p: p.timestamp)
        elapsed_us = (time.perf_counter() - started) * 1e6
        return matches, elapsed_us, len(self._points)


def brute_force_query_raw(rows, building_id, start_epoch, end_epoch):
    matches = []
    for b, e, v in rows:
        if b == building_id and start_epoch <= e <= end_epoch:
            matches.append(((b, e), v))
    matches.sort(key=lambda item: item[0])
    return matches
