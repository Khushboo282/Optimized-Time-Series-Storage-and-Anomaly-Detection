from __future__ import annotations

import numbers
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

from importlib import import_module   
_skiplist = import_module("01_skiplist")
SkipList = _skiplist.SkipList

_EPOCH = pd.Timestamp("1970-01-01")
_ONE_SECOND = pd.Timedelta(seconds=1)

# A raw row: (building_id, epoch_seconds, meter_reading)
Row = Tuple[int, int, float]
# A raw query result: ((building_id, epoch_seconds), meter_reading)
RawResult = Tuple[Tuple[int, int], float]



# Time helpers

def to_epoch(t: Any) -> int:
    if isinstance(t, numbers.Integral) and not isinstance(t, bool):
        return int(t)
    stamp = pd.Timestamp(t)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return int((stamp - _EPOCH) // _ONE_SECOND)


def epoch_to_datetime(epoch: int) -> datetime:
    return datetime(1970, 1, 1) + timedelta(seconds=int(epoch))



# CSV loading

def timestamps_to_epochs(column: "pd.Series") -> "pd.Series":
    stamps = pd.to_datetime(column)
    return ((stamps - _EPOCH) // _ONE_SECOND).astype("int64")


def load_rows(csv_path: str) -> List[Row]:
    needed = ["building_id", "timestamp", "meter_reading"]
    df = pd.read_csv(csv_path)
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing required column(s): {missing}")
    epochs = timestamps_to_epochs(df["timestamp"])
    return list(zip(df["building_id"].tolist(),
                    epochs.tolist(),
                    df["meter_reading"].tolist()))



# The store

class TimeSeriesStore:
    
    def __init__(self, max_level: int = 20, p: float = 0.5,
                 seed: Optional[int] = None) -> None:
        self._index = SkipList(max_level=max_level, p=p, seed=seed)
        # building_id -> [first_epoch, last_epoch]; handy for UI and for
        # "whole history of a building" queries in the anomaly detector.
        self._spans: Dict[int, List[int]] = {}

    # construction 
    @classmethod
    def from_rows(cls, rows: Iterable[Row], max_level: int = 20, p: float = 0.5,
                  seed: Optional[int] = None) -> "TimeSeriesStore":
        store = cls(max_level=max_level, p=p, seed=seed)
        for building_id, epoch, value in rows:
            store._insert_epoch(building_id, epoch, value)
        return store

    @classmethod
    def from_csv(cls, csv_path: str, max_level: int = 20, p: float = 0.5,
                 seed: Optional[int] = None) -> "TimeSeriesStore":
        return cls.from_rows(load_rows(csv_path), max_level=max_level, p=p,
                             seed=seed)

    # writing 
    def _insert_epoch(self, building_id: int, epoch: int, value: float) -> None:
        self._index.insert((building_id, epoch), value)
        span = self._spans.get(building_id)
        if span is None:
            self._spans[building_id] = [epoch, epoch]
        else:
            if epoch < span[0]:
                span[0] = epoch
            if epoch > span[1]:
                span[1] = epoch

    def insert(self, building_id: int, timestamp: Any, value: float) -> None:
        self._insert_epoch(int(building_id), to_epoch(timestamp), float(value))

    # reading 
    def query_raw(self, building_id: int, start_epoch: int,
                  end_epoch: int) -> List[RawResult]:
        return self._index.range_query((building_id, start_epoch),
                                       (building_id, end_epoch))

    def query_raw_counted(self, building_id: int, start_epoch: int,
                          end_epoch: int) -> Tuple[List[RawResult], int]:
        return self._index.range_query_counted(
            (building_id, start_epoch), (building_id, end_epoch))

    def query(self, building_id: int, start: Any,
              end: Any) -> List[Tuple[datetime, float]]:
        raw = self.query_raw(int(building_id), to_epoch(start), to_epoch(end))
        return [(epoch_to_datetime(key[1]), value) for key, value in raw]

    # metadata helpers (UI / anomaly detection) 
    def buildings(self) -> List[int]:
        return sorted(self._spans)

    def span(self, building_id: int) -> Optional[Tuple[datetime, datetime]]:
        span = self._spans.get(building_id)
        if span is None:
            return None
        return epoch_to_datetime(span[0]), epoch_to_datetime(span[1])

    def __len__(self) -> int:
        return len(self._index)

    @property
    def index(self) -> SkipList:
        return self._index
