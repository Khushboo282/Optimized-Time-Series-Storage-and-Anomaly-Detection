import numbers
from datetime import datetime, timedelta
import pandas as pd

from skiplist import SkipList

EPOCH_START = pd.Timestamp("1970-01-01")
ONE_SECOND = pd.Timedelta(seconds=1)


def to_epoch(t):
    if isinstance(t, numbers.Integral) and not isinstance(t, bool):
        return int(t)
    stamp = pd.Timestamp(t)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return int((stamp - EPOCH_START) // ONE_SECOND)


def epoch_to_datetime(epoch):
    return datetime(1970, 1, 1) + timedelta(seconds=int(epoch))


def timestamps_to_epochs(column):
    stamps = pd.to_datetime(column)
    return ((stamps - EPOCH_START) // ONE_SECOND).astype("int64")


def load_rows(csv_path):
    needed = ["building_id", "timestamp", "meter_reading"]
    df = pd.read_csv(csv_path)
    missing = [col for col in needed if col not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing required column(s): {missing}")

    epochs = timestamps_to_epochs(df["timestamp"])
    return list(zip(
        df["building_id"].tolist(),
        epochs.tolist(),
        df["meter_reading"].tolist()
    ))


class TimeSeriesStore:
    def __init__(self, max_level=20, p=0.5, seed=None):
        self._index = SkipList(max_level=max_level, p=p, seed=seed)
        # track [first_epoch, last_epoch] for each building
        self._spans = {}

    @classmethod
    def from_rows(cls, rows, max_level=20, p=0.5, seed=None):
        store = cls(max_level=max_level, p=p, seed=seed)
        for building_id, epoch, value in rows:
            store._insert_epoch(building_id, epoch, value)
        return store

    @classmethod
    def from_csv(cls, csv_path, max_level=20, p=0.5, seed=None):
        rows = load_rows(csv_path)
        return cls.from_rows(rows, max_level=max_level, p=p, seed=seed)

    def _insert_epoch(self, building_id, epoch, value):
        self._index.insert((building_id, epoch), value)
        if building_id not in self._spans:
            self._spans[building_id] = [epoch, epoch]
        else:
            span = self._spans[building_id]
            if epoch < span[0]:
                span[0] = epoch
            if epoch > span[1]:
                span[1] = epoch

    def insert(self, building_id, timestamp, value):
        self._insert_epoch(int(building_id), to_epoch(timestamp), float(value))

    def query_raw(self, building_id, start_epoch, end_epoch):
        return self._index.range_query(
            (building_id, start_epoch),
            (building_id, end_epoch)
        )

    def query_raw_counted(self, building_id, start_epoch, end_epoch):
        return self._index.range_query_counted(
            (building_id, start_epoch),
            (building_id, end_epoch)
        )

    def query(self, building_id, start, end):
        raw = self.query_raw(int(building_id), to_epoch(start), to_epoch(end))
        results = []
        for (_, epoch), value in raw:
            results.append((epoch_to_datetime(epoch), value))
        return results

    def buildings(self):
        return sorted(self._spans)

    def span(self, building_id):
        if building_id not in self._spans:
            return None
        start_ep, end_ep = self._spans[building_id]
        return epoch_to_datetime(start_ep), epoch_to_datetime(end_ep)

    def __len__(self):
        return len(self._index)

    @property
    def index(self):
        return self._index
