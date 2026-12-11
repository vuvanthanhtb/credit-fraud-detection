"""Feature thời gian thực (velocity) — tính bằng Redis khi serving, tái tạo y hệt khi training.

Ý tưởng chống training/serving skew: cả hai đường đi đều gọi chung một hàm thuần
`compute_velocity_features(history, ...)`. Khi serving, `history` lấy từ Redis Sorted Set;
khi training, `history` được dựng lại từ dữ liệu lịch sử theo đúng thứ tự thời gian.

Ngữ nghĩa: chỉ dùng các giao dịch *trước* giao dịch hiện tại, trong cửa sổ [ts - window, ts).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

REALTIME_FEATURES = [
    "user_txn_count_1h",
    "user_amount_sum_1h",
    "user_txn_count_24h",
    "user_amount_sum_24h",
    "user_distinct_merchants_24h",
    "seconds_since_last_txn",
    "km_from_last_txn",
    "speed_kmh_from_last_txn",
]

DEFAULT_WINDOW_SECONDS = 86_400


@dataclass(frozen=True, slots=True)
class Event:
    ts: float  # unix seconds
    amount: float
    merchant_id: int
    lat: float
    lon: float

    def encode(self, txn_id: str) -> str:
        # txn_id giúp member trong sorted set là duy nhất
        return f"{txn_id}|{self.amount:.2f}|{self.merchant_id}|{self.lat:.5f}|{self.lon:.5f}"

    @classmethod
    def decode(cls, member: str | bytes, score: float) -> Event:
        if isinstance(member, bytes):
            member = member.decode()
        _, amount, merchant_id, lat, lon = member.split("|")
        return cls(float(score), float(amount), int(merchant_id), float(lat), float(lon))


def haversine_km(lat1, lon1, lat2, lon2):
    """Khoảng cách great-circle (km). Hoạt động với scalar hoặc numpy array."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def compute_velocity_features(
    history: Iterable[Event],
    ts: float,
    lat: float,
    lon: float,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
) -> dict[str, float]:
    """Hàm thuần dùng chung cho serving (Redis) và training (offline)."""
    lo = ts - window_seconds
    events = [e for e in history if lo <= e.ts < ts]
    last_hour = [e for e in events if e.ts >= ts - 3600]
    out = {
        "user_txn_count_1h": float(len(last_hour)),
        "user_amount_sum_1h": float(sum(e.amount for e in last_hour)),
        "user_txn_count_24h": float(len(events)),
        "user_amount_sum_24h": float(sum(e.amount for e in events)),
        "user_distinct_merchants_24h": float(len({e.merchant_id for e in events})),
        "seconds_since_last_txn": float(window_seconds),
        "km_from_last_txn": 0.0,
        "speed_kmh_from_last_txn": 0.0,
    }
    if events:
        last = max(events, key=lambda e: e.ts)
        dt = ts - last.ts
        km = float(haversine_km(last.lat, last.lon, lat, lon))
        out["seconds_since_last_txn"] = float(dt)
        out["km_from_last_txn"] = km
        # Tốc độ "di chuyển" giữa 2 giao dịch: > ~900 km/h là bất khả thi (impossible travel)
        out["speed_kmh_from_last_txn"] = km / max(dt / 3600.0, 1.0 / 60.0)
    for k, v in out.items():
        if not math.isfinite(v):
            out[k] = 0.0
    return out


def compute_velocity_offline(
    transactions: pd.DataFrame, window_seconds: int = DEFAULT_WINDOW_SECONDS
) -> pd.DataFrame:
    """Tái tạo feature velocity cho toàn bộ lịch sử (dùng khi training).

    Trả về DataFrame cùng index với `transactions` gồm các cột REALTIME_FEATURES.
    """
    df = transactions[
        ["user_id", "event_timestamp", "amount", "merchant_id", "latitude", "longitude"]
    ]
    ts = df["event_timestamp"].astype("int64").to_numpy() / 1e9
    order = np.lexsort((ts, df["user_id"].to_numpy()))
    users = df["user_id"].to_numpy()[order]
    ts_s = ts[order]
    amount = df["amount"].to_numpy()[order]
    merchant = df["merchant_id"].to_numpy()[order]
    lat = df["latitude"].to_numpy()[order]
    lon = df["longitude"].to_numpy()[order]

    results = np.zeros((len(df), len(REALTIME_FEATURES)))
    window: deque[Event] = deque()
    current_user = None
    for i in range(len(df)):
        if users[i] != current_user:
            current_user = users[i]
            window.clear()
        while window and window[0].ts < ts_s[i] - window_seconds:
            window.popleft()
        feats = compute_velocity_features(window, ts_s[i], lat[i], lon[i], window_seconds)
        results[i] = [feats[k] for k in REALTIME_FEATURES]
        window.append(Event(ts_s[i], float(amount[i]), int(merchant[i]), lat[i], lon[i]))

    out = np.empty_like(results)
    out[order] = results
    return pd.DataFrame(out, columns=REALTIME_FEATURES, index=transactions.index)


class VelocityStore:
    """Lưu lịch sử giao dịch gần đây của mỗi user trong Redis Sorted Set.

    key  = velocity:{user_id}
    score = unix timestamp, member = "txn_id|amount|merchant_id|lat|lon"
    """

    def __init__(
        self, client, window_seconds: int = DEFAULT_WINDOW_SECONDS, prefix: str = "velocity"
    ):
        self.r = client
        self.window = window_seconds
        self.prefix = prefix

    def _key(self, user_id: int) -> str:
        return f"{self.prefix}:{user_id}"

    def get_and_record(
        self,
        user_id: int,
        txn_id: str,
        ts: float,
        amount: float,
        merchant_id: int,
        lat: float,
        lon: float,
    ) -> dict[str, float]:
        """Đọc lịch sử -> tính feature -> ghi giao dịch hiện tại. 1 round-trip (MULTI)."""
        key = self._key(user_id)
        member = Event(ts, amount, merchant_id, lat, lon).encode(txn_id)
        pipe = self.r.pipeline(transaction=True)
        pipe.zremrangebyscore(key, "-inf", f"({ts - self.window}")
        pipe.zrangebyscore(key, ts - self.window, f"({ts}", withscores=True)
        pipe.zadd(key, {member: ts})
        pipe.expire(key, self.window + 3600)
        _, raw, _, _ = pipe.execute()
        history = [Event.decode(m, s) for m, s in raw]
        return compute_velocity_features(history, ts, lat, lon, self.window)

    def backfill(self, transactions: pd.DataFrame, now: pd.Timestamp | None = None) -> int:
        """Nạp các giao dịch trong `window` gần nhất vào Redis (warm-up khi deploy)."""
        now = now or transactions["event_timestamp"].max()
        recent = transactions[
            transactions["event_timestamp"] > now - pd.Timedelta(seconds=self.window)
        ]
        pipe = self.r.pipeline(transaction=False)
        for row in recent.itertuples(index=False):
            ts = row.event_timestamp.timestamp()
            ev = Event(
                ts,
                float(row.amount),
                int(row.merchant_id),
                float(row.latitude),
                float(row.longitude),
            )
            pipe.zadd(self._key(row.user_id), {ev.encode(row.transaction_id): ts})
            pipe.expire(self._key(row.user_id), self.window + 3600)
        pipe.execute()
        return len(recent)

    @staticmethod
    def to_vector(feats: dict[str, float]) -> Sequence[float]:
        return [feats[k] for k in REALTIME_FEATURES]
