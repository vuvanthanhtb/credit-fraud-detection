"""Định nghĩa Feature Store (Feast): entity, data source, feature view, feature service.

Tên feature ở đây phải khớp với fraud_detection.features.transform (BATCH_FEATURES).
"""

from datetime import timedelta

from feast import Entity, FeatureService, FeatureView, Field, FileSource, ValueType
from feast.types import Float64

# ---------------------------------------------------------------- Entities
user = Entity(
    name="user",
    join_keys=["user_id"],
    value_type=ValueType.INT64,
    description="Chủ thẻ tín dụng",
)
merchant = Entity(
    name="merchant",
    join_keys=["merchant_id"],
    value_type=ValueType.INT64,
    description="Đơn vị chấp nhận thẻ",
)

# ---------------------------------------------------------------- Sources
user_profile_source = FileSource(
    name="user_profile_source",
    path="../data/features/user_profile.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
)
user_stats_source = FileSource(
    name="user_transaction_stats_source",
    path="../data/features/user_transaction_stats.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
)
merchant_stats_source = FileSource(
    name="merchant_stats_source",
    path="../data/features/merchant_stats.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
)

# ---------------------------------------------------------------- Feature views
user_profile = FeatureView(
    name="user_profile",
    entities=[user],
    ttl=timedelta(days=365 * 10),  # thông tin hồ sơ gần như tĩnh
    schema=[
        Field(name="home_latitude", dtype=Float64),
        Field(name="home_longitude", dtype=Float64),
        Field(name="credit_limit", dtype=Float64),
        Field(name="account_created_unix", dtype=Float64),
    ],
    source=user_profile_source,
    online=True,
    tags={"team": "risk", "type": "static"},
)

user_transaction_stats = FeatureView(
    name="user_transaction_stats",
    entities=[user],
    ttl=timedelta(days=2),  # snapshot hằng ngày; quá 2 ngày coi như stale
    schema=[
        Field(name="user_txn_count_7d", dtype=Float64),
        Field(name="user_amount_mean_7d", dtype=Float64),
        Field(name="user_amount_std_7d", dtype=Float64),
        Field(name="user_txn_count_30d", dtype=Float64),
        Field(name="user_amount_mean_30d", dtype=Float64),
        Field(name="user_amount_max_30d", dtype=Float64),
        Field(name="user_distinct_merchants_30d", dtype=Float64),
        Field(name="user_online_ratio_30d", dtype=Float64),
        Field(name="user_night_ratio_30d", dtype=Float64),
    ],
    source=user_stats_source,
    online=True,
    tags={"team": "risk", "type": "batch_aggregate"},
)

merchant_stats = FeatureView(
    name="merchant_stats",
    entities=[merchant],
    ttl=timedelta(days=2),
    schema=[
        Field(name="merchant_txn_count_7d", dtype=Float64),
        Field(name="merchant_amount_mean_30d", dtype=Float64),
        Field(name="merchant_fraud_rate_30d", dtype=Float64),
    ],
    source=merchant_stats_source,
    online=True,
    tags={"team": "risk", "type": "batch_aggregate"},
)

# ---------------------------------------------------------------- Feature service
# Model được gắn với một feature service có version => truy vết được model dùng feature nào.
fraud_detection_v1 = FeatureService(
    name="fraud_detection_v1",
    features=[user_profile, user_transaction_stats, merchant_stats],
    description="Bộ feature batch cho model phát hiện gian lận v1",
)
