"""Sinh dữ liệu giao dịch tài chính tổng hợp (synthetic) có gán nhãn gian lận.

Dữ liệu mô phỏng hành vi thực tế:
  * Mỗi khách hàng có vị trí "nhà", mức chi tiêu điển hình và tập merchant quen thuộc.
  * Giao dịch hợp lệ tập trung ban ngày, gần nhà, số tiền quanh mức chi tiêu thông thường.
  * Gian lận dạng "card takeover": chuỗi giao dịch dồn dập (burst) trong vài giờ, số tiền lớn,
    ngành hàng rủi ro (điện tử, trang sức, rút ATM...), vị trí xa, thường vào ban đêm,
    và hay rơi vào một nhóm merchant "rủi ro" (bị lộ dữ liệu / tiếp tay).
  * Gian lận lẻ tẻ khó phát hiện hơn để mô hình không đạt 100% (giống thực tế).

Chạy: python -m fraud_detection.data.generate
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from fraud_detection.config import load_config

log = logging.getLogger(__name__)

CITIES = {
    "hanoi": (21.0285, 105.8542),
    "hcmc": (10.7769, 106.7009),
    "danang": (16.0544, 108.2022),
    "haiphong": (20.8449, 106.6881),
    "cantho": (10.0452, 105.7469),
}
CITY_WEIGHTS = np.array([0.35, 0.40, 0.10, 0.08, 0.07])
FOREIGN_LOCATIONS = [
    (1.3521, 103.8198),
    (13.7563, 100.5018),
    (22.3193, 114.1694),
    (3.1390, 101.6869),
]

# Danh mục ngành hàng: (xác suất xuất hiện ở giao dịch hợp lệ, hệ số số tiền)
CATEGORIES: dict[str, tuple[float, float]] = {
    "grocery": (0.22, 1.0),
    "gas": (0.12, 0.8),
    "restaurant": (0.20, 0.9),
    "online_retail": (0.14, 1.5),
    "electronics": (0.04, 4.0),
    "travel": (0.03, 5.0),
    "entertainment": (0.08, 1.0),
    "health": (0.07, 1.2),
    "jewelry": (0.02, 6.0),
    "atm_withdrawal": (0.08, 2.5),
}
CATEGORY_NAMES = list(CATEGORIES)
FRAUD_CATEGORIES = ["electronics", "jewelry", "online_retail", "atm_withdrawal", "travel"]
FRAUD_CATEGORY_WEIGHTS = np.array([0.30, 0.15, 0.30, 0.15, 0.10])

# Phân phối giờ giao dịch hợp lệ (đỉnh trưa và tối, rất ít lúc 0-5h)
_HOUR_W = np.array(
    [0.5, 0.3, 0.2, 0.2, 0.3, 0.8, 2, 4, 6, 6, 6, 7, 8, 7, 6, 6, 6, 7, 8, 8, 7, 5, 3, 1.5]
)
HOUR_PROBS = _HOUR_W / _HOUR_W.sum()


def _channel_for(category: str, rng: np.random.Generator) -> str:
    if category == "atm_withdrawal":
        return "atm"
    if category == "online_retail":
        return "online"
    return "online" if rng.random() < 0.10 else "pos"


def generate_users(n: int, start: pd.Timestamp, rng: np.random.Generator) -> pd.DataFrame:
    city_names = list(CITIES)
    city_idx = rng.choice(len(city_names), size=n, p=CITY_WEIGHTS)
    lat = np.array([CITIES[city_names[i]][0] for i in city_idx]) + rng.normal(0, 0.05, n)
    lon = np.array([CITIES[city_names[i]][1] for i in city_idx]) + rng.normal(0, 0.05, n)
    age_days = rng.integers(10, 3 * 365, n)
    return pd.DataFrame(
        {
            "user_id": np.arange(1, n + 1, dtype=np.int64),
            "home_city": [city_names[i] for i in city_idx],
            "home_latitude": lat,
            "home_longitude": lon,
            "account_created": start - pd.to_timedelta(age_days, unit="D"),
            "credit_limit": np.round(rng.lognormal(np.log(3000), 0.5, n), -1),
            "spend_mean": rng.lognormal(np.log(35), 0.5, n),
            "activity": rng.gamma(4.0, 0.25, n),  # nhân với avg_txn_per_user_per_day
        }
    )


def generate_merchants(n: int, risky_ratio: float, rng: np.random.Generator) -> pd.DataFrame:
    probs = np.array([v[0] for v in CATEGORIES.values()])
    cats = rng.choice(CATEGORY_NAMES, size=n, p=probs / probs.sum())
    city_names = list(CITIES)
    city_idx = rng.choice(len(city_names), size=n, p=CITY_WEIGHTS)
    df = pd.DataFrame(
        {
            "merchant_id": np.arange(1, n + 1, dtype=np.int64),
            "merchant_category": cats,
            "city": [city_names[i] for i in city_idx],
            "latitude": [CITIES[city_names[i]][0] for i in city_idx] + rng.normal(0, 0.03, n),
            "longitude": [CITIES[city_names[i]][1] for i in city_idx] + rng.normal(0, 0.03, n),
        }
    )
    # Merchant rủi ro chỉ nằm ở các ngành gian lận ưa thích
    fraud_cat_mask = df["merchant_category"].isin(FRAUD_CATEGORIES).to_numpy()
    df["is_risky"] = fraud_cat_mask & (
        rng.random(n) < risky_ratio / max(fraud_cat_mask.mean(), 1e-9)
    )
    return df


def _legit_transactions(
    users: pd.DataFrame,
    merchants: pd.DataFrame,
    start: pd.Timestamp,
    n_days: int,
    rate: float,
    rng: np.random.Generator,
) -> list[pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    idx_by_city = {c: g.index.to_numpy() for c, g in merchants.groupby("city")}
    m_ids = merchants["merchant_id"].to_numpy()
    m_cats = merchants["merchant_category"].to_numpy()
    m_lat = merchants["latitude"].to_numpy()
    m_lon = merchants["longitude"].to_numpy()
    cat_mult = {c: v[1] for c, v in CATEGORIES.items()}
    for u in users.itertuples(index=False):
        n_txn = rng.poisson(rate * u.activity * n_days)
        if n_txn == 0:
            continue
        local = idx_by_city[u.home_city]
        favorites = rng.choice(local, size=min(15, len(local)), replace=False)
        days = rng.integers(0, n_days, n_txn)
        hours = rng.choice(24, size=n_txn, p=HOUR_PROBS)
        seconds = rng.integers(0, 3600, n_txn)
        ts = start + pd.to_timedelta(days * 86400 + hours * 3600 + seconds, unit="s")
        # 85% giao dịch ở merchant quen thuộc gần nhà, 15% ở merchant bất kỳ (du lịch, mua lạ)
        midx = np.where(
            rng.random(n_txn) < 0.85,
            favorites[rng.integers(0, len(favorites), n_txn)],
            rng.integers(0, len(merchants), n_txn),
        )
        cats = m_cats[midx]
        channel = np.where(
            cats == "atm_withdrawal",
            "atm",
            np.where((cats == "online_retail") | (rng.random(n_txn) < 0.10), "online", "pos"),
        )
        mult = np.array([cat_mult[c] for c in cats])
        amount = u.spend_mean * mult * rng.lognormal(0, 0.6, n_txn)
        online = channel == "online"
        lat = np.where(online, u.home_latitude, m_lat[midx]) + rng.normal(0, 0.02, n_txn)
        lon = np.where(online, u.home_longitude, m_lon[midx]) + rng.normal(0, 0.02, n_txn)
        frames.append(
            pd.DataFrame(
                {
                    "event_timestamp": ts,
                    "user_id": u.user_id,
                    "merchant_id": m_ids[midx],
                    "merchant_category": cats,
                    "channel": channel,
                    "amount": np.round(amount, 2),
                    "latitude": lat,
                    "longitude": lon,
                    "is_fraud": 0,
                }
            )
        )
    return frames


def _fraud_transactions(
    users: pd.DataFrame,
    merchants: pd.DataFrame,
    start: pd.Timestamp,
    n_days: int,
    compromised_ratio: float,
    n_isolated: int,
    rng: np.random.Generator,
) -> list[dict]:
    rows: list[dict] = []
    by_cat = {c: g for c, g in merchants.groupby("merchant_category")}
    risky_by_cat = {c: g[g["is_risky"]] for c, g in by_cat.items()}
    city_coords = list(CITIES.values())

    def pick_merchant(cat: str, risky_prob: float) -> pd.Series:
        risky = risky_by_cat.get(cat)
        pool = (
            risky if risky is not None and len(risky) and rng.random() < risky_prob else by_cat[cat]
        )
        return pool.iloc[rng.integers(0, len(pool))]

    def far_location(u) -> tuple[float, float]:
        if rng.random() < 0.4:
            lat, lon = FOREIGN_LOCATIONS[rng.integers(0, len(FOREIGN_LOCATIONS))]
        else:
            lat, lon = city_coords[rng.integers(0, len(city_coords))]
        return lat + rng.normal(0, 0.05), lon + rng.normal(0, 0.05)

    # 1) Card takeover: chuỗi giao dịch dồn dập
    n_comp = max(1, int(len(users) * compromised_ratio))
    for u in users.sample(n=n_comp, random_state=int(rng.integers(1e9))).itertuples(index=False):
        t = start + pd.Timedelta(
            days=int(rng.integers(5, n_days - 1)), hours=float(rng.uniform(0, 24))
        )
        for _ in range(int(rng.poisson(4)) + 2):
            t = t + pd.Timedelta(minutes=float(rng.exponential(12)))
            cat = str(rng.choice(FRAUD_CATEGORIES, p=FRAUD_CATEGORY_WEIGHTS))
            m = pick_merchant(cat, risky_prob=0.5)
            channel = _channel_for(cat, rng)
            lat, lon = far_location(u)
            rows.append(
                {
                    "event_timestamp": t,
                    "user_id": u.user_id,
                    "merchant_id": int(m["merchant_id"]),
                    "merchant_category": cat,
                    "channel": channel,
                    "amount": round(
                        float(u.spend_mean * CATEGORIES[cat][1] * rng.lognormal(1.0, 0.7)), 2
                    ),
                    "latitude": float(lat),
                    "longitude": float(lon),
                    "is_fraud": 1,
                }
            )

    # 2) Gian lận lẻ tẻ: khó phát hiện, một phần trông giống giao dịch bình thường
    for u in users.iloc[rng.integers(0, len(users), n_isolated)].itertuples(index=False):
        t = start + pd.Timedelta(seconds=float(rng.uniform(0, n_days * 86400)))
        cat = str(rng.choice(FRAUD_CATEGORIES, p=FRAUD_CATEGORY_WEIGHTS))
        m = pick_merchant(cat, risky_prob=0.3)
        if rng.random() < 0.5:
            lat, lon = far_location(u)
        else:
            lat, lon = u.home_latitude + rng.normal(0, 0.05), u.home_longitude + rng.normal(0, 0.05)
        rows.append(
            {
                "event_timestamp": t,
                "user_id": u.user_id,
                "merchant_id": int(m["merchant_id"]),
                "merchant_category": cat,
                "channel": "online" if rng.random() < 0.7 else _channel_for(cat, rng),
                "amount": round(
                    float(u.spend_mean * CATEGORIES[cat][1] * rng.lognormal(0.5, 0.8)), 2
                ),
                "latitude": float(lat),
                "longitude": float(lon),
                "is_fraud": 1,
            }
        )
    return rows


def generate(cfg=None) -> dict[str, pd.DataFrame]:
    cfg = cfg if cfg is not None else load_config()
    g = cfg["data_generation"]
    rng = np.random.default_rng(cfg["project"]["seed"])
    if g.get("start_date"):
        start = pd.Timestamp(g["start_date"], tz="UTC")
    else:
        start = pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=g["n_days"] - 1)

    users = generate_users(g["n_users"], start, rng)
    merchants = generate_merchants(g["n_merchants"], g["risky_merchant_ratio"], rng)
    legit = _legit_transactions(
        users, merchants, start, g["n_days"], g["avg_txn_per_user_per_day"], rng
    )
    fraud = _fraud_transactions(
        users,
        merchants,
        start,
        g["n_days"],
        g["compromised_user_ratio"],
        int(sum(len(f) for f in legit) * g["isolated_fraud_rate"]),
        rng,
    )
    txns = pd.concat([*legit, pd.DataFrame(fraud)], ignore_index=True)
    end = min(
        start + pd.Timedelta(days=g["n_days"]), pd.Timestamp.now(tz="UTC")
    )  # không sinh tương lai
    txns = txns[txns["event_timestamp"] < end].sort_values("event_timestamp").reset_index(drop=True)
    txns["event_timestamp"] = pd.to_datetime(txns["event_timestamp"], utc=True)
    txns.insert(0, "transaction_id", [f"T{i:09d}" for i in range(len(txns))])
    return {"transactions": txns, "users": users, "merchants": merchants}


def main() -> None:
    cfg = load_config()
    data = generate(cfg)
    for key, path_key in [
        ("transactions", "raw_data"),
        ("users", "users"),
        ("merchants", "merchants"),
    ]:
        out = cfg.path(path_key)
        out.parent.mkdir(parents=True, exist_ok=True)
        data[key].to_parquet(out, index=False)
        log.info("Đã ghi %s: %d dòng -> %s", key, len(data[key]), out)
    tx = data["transactions"]
    log.info(
        "Tỉ lệ gian lận: %.3f%% (%d / %d)", 100 * tx.is_fraud.mean(), tx.is_fraud.sum(), len(tx)
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
