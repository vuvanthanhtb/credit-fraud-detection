import numpy as np
import pandas as pd
import pytest

from fraud_detection.config import load_config
from fraud_detection.data.dataset import PCA_COLUMNS, load_base, load_creditcard
from fraud_detection.features.transform import (
    MODEL_FEATURES,
    build_feature_vector,
    build_model_frame,
)
from fraud_detection.training.compare import build_data


def test_load_creditcard_drops_duplicates_sorts_and_assigns_ids(tmp_path, fake_creditcard):
    df = fake_creditcard(200)
    shuffled = pd.concat([df, df.iloc[:5]]).sample(frac=1, random_state=1)
    path = tmp_path / "creditcard.csv"
    shuffled.to_csv(path, index=False)
    out = load_creditcard(path)
    assert len(out) == 200
    assert out["Time"].is_monotonic_increasing
    assert out["transaction_id"].is_unique and out["transaction_id"].str.startswith("CC-").all()
    # id ổn định giữa các lần đọc
    assert load_creditcard(path)["transaction_id"].equals(out["transaction_id"])


def test_load_creditcard_rejects_wrong_schema(tmp_path):
    path = tmp_path / "other.csv"
    pd.DataFrame({"a": [1], "b": [2]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="thiếu cột"):
        load_creditcard(path)


def test_missing_dataset_has_clear_error(tmp_path):
    class Cfg(dict):
        def path(self, key):
            return tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError, match="creditcard.csv"):
        load_base(Cfg())


def test_batch_and_online_features_match(fake_creditcard):
    """Training (pandas) và serving (numpy) phải cho cùng vector feature."""
    df = fake_creditcard(50)
    batch = build_model_frame(df).to_numpy()
    for i in [0, 17, 49]:
        online = build_feature_vector(df.iloc[i].to_dict())
        np.testing.assert_allclose(online[0], batch[i], rtol=1e-6)
    assert list(build_model_frame(df).columns) == MODEL_FEATURES


def test_hour_of_day_wraps_daily():
    row = {**{c: 0.0 for c in PCA_COLUMNS}, "Amount": 10.0, "Time": 86400 + 3 * 3600}
    assert build_feature_vector(row)[0, MODEL_FEATURES.index("hour_of_day")] == pytest.approx(3)


def test_build_data_time_ordered_split(fake_creditcard):
    df = fake_creditcard(2000)
    data, meta = build_data(load_config(), df)
    n_tr, n_va, n_te = (meta["splits"][k]["n"] for k in ("train", "valid", "test"))
    assert n_tr + n_va + n_te == len(df)
    assert data["X_tr"].shape[1] == len(MODEL_FEATURES)
    # không rò rỉ thời gian: train kết thúc trước valid, valid trước test
    assert meta["splits"]["train"]["end_hour"] <= meta["splits"]["valid"]["start_hour"]
    assert meta["splits"]["valid"]["end_hour"] <= meta["splits"]["test"]["start_hour"]
    assert meta["n_fraud"] == int(df.Class.sum())
