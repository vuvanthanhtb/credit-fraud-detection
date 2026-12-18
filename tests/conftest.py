import warnings

import numpy as np
import pandas as pd
import pytest

from fraud_detection.data.dataset import PCA_COLUMNS, RAW_COLUMNS

warnings.filterwarnings("ignore", category=DeprecationWarning)


def _fake_creditcard(n: int = 2000, seed: int = 0, fraud_rate: float = 0.02) -> pd.DataFrame:
    """Cùng schema với creditcard.csv: Time, V1..V28, Amount, Class."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=PCA_COLUMNS)
    df.insert(0, "Time", np.sort(rng.uniform(0, 172_800, n)).round())
    df["Amount"] = rng.lognormal(3, 1.2, n).round(2)
    df["Class"] = (rng.random(n) < fraud_rate).astype(int)
    df.loc[df.Class == 1, "V14"] -= 4  # tín hiệu học được, như V14 trong dữ liệu thật
    return df[RAW_COLUMNS]


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def fake_creditcard():
    return _fake_creditcard
