from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from fraud_detection.data.dataset import PCA_COLUMNS

Decision = Literal["APPROVE", "REVIEW", "DECLINE"]

# Một giao dịch gian lận thật trong creditcard.csv (V1..V28 làm tròn 3 chữ số)
_EXAMPLE_PCA = (
    "-2.312 1.952 -1.610 3.998 -0.522 -1.427 -2.537 1.392 -2.770 -2.772 3.202 -2.900 -0.595 "
    "-4.289 0.390 -1.141 -2.830 -0.017 0.417 0.127 0.517 -0.035 -0.465 0.320 0.045 0.178 "
    "0.261 -0.143"
)
_EXAMPLE = {
    "transaction_id": "T-demo-0001",
    "Time": 406.0,
    **{c: float(v) for c, v in zip(PCA_COLUMNS, _EXAMPLE_PCA.split(), strict=True)},
    "Amount": 0.0,
}


class _TransactionBase(BaseModel):
    """Một giao dịch theo schema creditcard.csv (V1..V28 là thành phần PCA của hệ thống nguồn)."""

    model_config = ConfigDict(json_schema_extra={"examples": [_EXAMPLE]})

    transaction_id: str = Field(min_length=1, max_length=64)
    Amount: float = Field(ge=0, le=1_000_000, description="Số tiền giao dịch (EUR)")
    Time: float | None = Field(
        default=None,
        ge=0,
        description="Giây kể từ mốc 00:00 (như cột Time của creditcard.csv), dùng tính giờ trong "
        "ngày. Bỏ trống = giờ hiện tại của server (UTC).",
    )


# V1..V28: bắt buộc, số thực hữu hạn
TransactionRequest = create_model(
    "TransactionRequest",
    __base__=_TransactionBase,
    **{c: (float, Field(allow_inf_nan=False)) for c in PCA_COLUMNS},
)


class Reason(BaseModel):
    feature: str
    value: float | None
    contribution: float = Field(description="Đóng góp SHAP (log-odds) vào điểm gian lận")


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    decision: Decision
    model_version: str
    review_threshold: float
    decline_threshold: float
    reasons: list[Reason]
    cached: bool = False
    latency_ms: float


class FeedbackRequest(BaseModel):
    transaction_id: str = Field(min_length=1, max_length=64)
    is_fraud: bool
    source: str = Field(default="manual_review", max_length=64)


class ModelInfo(BaseModel):
    version: str
    created_at: str
    n_features: int
    threshold: float
    test_metrics: dict
