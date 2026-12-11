from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Channel = Literal["pos", "online", "atm"]
Category = Literal[
    "grocery",
    "gas",
    "restaurant",
    "online_retail",
    "electronics",
    "travel",
    "entertainment",
    "health",
    "jewelry",
    "atm_withdrawal",
]
Decision = Literal["APPROVE", "REVIEW", "DECLINE"]


class TransactionRequest(BaseModel):
    transaction_id: str = Field(min_length=1, max_length=64, examples=["T-demo-0001"])
    user_id: int = Field(gt=0, examples=[42])
    merchant_id: int = Field(gt=0, examples=[17])
    amount: float = Field(gt=0, le=1_000_000, examples=[129.99])
    channel: Channel = Field(examples=["pos"])
    merchant_category: Category = Field(examples=["electronics"])
    latitude: float = Field(ge=-90, le=90, examples=[21.0285])
    longitude: float = Field(ge=-180, le=180, examples=[105.8542])
    timestamp: datetime | None = Field(
        default=None,
        description="Thời điểm giao dịch (ISO-8601). Bỏ trống = thời điểm hiện tại (UTC).",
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
    feature_service: str
    n_features: int
    threshold: float
    test_metrics: dict
