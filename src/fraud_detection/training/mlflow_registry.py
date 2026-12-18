"""Model registry trên MLflow: theo dõi thí nghiệm + lưu, promote, rollback model.

Mỗi lần train là một MLflow run (experiment `registry.mlflow.experiment`) gồm:
  * params   tham số XGBoost, chiến lược ngưỡng, kích thước dữ liệu
  * metrics  metric trên validation / test (valid_pr_auc, test_recall, ...)
  * tags     app_version, kết quả quality gate
  * artifacts  model/ (XGBoost, flavor mlflow.xgboost),
               bundle/metadata.json, bundle/reference_stats.json
Model được đăng ký thành một version của registered model `registry.mlflow.model_name`.
Version production được đánh dấu bằng alias `production`; API đọc alias này để nạp model.

Version của ứng dụng (vYYYYMMDD_HHMMSS) được lưu ở tag `app_version` của model version,
nên giao diện giống hệt registry thư mục (`registry.ModelRegistry`).
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import xgboost as xgb

from fraud_detection.config import PROJECT_ROOT
from fraud_detection.training.registry import VERSION_PATTERN, LoadedModel

log = logging.getLogger(__name__)

ALIAS = "production"
HISTORY_TAG = "production_history"
HISTORY_SIZE = 10


def _resolve_uri(uri: str) -> str:
    """Đổi `sqlite:///đường/dẫn/tương/đối` thành đường dẫn tuyệt đối theo thư mục dự án."""
    prefix = "sqlite:///"
    if uri.startswith(prefix) and not uri[len(prefix) :].startswith("/"):
        path = PROJECT_ROOT / uri[len(prefix) :]
        path.parent.mkdir(parents=True, exist_ok=True)
        return f"{prefix}{path}"
    return uri


def _flat_metrics(metadata: dict[str, Any]) -> dict[str, float]:
    """Gom metric số của validation / test / champion thành dict phẳng cho MLflow."""
    out: dict[str, float] = {"threshold": float(metadata["threshold"])}
    for split, values in (metadata.get("metrics") or {}).items():
        for k, v in values.items():
            if isinstance(v, int | float):
                out[f"{split}_{k}"] = float(v)
    champion = metadata.get("champion_metrics") or {}
    for k in ("pr_auc", "challenger_pr_auc", "recall"):
        if isinstance(champion.get(k), int | float):
            out[f"champion_{k}"] = float(champion[k])
    return out


def _flat_params(metadata: dict[str, Any]) -> dict[str, Any]:
    """Gom tham số model, chiến lược ngưỡng và kích thước dữ liệu thành dict phẳng."""
    out: dict[str, Any] = dict(metadata.get("params", {}))
    out.update({f"threshold_{k}": v for k, v in metadata.get("threshold_strategy", {}).items()})
    out.update({f"data_{k}": v for k, v in metadata.get("data", {}).items()})
    out["refit_on_full_data"] = metadata.get("refit_on_full_data")
    out["n_features"] = len(metadata.get("features", []))
    return out


class MlflowModelRegistry:
    def __init__(
        self,
        tracking_uri: str,
        experiment: str,
        model_name: str,
        artifact_location: str | None = None,
    ):
        """Kết nối tới MLflow (tracking server hoặc file SQLite) với experiment và model đã cho."""
        self.tracking_uri = _resolve_uri(tracking_uri)
        self.experiment = experiment
        self.model_name = model_name
        self.artifact_location = artifact_location
        self._client = None

    @classmethod
    def from_config(cls, cfg) -> MlflowModelRegistry:
        """Tạo registry từ mục `registry.mlflow` của cấu hình (MLFLOW_TRACKING_URI được ưu tiên)."""
        m = cfg["registry"]["mlflow"]
        uri = os.environ.get("MLFLOW_TRACKING_URI") or m["tracking_uri"]
        artifacts = None
        if uri.startswith("sqlite:"):  # không có server: artifact lưu trong thư mục dự án
            artifacts = (PROJECT_ROOT / m["artifact_location"]).resolve().as_uri()
        return cls(uri, m["experiment"], m["model_name"], artifacts)

    # ------------------------------------------------------------ helpers
    @property
    def client(self):
        """MlflowClient dùng chung (tạo lần đầu khi cần)."""
        if self._client is None:
            from mlflow import MlflowClient

            self._client = MlflowClient(tracking_uri=self.tracking_uri)
        return self._client

    def _experiment_id(self) -> str:
        """Lấy id của experiment, tạo mới nếu chưa có."""
        exp = self.client.get_experiment_by_name(self.experiment)
        if exp is not None:
            return exp.experiment_id
        return self.client.create_experiment(
            self.experiment, artifact_location=self.artifact_location
        )

    def _model_versions(self) -> list:
        """Mọi version đã đăng ký của model (rỗng nếu model chưa tồn tại)."""
        return list(self.client.search_model_versions(f"name='{self.model_name}'"))

    def _find(self, version: str):
        """Tìm model version của MLflow có tag app_version = version."""
        if not VERSION_PATTERN.fullmatch(version):
            raise FileNotFoundError(f"Tên version không hợp lệ: {version!r}")
        for mv in self._model_versions():
            if mv.tags.get("app_version") == version:
                return mv
        raise FileNotFoundError(f"Không tìm thấy model version {version} trong MLflow")

    def _read_json(self, run_id: str, artifact: str) -> dict[str, Any]:
        """Tải một file JSON trong artifact của run và đọc nội dung."""
        with tempfile.TemporaryDirectory() as d:
            local = self.client.download_artifacts(run_id, artifact, d)
            return json.loads(Path(local).read_text(encoding="utf-8"))

    def _history(self) -> list[dict[str, Any]]:
        """Lịch sử promote lưu trong tag của registered model."""
        try:
            tags = self.client.get_registered_model(self.model_name).tags
        except Exception:  # noqa: BLE001 - model chưa đăng ký
            return []
        return json.loads(tags.get(HISTORY_TAG, "[]"))

    # ------------------------------------------------------------ write
    def new_version(self) -> str:
        """Sinh tên version mới theo thời gian UTC (vYYYYMMDD_HHMMSS)."""
        return datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M%S")

    def save(
        self,
        version: str,
        booster: xgb.Booster,
        metadata: dict[str, Any],
        reference_stats: dict[str, Any],
    ) -> str:
        """Ghi một MLflow run (params, metrics, artifacts) và đăng ký model thành version mới."""
        import mlflow
        import mlflow.xgboost

        mlflow.set_tracking_uri(self.tracking_uri)
        gate = "pass" if metadata.get("quality_gate", {}).get("passed") else "fail"
        with mlflow.start_run(experiment_id=self._experiment_id(), run_name=version):
            mlflow.set_tags(
                {
                    "app_version": version,
                    "quality_gate": gate,
                    "code_version": metadata.get("code_version", ""),
                }
            )
            mlflow.log_params(_flat_params(metadata))
            mlflow.log_metrics(_flat_metrics(metadata))
            with tempfile.TemporaryDirectory() as d:
                Path(d, "metadata.json").write_text(
                    json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                Path(d, "reference_stats.json").write_text(json.dumps(reference_stats))
                mlflow.log_artifacts(d, artifact_path="bundle")
            info = mlflow.xgboost.log_model(
                booster, name="model", registered_model_name=self.model_name, model_format="json"
            )
        mv = str(info.registered_model_version)
        self.client.set_model_version_tag(self.model_name, mv, "app_version", version)
        self.client.set_model_version_tag(self.model_name, mv, "quality_gate", gate)
        return f"models:/{self.model_name}/{mv}"

    def promote(self, version: str, reason: str = "") -> None:
        """Gán alias `production` cho version và ghi lại lịch sử promote."""
        mv = self._find(version)
        self.client.set_registered_model_alias(self.model_name, ALIAS, mv.version)
        history = self._history()
        history.append(
            {
                "version": version,
                "promoted_at": datetime.now(timezone.utc).isoformat(),
                "reason": reason,
            }
        )
        self.client.set_registered_model_tag(
            self.model_name, HISTORY_TAG, json.dumps(history[-HISTORY_SIZE:], ensure_ascii=False)
        )

    def rollback(self) -> str:
        """Quay về version production trước đó."""
        history = self._history()
        if len(history) < 2:
            raise RuntimeError("Không có version trước đó để rollback")
        previous = history[-2]["version"]
        self.promote(previous, reason=f"rollback from {history[-1]['version']}")
        return previous

    # ------------------------------------------------------------ read
    def production_version(self) -> str | None:
        """Version đang mang alias `production` (None nếu chưa có)."""
        from mlflow.exceptions import MlflowException

        try:
            mv = self.client.get_model_version_by_alias(self.model_name, ALIAS)
        except MlflowException as e:
            if e.error_code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
                return None
            raise
        return mv.tags.get("app_version")

    def list_versions(self) -> list[str]:
        """Liệt kê các version đã đăng ký, theo thứ tự tên."""
        try:
            versions = self._model_versions()
        except Exception:  # noqa: BLE001 - model chưa đăng ký
            return []
        return sorted(v.tags["app_version"] for v in versions if "app_version" in v.tags)

    def load(self, version: str | None = None) -> LoadedModel:
        """Nạp model của một version (mặc định production) kèm metadata từ MLflow."""
        import mlflow.xgboost

        version = version or self.production_version()
        if version is None:
            raise FileNotFoundError(
                f"Chưa có model nào mang alias '{ALIAS}' trong MLflow ({self.model_name}). "
                "Hãy chạy pipeline training trước."
            )
        mv = self._find(version)
        uri = f"models:/{self.model_name}/{mv.version}"
        os.environ.setdefault("MLFLOW_TRACKING_URI", self.tracking_uri)
        booster = mlflow.xgboost.load_model(uri)
        metadata = self._read_json(mv.run_id, "bundle/metadata.json")
        return LoadedModel(version=version, booster=booster, metadata=metadata, path=Path(uri))

    def metadata(self, version: str) -> dict[str, Any]:
        """Đọc metadata (metric, ngưỡng, quality gate) của một version."""
        return self._read_json(self._find(version).run_id, "bundle/metadata.json")

    def reference_stats(self, version: str | None = None) -> dict[str, Any]:
        """Đọc thống kê tham chiếu (dùng cho drift) của một version."""
        version = version or self.production_version()
        return self._read_json(self._find(str(version)).run_id, "bundle/reference_stats.json")
