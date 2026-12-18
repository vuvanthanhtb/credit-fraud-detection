"""Model registry: versioning, promote và rollback model.

Hai backend cùng một giao diện, chọn bằng `registry.backend` trong cấu hình
(hoặc biến môi trường MODEL_REGISTRY_BACKEND), qua hàm `get_registry(cfg)`:
  * mlflow  MLflow Model Registry (xem training/mlflow_registry.py), dùng cho production
  * local   thư mục trên đĩa (dưới đây), dùng cho test và khi không có MLflow

Cấu trúc thư mục của backend local:
models/
├── versions/
│   └── <version>/
│       ├── model.json            # XGBoost booster (định dạng native, portable)
│       ├── metadata.json         # feature list, threshold, metrics, params, data window
│       └── reference_stats.json  # phân phối feature lúc train (cho drift monitoring)
└── production.json               # con trỏ tới version đang chạy production (+ lịch sử)
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import xgboost as xgb

VERSION_PATTERN = re.compile(r"v\d{8}_\d{6}")


@dataclass
class LoadedModel:
    version: str
    booster: xgb.Booster
    metadata: dict[str, Any]
    path: Path

    @property
    def features(self) -> list[str]:
        """Danh sách feature theo đúng thứ tự model cần."""
        return self.metadata["features"]

    @property
    def threshold(self) -> float:
        """Ngưỡng REVIEW đã chọn khi train."""
        return float(self.metadata["threshold"])


class ModelRegistry:
    def __init__(self, root: Path):
        """Khởi tạo registry tại thư mục gốc cho trước."""
        self.root = Path(root)
        self.versions_dir = self.root / "versions"
        self.pointer = self.root / "production.json"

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
    ) -> Path:
        """Lưu model, metadata và thống kê tham chiếu vào thư mục của version."""
        path = self.versions_dir / version
        path.mkdir(parents=True, exist_ok=False)
        booster.save_model(str(path / "model.json"))
        (path / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
        (path / "reference_stats.json").write_text(json.dumps(reference_stats))
        return path

    def promote(self, version: str, reason: str = "") -> None:
        """Đưa một version lên production và ghi lại lịch sử (ghi file atomic)."""
        if not (self.versions_dir / version / "model.json").exists():
            raise FileNotFoundError(f"Không tìm thấy model version {version}")
        state = self._read_pointer()
        history = state.get("history", [])
        history.append(
            {
                "version": version,
                "promoted_at": datetime.now(timezone.utc).isoformat(),
                "reason": reason,
            }
        )
        state = {"version": version, "history": history[-20:]}
        tmp = self.pointer.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False))
        tmp.replace(self.pointer)  # ghi atomic

    def rollback(self) -> str:
        """Quay về version production trước đó."""
        state = self._read_pointer()
        history = state.get("history", [])
        if len(history) < 2:
            raise RuntimeError("Không có version trước đó để rollback")
        previous = history[-2]["version"]
        self.promote(previous, reason=f"rollback from {state['version']}")
        return previous

    # ------------------------------------------------------------ read
    def _read_pointer(self) -> dict[str, Any]:
        """Đọc file production.json (chưa có thì trả về dict rỗng)."""
        if not self.pointer.exists():
            return {}
        return json.loads(self.pointer.read_text())

    def production_version(self) -> str | None:
        """Version đang chạy production (None nếu chưa có)."""
        return self._read_pointer().get("version")

    def list_versions(self) -> list[str]:
        """Liệt kê các version đã lưu, theo thứ tự tên."""
        if not self.versions_dir.exists():
            return []
        return sorted(p.name for p in self.versions_dir.iterdir() if (p / "model.json").exists())

    def load(self, version: str | None = None) -> LoadedModel:
        """Nạp model của một version (mặc định production) kèm metadata."""
        version = version or self.production_version()
        if version is None:
            raise FileNotFoundError(
                f"Chưa có model production trong {self.root}. Hãy chạy pipeline training trước."
            )
        if not VERSION_PATTERN.fullmatch(version):
            raise FileNotFoundError(f"Tên version không hợp lệ: {version!r}")
        path = self.versions_dir / version
        if not (path / "model.json").exists():
            raise FileNotFoundError(f"Không tìm thấy model version {version}")
        booster = xgb.Booster()
        booster.load_model(str(path / "model.json"))
        metadata = json.loads((path / "metadata.json").read_text())
        return LoadedModel(version=version, booster=booster, metadata=metadata, path=path)

    def metadata(self, version: str) -> dict[str, Any]:
        """Đọc metadata (metric, ngưỡng, quality gate) của một version."""
        return json.loads((self.versions_dir / version / "metadata.json").read_text())

    def reference_stats(self, version: str | None = None) -> dict[str, Any]:
        """Đọc thống kê tham chiếu (dùng cho drift) của một version."""
        version = version or self.production_version()
        return json.loads((self.versions_dir / str(version) / "reference_stats.json").read_text())


def get_registry(cfg):
    """Tạo registry theo cấu hình: MLflow hoặc thư mục local."""
    backend = os.environ.get("MODEL_REGISTRY_BACKEND", cfg["registry"]["backend"])
    if backend == "local":
        return ModelRegistry(cfg.path("model_registry"))
    if backend == "mlflow":
        from fraud_detection.training.mlflow_registry import MlflowModelRegistry

        return MlflowModelRegistry.from_config(cfg)
    raise ValueError(f"registry.backend không hợp lệ: {backend!r} (chọn local | mlflow)")


def main() -> None:
    """CLI: python -m fraud_detection.training.registry {list|current|promote <version>|rollback}"""
    import argparse

    from fraud_detection.config import load_config

    parser = argparse.ArgumentParser(description="Quản lý model registry")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("current")
    sub.add_parser("rollback")
    p = sub.add_parser("promote")
    p.add_argument("version")
    args = parser.parse_args()

    reg = get_registry(load_config())
    if args.cmd == "list":
        prod = reg.production_version()
        for v in reg.list_versions():
            meta = reg.metadata(v)
            test = meta["metrics"]["test"]
            gate = "pass" if meta["quality_gate"]["passed"] else "FAIL"
            mark = "*" if v == prod else " "
            print(f"{mark} {v}  pr_auc={test['pr_auc']:.4f}  recall={test['recall']:.3f}  {gate}")
    elif args.cmd == "current":
        print(reg.production_version() or "")
    elif args.cmd == "promote":
        reg.promote(args.version, reason="manual")
        print(f"production -> {args.version}")
    else:
        print(f"production -> {reg.rollback()}")


if __name__ == "__main__":
    main()
