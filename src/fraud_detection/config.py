"""Nạp cấu hình từ configs/config.yaml, cho phép ghi đè bằng biến môi trường.

Biến môi trường hỗ trợ:
    FRAUD_CONFIG              đường dẫn file config (mặc định configs/config.yaml)
    FRAUD_PROJECT_ROOT        thư mục gốc dự án (mặc định: suy ra từ vị trí file này)
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(
    os.environ.get("FRAUD_PROJECT_ROOT", Path(__file__).resolve().parents[2])
).resolve()


class Config(dict):
    """dict có thêm helper truy cập đường dẫn tuyệt đối."""

    def path(self, key: str) -> Path:
        """Trả về đường dẫn tuyệt đối của khóa trong mục paths của cấu hình."""
        p = Path(self["paths"][key])
        return p if p.is_absolute() else PROJECT_ROOT / p


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Gộp đệ quy hai dict cấu hình; giá trị của override được ưu tiên."""
    out = dict(base)
    for k, v in override.items():
        out[k] = (
            _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
        )
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    """Đọc YAML; hỗ trợ khóa `extends: <file>` để chỉ ghi đè một phần cấu hình gốc."""
    with open(path, encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}
    parent = raw.pop("extends", None)
    return _deep_merge(_read_yaml(path.parent / parent), raw) if parent else raw


@lru_cache(maxsize=1)
def load_config() -> Config:
    """Đọc file cấu hình (có cache) và trả về đối tượng Config."""
    cfg_path = Path(os.environ.get("FRAUD_CONFIG", PROJECT_ROOT / "configs" / "config.yaml"))
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    return Config(_read_yaml(cfg_path))
