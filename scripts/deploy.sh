#!/usr/bin/env bash
# Chạy trên máy chủ production (CI/CD gọi qua SSH, hoặc chạy tay):
#   IMAGE=ghcr.io/<repo>:<commit> DEPLOY_PATH=/opt/credit-fraud-detection bash deploy.sh
# (image public, hoặc đã `docker login ghcr.io` sẵn trên máy chủ)
# Các bước: kéo image mới -> bật MLflow -> train (model qua quality gate được gán alias
# "production" trong MLflow) -> khởi động lại API + monitor -> chờ API sẵn sàng với model production.
set -euo pipefail

: "${IMAGE:?Thiếu biến IMAGE}"
: "${DEPLOY_PATH:?Thiếu biến DEPLOY_PATH}"
export IMAGE
cd "$DEPLOY_PATH"

if [[ ! -f data/raw/creditcard.csv ]]; then
  echo "Thiếu $DEPLOY_PATH/data/raw/creditcard.csv trên máy chủ: hãy copy dữ liệu được cấp lên trước." >&2
  exit 1
fi
mkdir -p data mlflow

# Đăng nhập GHCR bằng token CI gửi qua stdin (nếu có) chỉ trong lúc kéo image, sau đó đăng xuất
GHCR_TOKEN=""
if [[ ! -t 0 ]]; then read -r GHCR_TOKEN || true; fi
if [[ -n "$GHCR_TOKEN" ]]; then
  printf '%s' "$GHCR_TOKEN" | docker login ghcr.io -u "${GHCR_USER:?}" --password-stdin
  trap 'docker logout ghcr.io >/dev/null 2>&1 || true' EXIT
fi
if [[ "${SKIP_PULL:-0}" != 1 ]]; then  # SKIP_PULL=1: dùng image có sẵn trên máy
  docker compose pull --quiet mlflow pipeline api monitor
fi

echo "==> MLflow server"
docker compose up -d --no-build --wait mlflow

echo "==> Train + quality gate + promote (alias production trong MLflow)"
docker compose run --rm -T pipeline </dev/null

echo "==> Cập nhật API và monitor sang image mới"
# --no-deps: không chạy lại service pipeline (đã train ở bước trên)
docker compose up -d --no-build --no-deps api monitor

echo "==> Chờ API nạp đúng model đang mang alias production"
# API đang chạy (cùng image) không bị tạo lại: watcher của nó tự chuyển model trong <= 30 giây
expected=$(docker compose exec -T api python -m fraud_detection.training.registry current 2>/dev/null \
  | tail -n 1 || true)
for _ in $(seq 1 30); do
  if out=$(curl -fs "http://localhost:${API_PORT:-8000}/ready") \
    && [[ -z "$expected" || "$out" == *"\"$expected\""* ]]; then
    echo "API sẵn sàng: $out"
    docker image prune -f >/dev/null
    exit 0
  fi
  sleep 5
  [[ -n "$expected" ]] || expected=$(docker compose exec -T api python -m \
    fraud_detection.training.registry current 2>/dev/null | tail -n 1 || true)
done
echo "API không phục vụ model production (${expected:-?}) sau 150 giây" >&2
docker compose logs --tail 50 api >&2
exit 1
