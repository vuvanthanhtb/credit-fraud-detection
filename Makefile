PY      ?= .venv/bin/python
export PYTHONPATH := src
RUN      = $(PY) pipelines/run_pipeline.py --steps

.PHONY: help install train retrain compare registry drift monitor monitor-loop serve serve-prod \
        simulate simulate-drift bench test lint format mlflow-ui rollback docker-up docker-down \
        docker-train clean

help:            ## Liệt kê các lệnh
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-15s\033[0m %s\n",$$1,$$2}'

install:         ## Tạo venv và cài dependency
	python3 -m venv .venv && $(PY) -m pip install -e ".[dev]"

train:           ## Train trên data/raw/creditcard.csv + đánh giá + quality gate + promote
	$(RUN) train
retrain:         ## Retrain: nạp giao dịch production + nhãn phản hồi -> train
	$(RUN) ingest,train
compare:         ## So sánh RF / XGBoost / Isolation Forest / Autoencoder + báo cáo FPR/TPR
	$(RUN) compare
registry:        ## Liệt kê các version model (dấu * = đang production)
	$(PY) -m fraud_detection.training.registry list
rollback:        ## Chuyển alias production về version trước đó
	$(PY) -m fraud_detection.training.registry rollback
mlflow-ui:       ## Xem các lần train + model registry cục bộ (http://localhost:5000)
	$(PY) -m mlflow ui --backend-store-uri sqlite:///data/mlflow/mlflow.db --port 5000

drift:           ## Báo cáo data drift (PSI), exit 2 nếu drift
	$(RUN) drift
monitor:         ## Drift + hiệu năng thực tế -> tự retrain nếu cần (1 lần)
	$(RUN) monitor
monitor-loop:    ## Auto-retraining liên tục theo chu kỳ trong config
	$(PY) pipelines/run_pipeline.py --steps monitor --loop

serve:           ## Chạy API chế độ dev (http://localhost:8000/docs)
	$(PY) -m uvicorn fraud_detection.serving.app:app --host 0.0.0.0 --port 8000 --reload
serve-prod:      ## Chạy API 4 worker + metric Prometheus multiprocess
	rm -rf /tmp/fraud-prom && mkdir -p /tmp/fraud-prom && \
	PROMETHEUS_MULTIPROC_DIR=/tmp/fraud-prom WEB_CONCURRENCY=4 \
	$(PY) -m uvicorn fraud_detection.serving.app:app --host 0.0.0.0 --port 8000
simulate:        ## Phát lại giao dịch thật (phần test của creditcard.csv) vào API + gửi nhãn
	$(PY) scripts/simulate_traffic.py --n 300
simulate-drift:  ## Phát lại traffic đã bị dịch chuyển phân phối (data drift)
	$(PY) scripts/simulate_traffic.py --n 400 --drift
bench:           ## Benchmark độ trễ API (yêu cầu < 50 ms) ở 1/4/8 client đồng thời
	for c in 1 4 8; do $(PY) scripts/benchmark_latency.py --n 2000 --concurrency $$c --server-workers 4 || true; done

test:            ## Chạy unit/integration test
	$(PY) -m pytest
lint:            ## Kiểm tra code style
	$(PY) -m ruff check . && $(PY) -m ruff format --check .
format:          ## Tự format code
	$(PY) -m ruff format . && $(PY) -m ruff check --fix .

docker-up:       ## Build + chạy MLflow, pipeline (train -> production), API, monitor bằng docker compose
	mkdir -p data mlflow  # tạo trước với user hiện tại, tránh Docker tạo thư mục thuộc root
	docker compose up --build -d
docker-train:    ## Train lại trong stack docker; model qua quality gate tự lên production
	docker compose run --rm pipeline
docker-down:     ## Dừng stack docker
	docker compose down

clean:           ## Xoá model, MLflow cục bộ, log giám sát, dữ liệu production (GIỮ creditcard.csv)
	rm -rf models data/mlflow data/monitoring data/raw/production.parquet .pytest_cache .ruff_cache
