PY      ?= .venv/bin/python
export PYTHONPATH := src
RUN      = $(PY) pipelines/run_pipeline.py --steps

.PHONY: help install redis data features apply train materialize backfill pipeline retrain \
        compare serve serve-prod simulate simulate-drift simulate-new-fraud bench drift monitor \
        monitor-loop demo-retrain registry test lint format docker-up docker-down clean

help:            ## Liệt kê các lệnh
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-15s\033[0m %s\n",$$1,$$2}'

install:         ## Tạo venv và cài dependency (cần uv)
	uv venv -p 3.11 .venv && uv pip install -p .venv/bin/python -e ".[dev]"

redis:           ## Chạy Redis local bằng Docker
	docker run -d --name fraud-redis -p 6379:6379 redis:7.4-alpine

data:            ## Sinh dữ liệu giao dịch tổng hợp
	$(RUN) generate
features:        ## Tính feature batch -> offline store
	$(RUN) features
apply:           ## feast apply (đăng ký feature view)
	$(RUN) apply
train:           ## Train + đánh giá + quality gate + promote
	$(RUN) train
materialize:     ## Đẩy feature lên online store (Redis)
	$(RUN) materialize
backfill:        ## Nạp lịch sử 24h vào velocity store
	$(RUN) backfill

pipeline:        ## Chạy toàn bộ pipeline end-to-end
	$(PY) pipelines/run_pipeline.py
retrain:         ## Retrain: nạp dữ liệu production + nhãn -> feature -> train -> materialize
	$(RUN) ingest,features,apply,train,materialize
compare:         ## So sánh RF / XGBoost / Isolation Forest / Autoencoder + báo cáo FPR/TPR
	$(RUN) compare
registry:        ## Liệt kê các version model
	$(PY) -m fraud_detection.training.registry list

drift:           ## Báo cáo data drift (PSI), exit 2 nếu drift
	$(RUN) drift
monitor:         ## Drift + hiệu năng thực tế -> tự retrain nếu cần (1 lần)
	$(RUN) monitor
monitor-loop:    ## Auto-retraining liên tục theo chu kỳ trong config
	$(PY) pipelines/run_pipeline.py --steps monitor --loop
demo-retrain:    ## Kịch bản kiểm chứng model drift & auto-retrain (cần API đang chạy)
	$(PY) scripts/demo_auto_retrain.py

serve:           ## Chạy API chế độ dev (http://localhost:8000/docs)
	$(PY) -m uvicorn fraud_detection.serving.app:app --host 0.0.0.0 --port 8000 --reload
serve-prod:      ## Chạy API 4 worker + metric Prometheus multiprocess
	rm -rf /tmp/fraud-prom && mkdir -p /tmp/fraud-prom && \
	PROMETHEUS_MULTIPROC_DIR=/tmp/fraud-prom WEB_CONCURRENCY=4 \
	$(PY) -m uvicorn fraud_detection.serving.app:app --host 0.0.0.0 --port 8000
simulate:        ## Bắn traffic giả lập vào API
	$(PY) scripts/simulate_traffic.py --n 300
simulate-drift:  ## Bắn traffic đã bị dịch chuyển phân phối (data drift)
	$(PY) scripts/simulate_traffic.py --n 400 --drift
simulate-new-fraud: ## Bắn kiểu gian lận mới (card testing) -> model drift
	$(PY) scripts/simulate_traffic.py --n 400 --card-testing 8
bench:           ## Benchmark độ trễ API (yêu cầu < 50 ms) ở 1/4/8 client đồng thời
	for c in 1 4 8; do $(PY) scripts/benchmark_latency.py --n 2000 --concurrency $$c --server-workers 4 || true; done

test:            ## Chạy unit/integration test
	$(PY) -m pytest
lint:            ## Kiểm tra code style
	$(PY) -m ruff check . && $(PY) -m ruff format --check .
format:          ## Tự format code
	$(PY) -m ruff format . && $(PY) -m ruff check --fix .

docker-up:       ## Build + chạy Redis, pipeline, API bằng docker compose
	docker compose up --build -d
docker-down:     ## Dừng stack docker
	docker compose down

clean:           ## Xoá dữ liệu, model, registry sinh ra
	rm -rf data models .pytest_cache .ruff_cache
