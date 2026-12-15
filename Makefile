PY ?= python

.PHONY: help test lint fmt ingest build search api ui eval docker-build docker-up clean

help:
	@echo "make test    运行单元测试"
	@echo "make lint    静态检查"
	@echo "make ingest  解析并切分语料，输出 chunk 统计"
	@echo "make build   构建向量索引"
	@echo "make search  命令行检索（QUERY=... MODE=hybrid）"
	@echo "make api     启动 FastAPI"
	@echo "make ui      启动 Streamlit"
	@echo "make eval    跑检索实验矩阵"

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests scripts

fmt:
	$(PY) -m ruff format src tests scripts

ingest:
	$(PY) scripts/inspect_chunking.py --dir data/corpus

build:
	$(PY) scripts/build_index.py --corpus data/corpus

search:
	$(PY) scripts/search_index.py --query "$(QUERY)" --mode $(or $(MODE),hybrid)

api:
	$(PY) -m uvicorn rag.api.main:app --app-dir src --reload --port 8000

ui:
	$(PY) -m streamlit run frontend/streamlit_app.py

eval:
	$(PY) scripts/run_experiments.py --embedder bge --output docs/experiments.md

docker-build:
	docker compose build

docker-up:
	docker compose up

clean:
	$(PY) -c "import shutil;[shutil.rmtree(p,ignore_errors=True) for p in ['.pytest_cache','.ruff_cache','htmlcov']]"
