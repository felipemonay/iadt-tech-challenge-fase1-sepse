.PHONY: help install lint test serve docker-serve docker-notebook clean

help:
	@echo "Targets disponíveis:"
	@echo "  install         Cria venv e instala dependências"
	@echo "  test            Roda smoke tests pytest"
	@echo "  serve           Sobe API FastAPI local (porta 8000)"
	@echo "  docker-serve    Builda e sobe imagem de inferência"
	@echo "  docker-notebook Builda e sobe imagem Jupyter"
	@echo "  clean           Remove caches"

install:
	python3 -m venv .venv
	./.venv/bin/pip install --upgrade pip
	./.venv/bin/pip install -r requirements.txt

test:
	PYTHONPATH=src pytest -q

serve:
	PYTHONPATH=src uvicorn tc_sepse.api:app --reload --host 0.0.0.0 --port 8000

docker-serve:
	docker build --target serve -t tc-sepse:serve .
	docker run --rm -p 8000:8000 tc-sepse:serve

docker-notebook:
	docker build --target notebook -t tc-sepse:notebook .
	docker run --rm -p 8888:8888 -v "$$(pwd)":/work tc-sepse:notebook

clean:
	rm -rf .pytest_cache __pycache__ src/**/__pycache__ tests/__pycache__ .coverage htmlcov
