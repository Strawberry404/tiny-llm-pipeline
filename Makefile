# On Windows, `make` is not installed by default: run the commands in Stage7.md instead.
.PHONY: test lint api docker-build docker-run up down eval-api

test:
	pytest -v

lint:
	ruff check .

api:
	cd src && uvicorn Stage7.app:app --port 8000

docker-build:
	docker build -t tiny-llm-api .

docker-run:
	docker run --rm -p 8000:8000 -e LLAMA_URL=http://host.docker.internal:8081 tiny-llm-api

up:
	docker compose up --build

down:
	docker compose down

eval-api:
	python src/Stage7/stage7_eval_api.py --url http://localhost:8000
