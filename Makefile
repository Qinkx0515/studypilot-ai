.PHONY: install run test eval docker

install:
	python -m pip install -e '.[test]'

run:
	uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload

test:
	pytest

eval:
	python -m app.evaluate --dataset evals/golden_cases.json -k 5

docker:
	docker compose up --build
