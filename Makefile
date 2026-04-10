setup:
	python -m venv .venv && . .venv/bin/activate; pip install -U pip; pip install -e .

test:
	. .venv/bin/activate; pytest

run-api:
	. .venv/bin/activate; uvicorn app.api:app --host 0.0.0.0 --port 8000
