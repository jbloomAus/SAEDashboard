install:
	uv sync --extra neuronpedia

format:
	uv run black .
	uv run isort .

lint:
	uv run flake8 .
	uv run black --check .
	uv run isort --check-only --diff .

check-type:
	uv run pyright .

test:
	uv run pytest --cov=sae_dashboard --cov-report=term-missing tests/unit

check-ci:
	make format
	make lint
	make check-type
	make test

profile-memory-unit:
	uv run pytest --memray tests/unit

profile-speed-unit:
	uv run pytest tests/unit --profile-svg -k "test_SaeVisData_create_results_look_reasonable[Default]"
	open prof/combined.svg
