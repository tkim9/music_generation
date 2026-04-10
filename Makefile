.PHONY: install run dev lint format test clean

install:
	uv sync

run:
	uv run streamlit run src/music_generation/app.py

dev:
	uv run streamlit run src/music_generation/app.py --server.runOnSave true

lint:
	uv run ruff check src/

format:
	uv run ruff format src/

test:
	uv run pytest -v

clean:
	rm -rf output/*.wav
	rm -rf __pycache__ .pytest_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
