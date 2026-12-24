deno task check
deno task doctor
cd py
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest -v
cd ..
