index:
	uv run python -m src index

search:
	uv run python -m src search "cuda"

install:
	uv add torch --index pytorch-cpu=https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
	UV_PROJECT_ENVIRONMENT=/goinfre/$USER/rag-venv uv add transformers