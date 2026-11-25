index:
	/goinfre/$USER/rag-venv/bin/python -m src index

search:
	/goinfre/$USER/rag-venv/bin/python -m src search "what is vLLM?"

install:
	uv add torch --index pytorch-cpu=https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
	UV_PROJECT_ENVIRONMENT=/goinfre/$USER/rag-venv uv add transformers

run:
	export UV_PROJECT_ENVIRONMENT=/goinfre/$USER/rag-venv
	/goinfre/$USER/rag-venv/bin/python -m src pipeline