
PROJECT_DIR := $(CURDIR)

UV_PROJECT_ENVIRONMENT := /goinfre/rag-venv
export UV_PROJECT_ENVIRONMENT

PYTHON := uv run python
HF_HOME := $(HOME)/huggingface-cache


index:
	HF_HOME=$(HF_HOME) $(PYTHON) -m src index -k 5

index-hybrid: index
	HF_HOME=$(HF_HOME) $(PYTHON) -m src index_hybrid

search:
	HF_HOME=$(HF_HOME) $(PYTHON) -m src search "$(QUERY)" --k $(K)

answer_docs:
	HF_HOME=$(HF_HOME) $(PYTHON) -m src answer_dataset \
		--dataset_paths '["data/datasets/UnansweredQuestions/dataset_docs_public.json"]' \
		--save_directory data/output/search_results_and_answer/UnansweredQuestions \
		--k 5

answer_code:
	HF_HOME=$(HF_HOME) $(PYTHON) -m src answer_dataset \
		--dataset_paths '["data/datasets/UnansweredQuestions/dataset_code_public.json"]' \
		--save_directory data/output/search_results_and_answer/UnansweredQuestions \
		--k 5

search_dataset:
	HF_HOME=$(HF_HOME) $(PYTHON) -m src search_dataset --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json --k 5 --save_directory data/processed --filename dataset_results_docs.json --hybrid True
	HF_HOME=$(HF_HOME) $(PYTHON) -m src search_dataset --dataset_path data/datasets/AnsweredQuestions/dataset_code_public.json --k 5 --save_directory data/processed --filename dataset_results_code.json --hybrid True

install:
	uv lock
	uv sync --locked

run:
	HF_HOME=$(HF_HOME) $(PYTHON) -m src pipeline

clean:
	rm -rf src/__pycache__
	rm -rf src/chunking/__pycache__
	rm -rf src/cli/__pycache__
	rm -rf src/evaluation/__pycache__
	rm -rf src/indexing/__pycache__
	rm -rf src/ingestion/__pycache__
	rm -rf src/model/__pycache__
	rm -rf src/pipeline/__pycache__
	rm -rf src/search/__pycache__
	rm -rf src/utils/__pycache__
	rm -rf src/indexing/.index.py.swo src/indexing/index.py.save
	rm -rf src/embeddings/__pycache__

answer:
	@test -n "$(QUERY)" || (echo 'Usage: make answer QUERY="your question"'; exit 1)
	HF_HOME=$(HF_HOME) $(PYTHON) -m src answer "$(QUERY)" -k 5

evaluate:
	HF_HOME=$(HF_HOME) $(PYTHON) -m src evaluate --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json --student_search_results data/processed/dataset_results_docs.json
	HF_HOME=$(HF_HOME) $(PYTHON) -m src evaluate --dataset_path data/datasets/AnsweredQuestions/dataset_code_public.json --student_search_results data/processed/dataset_results_code.json

embedding:
	HF_HOME=$(HF_HOME) $(PYTHON) -m src.embeddings.embedder

lint:
	uv run flake8 src/ && uv run mypy src/ --warn-return-any \
		--warn-unused-ignores \
		--ignore-missing-imports \
		--disallow-untyped-defs \
		--check-untyped-defs