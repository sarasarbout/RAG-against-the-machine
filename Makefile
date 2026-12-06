PROJECT_DIR := $(CURDIR)
PYTHON := uv run python
HF_HOME := $(HOME)/huggingface-cache
K ?= 5
DATASET_K ?= 10

UNANSWERED_DATASET_DIR ?= data/datasets/UnansweredQuestions
ANSWERED_DATASET_DIR ?= data/datasets/AnsweredQuestions
SEARCH_RESULTS_DIR ?= data/output/search_results/UnansweredQuestions
ANSWER_OUTPUT_DIR ?= data/output/search_results_and_answer/UnansweredQuestions

DOCS_DATASET_PATH ?= $(UNANSWERED_DATASET_DIR)/dataset_docs_public.json
CODE_DATASET_PATH ?= $(UNANSWERED_DATASET_DIR)/dataset_code_public.json
DOCS_ANSWERED_DATASET_PATH ?= $(ANSWERED_DATASET_DIR)/dataset_docs_public.json
CODE_ANSWERED_DATASET_PATH ?= $(ANSWERED_DATASET_DIR)/dataset_code_public.json
DOCS_SEARCH_RESULTS_PATH ?= $(SEARCH_RESULTS_DIR)/dataset_docs_public.json
CODE_SEARCH_RESULTS_PATH ?= $(SEARCH_RESULTS_DIR)/dataset_code_public.json

.PHONY: index index-semantic index-hybrid search answer_docs answer_code \
	search_dataset install run clean answer evaluate embedding lint debug

index:
	HF_HOME=$(HF_HOME) $(PYTHON) -m src index --max_chunk_size 2000 -k $(K)

index-semantic: index
	HF_HOME=$(HF_HOME) $(PYTHON) -m src index_hybrid

index-hybrid: index-semantic

search: index
	@test -n "$(QUERY)" || { echo 'Usage: make search QUERY="your question"'; exit 1; }
	HF_HOME=$(HF_HOME) $(PYTHON) -m src search "$(QUERY)" --k "$(K)"

answer_docs: search_dataset
	HF_HOME=$(HF_HOME) $(PYTHON) -m src answer_dataset \
		--student_search_results_path "$(DOCS_SEARCH_RESULTS_PATH)" \
		--save_directory "$(ANSWER_OUTPUT_DIR)"

answer_code: search_dataset
	HF_HOME=$(HF_HOME) $(PYTHON) -m src answer_dataset \
		--student_search_results_path "$(CODE_SEARCH_RESULTS_PATH)" \
		--save_directory "$(ANSWER_OUTPUT_DIR)"

search_dataset: index
	HF_HOME=$(HF_HOME) $(PYTHON) -m src search_dataset \
		--dataset_path "$(DOCS_DATASET_PATH)" \
		--k "$(DATASET_K)" \
		--save_directory "$(SEARCH_RESULTS_DIR)"
	HF_HOME=$(HF_HOME) $(PYTHON) -m src search_dataset \
		--dataset_path "$(CODE_DATASET_PATH)" \
		--k "$(DATASET_K)" \
		--save_directory "$(SEARCH_RESULTS_DIR)"

install:
	uv lock
	uv sync --locked

run: answer_docs answer_code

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

answer: index
	@test -n "$(QUERY)" || { echo 'Usage: make answer QUERY="your question"'; exit 1; }
	HF_HOME=$(HF_HOME) $(PYTHON) -m src answer "$(QUERY)" --k "$(K)"

evaluate: search_dataset
	HF_HOME=$(HF_HOME) $(PYTHON) -m src evaluate --dataset_path "$(DOCS_ANSWERED_DATASET_PATH)" --student_search_results "$(DOCS_SEARCH_RESULTS_PATH)"
	HF_HOME=$(HF_HOME) $(PYTHON) -m src evaluate --dataset_path "$(CODE_ANSWERED_DATASET_PATH)" --student_search_results "$(CODE_SEARCH_RESULTS_PATH)"

embedding:
	HF_HOME=$(HF_HOME) $(PYTHON) -m src.embeddings.embedder

lint:
	uv run flake8 src/ && mypy src/ --warn-return-any \
		--warn-unused-ignores \
		--ignore-missing-imports \
		--disallow-untyped-defs \
		--disallow-untyped-calls

debug:
	$(PYTHON) -m pdb -m src
