*This project has been created as part of the 42 curriculum by sarasarbout.*

# RAG against the machine

## Description

RAG against the machine is a retrieval-augmented question-answering project
built around the vLLM source tree. It indexes Python and Markdown files, finds
relevant source passages for a question, and can either return those passages
or use them as grounded context for a language model answer.

The project also provides dataset search and source-recall evaluation
commands, so retrieval quality can be measured against questions with known
source locations.

## System architecture

The pipeline is made up of these components:

1. **Ingestion** scans `data/raw/vllm-0.10.1/` for Python and Markdown files
   and loads their text and paths.
2. **Chunking** segments source code and documentation while retaining file
   paths and character offsets.
3. **Indexing** builds BM25 term-frequency statistics and saves chunks and
   lexical data as JSON under `data/processed/`. A separate command builds
   normalized sentence-transformer embeddings when hybrid retrieval is needed.
4. **Retrieval** ranks passages using BM25, semantic similarity, or both.
   Hybrid dataset search combines BM25 and semantic rankings with reciprocal
   rank fusion (RRF).
5. **Answer generation** builds a context from retrieved passages and asks
   `Qwen/Qwen3-0.6B` to answer using that context. The answer prompt directs
   the model not to guess when the context is insufficient.

The `search`, `answer`, and default `search_dataset` commands use BM25
retrieval. Dataset search can also use hybrid BM25-plus-semantic retrieval
when explicitly requested.

## Chunking strategy

- **Python:** top-level AST elements (functions, classes, imports, and other
  statements) form chunks. Oversized chunks are split at newline boundaries
  where possible, with a default maximum of 2,000 characters and 200
  characters of overlap. Comments not already covered by a code chunk are
  also indexed.
- **Markdown:** headings define sections, and parent headings are prepended
  to child section content to retain context. Sections are split near newline
  boundaries using the same default size and overlap.
- Each chunk keeps its source path and character offsets, which are used to
  report citations and to calculate source-recall scores.

## Retrieval method

The lexical retriever uses BM25. It tokenizes both chunk content and file
paths, calculates term frequency and inverse document frequency, then ranks
chunks by BM25 score. Its current parameters are `k1 = 0.6` and `b = 0.6`.
The lexical index is loaded once per `Search` instance and reused across
dataset queries instead of being deserialized for every question.

The semantic retriever encodes each chunk and query with
`sentence-transformers/all-MiniLM-L6-v2`. Embeddings are normalized, so their
dot product ranks passages by cosine similarity.

For hybrid dataset search, the retriever obtains candidates from both
rankings and applies reciprocal rank fusion:

`RRF(chunk) = sum(1 / (60 + rank))`

The default candidate pool is at least 10 passages per retriever, and
duplicate passages are merged using their file path and character offsets.
The top `k` fused results are returned.

## Performance analysis

The evaluator reports recall as the percentage of questions for which a
retrieved source overlaps an expected source interval in the same file. Use
the evaluation command below to calculate Recall@k for a completed
search-results file.

The latest retrieval run indexed the corpus in 14 seconds and processed both
100-question datasets in 45 seconds total. A local check using the documented
IoU > 0.05 rule measured 80% docs recall and 65% code recall at the top five.
The supplied Moulinette binary is Linux x86-64 and cannot run on macOS ARM64,
so those recall figures have not yet been confirmed by the official evaluator.
Embeddings and the generation model run on CPU in the current implementation.

## Design decisions

- The project combines exact lexical matching (BM25) with semantic matching
  (sentence embeddings) for dataset retrieval, helping cover both named
  symbols and conceptually phrased questions.
- RRF combines ranks rather than trying to compare BM25 and cosine-similarity
  scores on different scales.
- JSON stores chunks and lexical statistics in a readable form, while NumPy
  stores the embedding matrix for efficient similarity calculations.
- Character offsets are retained so results can be cited and evaluated
  against annotated source spans.
- Answer generation is constrained by a prompt to use retrieved context and
  disclose insufficient evidence.

## Challenges faced

- Source code and Markdown need different segmentation: AST elements preserve
  code structure, while headings preserve documentation hierarchy.
- Long source elements must be split without losing all neighboring context;
  newline-aware boundaries and a small overlap help address this.
- BM25 and embedding scores use different scales, so hybrid retrieval combines
  their rankings with RRF.
- The most recent recorded indexing attempt did not finish, so its retrieval
  quality could not be measured. Rebuild the index and run the evaluation
  steps below to produce current measurements.

## Instructions

### Requirements and installation

- Python 3.13 or later
- [uv](https://docs.astral.sh/uv/)
- The vLLM source corpus at `data/raw/vllm-0.10.1/`

Install the locked project dependencies:

```bash
uv sync --locked
```

The hybrid-indexing and answering runs may download their models from
Hugging Face.

### Build the index

From the repository root, run:

```bash
uv run python -m src index --max_chunk_size 2000 --k 5
```

This writes chunk data and BM25 statistics to `data/processed/` without
loading the embedding model. This is the lexical index used by the exam
retrieval script.

To enable hybrid retrieval, build embeddings separately after indexing:

```bash
uv run python -m src index_hybrid
```

The `make index-hybrid` (or `make index-semantic`) target runs `make index`
first if you prefer one command to build both stages.

Rebuild the lexical index after changing the source corpus or chunking
settings, then rerun `index_hybrid` if you need hybrid retrieval.

## Example usage

Search the indexed source:

```bash
make search QUERY="How does vLLM handle scheduling?"
```

Generate a context-grounded answer:

```bash
make answer QUERY="How does vLLM handle scheduling?"
```

Run retrieval over an unanswered dataset. Scope the output directory by
dataset group so matching filenames from different datasets cannot overwrite
each other:

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

Score the retrieved source ranges with Moulinette, passing student results
first and the matching answered dataset second:

```bash
./moulinette evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 10 --max_context_length 2000
```

Generate answers from the saved search results:

```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

`make search_dataset` searches both public unanswered datasets and saves them
under `data/output/search_results/UnansweredQuestions/`. Run `make answer_docs`
or `make answer_code` to generate answers from those results. By default,
`make answer_docs` writes
`data/output/search_results_and_answer/UnansweredQuestions/dataset_docs_public.json`,
and `make answer_code` writes
`data/output/search_results_and_answer/UnansweredQuestions/dataset_code_public.json`.
`make run` indexes, searches both datasets, and generates both answer files.
Override the default data locations by passing Make variables, for example:
`make search_dataset UNANSWERED_DATASET_DIR=/path/to/datasets SEARCH_RESULTS_DIR=/path/to/results`.
The Makefile also accepts `ANSWERED_DATASET_DIR`, `ANSWER_OUTPUT_DIR`, and
`DATASET_K` for evaluation, answer generation, and dataset-search result count.

## Resources

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) — foundational RAG paper.
- [Sentence Transformers documentation](https://www.sbert.net/) — text embedding and similarity search.
- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/) — model loading and text generation.
- [BM25 and Beyond: Modern Search Engines](https://www.elastic.co/blog/practical-bm25-part-2-the-bm25-algorithm-and-its-variables) — BM25 ranking background.
- [Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods](https://doi.org/10.1145/1571941.1572114) — RRF reference.
- [Pydantic documentation](https://docs.pydantic.dev/) — data validation and models.

### AI usage

For this maintenance pass, AI assistance was used to inspect the project,
identify and correct flake8/mypy issues, and help me to create this README. It was not used
to generate the source corpus, train the models, create retrieval answers, or
produce evaluation scores.
