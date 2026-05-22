# Replayable No-LLM Mini-RAG Pipeline

This project is a replayable mini-RAG pipeline that reads a small knowledge base, chunks documents, retrieves relevant chunks for each query, generates deterministic answers from the retrieved text, evaluates retrieval quality, and validates the generated artifacts.

The implementation intentionally covers the core required pipeline only: chunking, retrieval, answer generation, evaluation, validation, and this README.

## No LLM Usage

This implementation does not use an LLM. No LLM is used anywhere in this pipeline.

Answer generation is deterministic and extractive over retrieved chunks only. The pipeline selects supported text from the retrieved context and cites the chunk it used, or returns an `insufficient_context` answer when the retrieved chunks do not contain enough support.

Because no LLM calls are made, `llm_calls.jsonl` is not generated.

## Inputs

- `kb/`: source knowledge-base `.txt` documents.
- `queries.json`: input questions and expected retrieval targets.

Knowledge-base documents are parsed from their internal headers, not from filenames or filesystem order:

```text
Title: Example Document Title
Section: Example Section

Document body text...
```

`Title:` supplies the document title and `Section:` supplies the section metadata used in chunks and citations.

## Run the Pipeline

```bash
python pipeline.py
```

## Generated Core Artifacts

Running the pipeline writes the required core artifacts under `artifacts/`:

- `artifacts/chunks.json`: parsed and chunked document content.
- `artifacts/retrieval.json`: top-k lexical retrieval results per query.
- `artifacts/answers.json`: deterministic extractive answers with citations when supported.
- `artifacts/eval.json`: per-query retrieval status records and summary metrics.

## Validation

```bash
python validate.py
```

Validation checks that the required prompt artifacts are present and internally consistent. In summary, it verifies:

- `queries.json`, `artifacts/chunks.json`, `artifacts/retrieval.json`, `artifacts/answers.json`, and `artifacts/eval.json` exist and contain valid JSON with the expected top-level shapes.
- Every query ID is processed exactly once in retrieval, answers, and evaluation records.
- Retrieval results include at least the required top-k chunk entries, with numeric scores and chunk/document metadata.
- Answer labels are from the allowed set, grounded answers include citations, and citations match the required format.
- Citations refer only to chunks retrieved for the same query and their document titles match the retrieved chunk metadata.
- Evaluation records use allowed retrieval statuses and the summary includes required retrieval metrics such as hit counts and top-3 hit rate.

## Tests

```bash
python -m unittest discover -v
```

## Deferred Extensions

The following should-attempt extensions are intentionally deferred from this first implementation:

- `grounding_check.json`
- `chunking_comparison.json`
- `POST /answer` API
