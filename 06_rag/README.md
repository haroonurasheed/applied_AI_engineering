# 06 — Retrieval-Augmented Generation (RAG)

**Status:** complete · 122 offline tests · 100% coverage of `src/` · `ruff` and `mypy --strict` clean ·
**not yet verified against the live OpenAI/Anthropic APIs** (see [Limitations](#limitations-and-open-items))

Answer questions from a document set **with verified citations**. The pipeline loads documents, chunks
them, embeds the chunks, stores them in a small **NumPy in-memory vector index**, retrieves the best
matches for a question, assembles a safe prompt, asks a model for a structured answer, and then
*mechanically checks* the citations. The default demo needs no keys and no network.

## Layout

```
06_rag/
├── README.md
├── data/
│   ├── docs/                 # six fictional support documents (Markdown)
│   └── eval_cases.json       # known-answer retrieval fixtures (14 answerable, 2 out of scope)
├── src/
│   ├── __init__.py           # registers module 03 as `function_calling` (→ 02 `llm_apis`)
│   ├── documents.py          # Document / Chunk, hardened directory loader
│   ├── chunking.py           # heading → paragraph → sentence → window chunking with overlap
│   ├── embeddings.py         # Embedder interface, HashingEmbedder (offline), OpenAIEmbedder (live)
│   ├── vector_index.py       # exact cosine search, filters, atomic updates, no-pickle persistence
│   ├── ingestion.py          # idempotent ingest: hash-based change detection, embed-then-swap
│   ├── retriever.py          # embed query → search → score threshold
│   ├── generation.py         # prompt assembly, structured answer, citation validation, refusal policy
│   ├── offline_llm.py        # ExtractiveClient: deterministic stand-in model for the demo
│   ├── rag_tool.py           # `search_knowledge_base` as a module 03 tool (usable by module 04 agents)
│   ├── evaluation.py         # hit rate, MRR, abstention over known-answer cases
│   ├── config.py             # RagSettings: OPENAI_EMBEDDING_MODEL from the environment
│   └── examples/rag_demo.py  # offline demo (default) or live with --embedder/--provider
└── tests/                    # one test file per source module (+ conftest.py, helpers.py)
```

## Setup and commands

```bash
# from the repository root, with the venv active
pip install -r requirements-dev.txt        # adds numpy>=2.0

cd 06_rag
python -m src.examples.rag_demo                                   # offline: no keys, no network
python -m src.examples.rag_demo "How long is the warranty on electronics?"

# live and billed; needs keys AND model names in .env (exits with status 2 and a message otherwise)
python -m src.examples.rag_demo --embedder openai --provider anthropic "How do refunds work?"

pytest 06_rag --cov=06_rag/src --cov-report=term-missing           # from the repository root
```

Live mode reads `OPENAI_EMBEDDING_MODEL` (embeddings), `OPENAI_MODEL` / `ANTHROPIC_MODEL` (answers) and the
API keys from `.env`. Model IDs are never in code — check the provider docs for current names.
Anthropic offers no embeddings endpoint, so embeddings are either the offline hashing embedder or OpenAI.

## How it works

| Stage | What happens | Why it matters |
|---|---|---|
| **Load** | Recursive, sorted read of `.md`/`.txt`; skips symlinks, files outside the root, oversized, non-UTF-8 or blank files; strips control characters; SHA-256 per document | A corpus is untrusted input; a symlink must not leak `/etc/passwd` into answers |
| **Chunk** | Split at Markdown headings, pack paragraphs up to `max_chars` (600), fall back to sentences, then fixed windows; ~80 characters of word-aligned overlap; heading kept with each chunk | Chunks must be small enough to be specific and large enough to be self-contained |
| **Embed** | Text → unit-length `float32` vector (`HashingEmbedder` offline, `OpenAIEmbedder` live) | Similar meaning (or, offline, similar words) → similar vectors |
| **Index** | `VectorIndex`: one matrix, search = matrix–vector product (cosine = dot product of unit vectors) | Exact and ~40 lines of NumPy; fine up to tens of thousands of chunks |
| **Retrieve** | Embed the query, take top-k, drop everything below `min_score` | The threshold is what lets the system say "nothing relevant" |
| **Prompt** | Escaped `<context id="n" source=… section=…>` blocks, then the question | Delimiters + escaping stop documents from closing the block or forging a new one |
| **Answer** | Module 02 `get_structured` → `{answer, citations, answerable}` (JSON repair included) | Structured output is checkable output |
| **Verify** | Cited numbers must be real context blocks; invalid ones are dropped and reported; an "answerable" answer with no valid citation is rejected | A citation the model invented is worse than none |

### Answer policy (tested)

| Status | Meaning | Model called? |
|---|---|---|
| `answered` | Answer plus ≥1 verified citation | yes |
| `no_context` | Nothing scored above `min_score` | **no** (cheaper, and removes the main hallucination path) |
| `not_answerable` | The model says the context lacks the answer | yes |
| `uncited` | The model answered but cited nothing valid → rejected | yes |

### Ingestion guarantees

* **Idempotent:** documents are matched by `doc_id` and hash; unchanged documents cost nothing (no embedding call).
* **Updates replace:** an edited document's old chunks are removed in the same step its new chunks are added.
* **Failure-safe:** all embedding happens *before* the index is touched, and the swap is atomic
  (`VectorIndex.replace_documents`). A provider failure leaves the index exactly as it was.

### Retrieval evaluation

`data/eval_cases.json` holds known-answer cases: *this question must retrieve a chunk from this document
containing this phrase*, or (out-of-scope questions) *must retrieve nothing*. `evaluation.evaluate` reports
**hit rate@k**, **MRR** and **abstention rate**. The shipped test requires hit rate ≥ 0.9, MRR ≥ 0.85 and
abstention = 1.0 for the offline embedder, so any change to chunking, tokenising or thresholds that hurts
retrieval fails CI. The `min_score` default (0.25) was chosen from this evaluation: at 0.2 an unrelated
question slipped through, at 0.3 correct answers started to be lost. **Re-tune it for every embedder** —
cosine scores of different models are not comparable.

## Concepts (interview notes)

* **Why RAG instead of fine-tuning or a long prompt?** Knowledge stays editable and attributable (citations),
  there is no training cost, access control can be applied per document, and prompts stay small.
* **Chunk size trade-off.** Small chunks → precise matches but lost context; large chunks → context but diluted
  embeddings and wasted prompt tokens. Overlap protects sentences that straddle a boundary. Sizes here are in
  characters (simple and deterministic); production systems usually count tokens.
* **Embeddings and similarity.** An embedding maps text to a vector; cosine similarity measures direction. With
  unit-length vectors cosine equals the dot product, which is why the index is one matrix multiplication.
* **Why exact search?** O(n·d) per query is milliseconds for thousands of chunks and has perfect recall.
  Approximate indexes (HNSW, IVF; Chroma, FAISS, pgvector) trade recall for speed at much larger scale.
* **Why a score threshold?** Nearest-neighbour search *always* returns something; without a cutoff the model is
  handed irrelevant text and tends to answer anyway.
* **Hashing embedder vs a real model.** The hashing embedder is *lexical* (shared words, with a crude stemmer):
  it will not match "automobile" to "car". It exists so everything is testable offline and deterministic.
  Real semantic quality needs `OpenAIEmbedder`.

## Security

* **Indirect prompt injection** (the central RAG risk): retrieved text may contain instructions. Defences, in
  depth: the system prompt declares context to be data; context is HTML-escaped and delimited (a document
  cannot close its block or forge another — tested with hostile text); the model output is structured and
  citations are verified; the answerer has **no tools**, so an injected instruction cannot act. This lowers
  risk, it does not remove it: keep model privileges low and never act on RAG output without checks.
* **Access control at retrieval time:** `allowed_sources` filters *before* ranking, so a caller never receives
  (and the model never sees) documents they may not read. The agent tool fixes the allow-list at construction;
  the model cannot widen it (extra arguments are rejected).
* **Loader hardening:** no symlinks, no path escape, size and count caps, UTF-8 only; skipped files are
  counted, never echoed.
* **Persistence without pickle:** the index is a `.npz` (numeric array + JSON metadata) loaded with
  `allow_pickle=False`, with a size cap and version check. Never load an index from an untrusted source
  with a pickle-based format.
* **Secrets and data in logs:** keys come from the environment only; logs carry counts, never queries,
  chunk text or answers.
* **Cost control:** unchanged documents are not re-embedded; no-context questions make no model call;
  context size, question length and output tokens are capped.

## Error handling

Typed errors reuse Module 02/03 types where they exist: `ConfigurationError` (missing embedding model),
`LLMError` subclasses (provider failures, retried by the embedder only for transient ones with capped backoff,
timeouts from the Module 02 client), `StructuredOutputError` (model never produced valid JSON), plus
`DocumentLoadError`, `VectorIndexError` and `EmbedderMismatchError` (an index built with one embedder is
refused by another — mixed vectors are silently wrong, so this fails loudly). Malformed embedding responses
(wrong count, ragged, non-finite) are errors, not data.

## Limitations and open items

* **Not verified against the live OpenAI embeddings endpoint** (no credentials here). The code follows the
  current SDK (`embeddings.create`, tested against 3.74 with mocked HTTP). Run the demo with
  `--embedder openai` and real credentials to confirm.
* The offline embedder is lexical, and the offline `ExtractiveClient` just extracts a sentence. They prove the
  *pipeline*, not answer quality.
* Exact search only (no ANN, Chroma or hybrid BM25 + vector search, no re-ranking, no query rewriting).
* Chunk sizes are in characters; Markdown/plain text only (no PDF/HTML parsing).
* Ingestion adds and updates but does not delete documents that vanished from the corpus
  (`VectorIndex.remove_document` exists for that).
* `min_score` is corpus- and embedder-specific; the shipped value suits the offline embedder only.
* Retrieval evaluation measures retrieval, not answer faithfulness (LLM-judged evaluation belongs to module 09).
