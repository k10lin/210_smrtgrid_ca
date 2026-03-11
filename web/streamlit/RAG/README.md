# ClimateFEAT RAG System

A retrieval-augmented generation (RAG) system for querying the ClimateFEAT project documentation and CEC demand forecasting context. Deployed as a page in the Wattson Streamlit app.

## Architecture

```
Question
   │
   ▼
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Voyage AI   │────▶│  ChromaDB    │────▶│   Claude     │
│  (embed      │     │  (vector     │     │   (generate  │
│   question)  │     │   search)    │     │    answer)   │
└──────────────┘     └──────────────┘     └──────────────┘
                           │
                     302 chunks from
                     10 markdown docs
```

The pipeline has four stages, each implemented as a standalone script:

1. **Chunk** (`chunk_corpus.py`) — Split markdown documents into searchable pieces
2. **Embed + Index** (`embed_and_index.py`) — Convert chunks to vectors, store in ChromaDB
3. **Query** (`rag_query.py`) — Search the index and generate answers via Claude
4. **UI** (`wattson_app/pages/ask_climatefeat.py`) — Streamlit chat interface

## Design Decisions

### Why RAG instead of fine-tuning or stuffing the full corpus into context

The corpus is ~140K characters across 10 documents. That fits in Claude's context window, but stuffing it all in every query would cost ~$0.10 per question and most of the context would be irrelevant to any given question. RAG retrieves only the 8 most relevant chunks (~5K characters), keeping each query under $0.01 and improving answer quality by reducing noise.

Fine-tuning was never considered — the corpus changes frequently as the project evolves, and RAG lets us re-index in under 30 seconds when documents are updated.

### Chunking strategy: heading-aware hybrid

We use a heading-aware hybrid approach rather than naive fixed-size splitting:

1. **Split on markdown headings first** (`#`, `##`, `###`). Each section becomes its own chunk with the heading preserved at the top so the LLM sees the structural context.
2. **Fixed-size fallback** for sections over 1,000 characters. Uses recursive splitting — tries paragraph breaks first, then line breaks, then sentence boundaries, then word boundaries. 150-character overlap between consecutive chunks preserves context at boundaries.

**Why this over pure fixed-size:** The corpus is well-structured markdown with clear headings. Heading-aware splitting means a chunk about "Data Centers" contains only data center content, not a random slice that starts mid-paragraph about humidity and ends mid-paragraph about load modifiers. This directly improves retrieval precision.

**Why 1,000 chars / 150 overlap:** Standard defaults that work well for technical documentation. Small enough that each chunk is topically focused, large enough that it contains sufficient context for the LLM to generate a useful answer. We tested with the full corpus and got 302 chunks — a manageable index size with good section granularity.

### Metadata tagging

Each chunk carries three metadata fields:

- **source**: filename (e.g., `cec_iepr_2025_preliminary.md`)
- **category**: `cec` or `climatefeat`, parsed from the filename prefix
- **section**: the markdown heading it came from (e.g., "Data Centers", "Cross-Attention Fusion")

Category filtering lets users restrict search to just CEC documents or just ClimateFEAT documents. This matters because a question like "what is the data center methodology?" could pull chunks from both the CEC docs (their approach) and the ClimateFEAT docs (our approach) — sometimes you want both, sometimes you want one.

### Embedding model: Voyage AI (voyage-3.5-lite)

**Why Voyage over OpenAI or local models:**

- **Quality**: Voyage 3.5 outperforms OpenAI text-embedding-3-large by ~6-8% on retrieval benchmarks. For a domain-specific corpus like ours, retrieval quality directly determines answer quality.
- **Anthropic ecosystem**: Voyage was acquired by Anthropic. Using Voyage embeddings with Claude generation keeps the stack cohesive.
- **Cost**: 200 million free tokens per account. Our entire corpus is ~37K tokens to embed. We could re-embed the full corpus 5,000+ times before hitting the free tier limit. Each query embedding costs ~50 tokens.
- **Query/document asymmetry**: Voyage supports `input_type="document"` for indexing and `input_type="query"` for search, optimizing the embedding vectors differently for each use case.

We chose `voyage-3.5-lite` over `voyage-3.5` for the lower latency and cost at our scale. The quality difference is marginal for a 302-chunk corpus.

We considered local Sentence Transformers (free, offline, no API dependency) but the retrieval quality gap on domain-specific technical text was significant enough to justify the API approach, especially since the cost is effectively zero.

### Vector store: ChromaDB

**Why ChromaDB over FAISS or Pinecone:**

- **Metadata filtering built in**: ChromaDB stores vectors, chunk text, and metadata together. FAISS is vectors-only — you'd need a separate JSON sidecar to track which chunk each vector belongs to and what metadata it has. ChromaDB's `where` clause lets us filter by category before doing similarity search.
- **Portable**: The database is a directory on disk (`RAG/chroma_db/`). Copy it to EC2, S3, or another machine and it works. No cloud account or running server required.
- **Right-sized**: For 302 chunks, Pinecone's managed infrastructure is overkill. ChromaDB gives us everything we need with zero operational overhead.
- **Swap-friendly**: If we outgrow ChromaDB, the retrieval interface is simple enough that swapping to Pinecone or OpenSearch is a backend change, not a rewrite.

The ChromaDB index is committed to the repo (~few MB) so Streamlit Cloud can load it without re-embedding on deploy.

### Generation model: Claude Haiku 4.5

**Why Haiku over Sonnet or Opus:**

- **Cost**: ~10x cheaper than Sonnet. At $0.01 per query, the $5 credit balance covers 500+ questions.
- **Speed**: Haiku responds in 1-2 seconds vs 3-5 for Sonnet. In a chat interface, latency matters.
- **Sufficient quality**: The RAG prompt is well-constrained — Claude gets 8 relevant chunks and a clear system prompt. The generation task (synthesize context into a cited answer) doesn't require Sonnet-level reasoning. We tested with both; answer quality was comparable for this use case.

Can upgrade to Sonnet by changing one line (`CLAUDE_MODEL` in `rag_query.py`) if answer quality needs to improve.

### System prompt design

The system prompt instructs Claude to:

1. Answer only from the provided context (no hallucination from training data)
2. Cite sources using `[Source N]` tags that map to specific documents and sections
3. Say "I don't know" when context is insufficient
4. Use specific technical language — feature names, model names, numbers
5. Write for energy forecasting professionals

This framing is critical for a CEC-facing tool. Every claim in an answer should be traceable to a specific document. The "no outside knowledge" rule prevents Claude from mixing its training data about CEC processes (which may be outdated) with our current, verified corpus content.

### Secret management

API keys are handled through three fallback mechanisms:

1. **`.env` file** (local development) — loaded via `python-dotenv`, gitignored
2. **Streamlit Cloud secrets** (production) — entered in the Streamlit dashboard, bridged to `os.environ` at import time
3. **Environment variables** (EC2 / CI) — standard `export` approach

The fallback chain runs at import time in `rag_query.py` so all downstream functions just read `os.environ`.

## Corpus

| Document | Category | Description |
|----------|----------|-------------|
| `cec_demand_forecasting_background.md` | CEC | Institutional landscape, current methodology, climate gap |
| `cec_iepr_2024_methodology.md` | CEC | 2024 IEPR Update methodology extraction |
| `cec_iepr_2025_preliminary.md` | CEC | 2025 IEPR forecast summary from docketed presentations |
| `climatefeat_data_dictionary.md` | ClimateFEAT | All 73+ features, sources, units, stream assignments |
| `climatefeat_data_pipeline.md` | ClimateFEAT | 7-stage pipeline from URMA GRIB2 to county-level features |
| `climatefeat_feature_engineering.md` | ClimateFEAT | Target engineering, dpd_k, rolling aggregates, baselines |
| `climatefeat_methodology.md` | ClimateFEAT | Five-stream transformer architecture and training config |
| `climatefeat_model_performance.md` | ClimateFEAT | Error analysis by demand level, county, temperature regime |
| `climatefeat_ssp_scenario_comparison.md` | ClimateFEAT | SSP245 vs SSP370, ensemble composition, convergence |
| `climatefeat_vs_iepr_2024_comparison.md` | ClimateFEAT | Seven-axis comparison against adopted 2024 IEPR |

## File Structure

```
RAG/
├── chunk_corpus.py        # Step 1: heading-aware chunking with metadata
├── embed_and_index.py     # Step 2: Voyage embedding → ChromaDB indexing
├── rag_query.py           # Step 3: retrieval + Claude generation
├── chroma_db/             # Persisted vector database (302 chunks)
├── corpus/                # 10 source markdown documents
└── chunks_debug.json      # Debug output from chunking (all chunks as JSON)

wattson_app/
└── pages/
    └── ask_climatefeat.py # Step 4: Streamlit chat page
```

## Usage

### Re-indexing after document changes

If you add, edit, or remove documents in `corpus/`:

```bash
cd RAG/
python embed_and_index.py
```

This re-chunks, re-embeds, and rebuilds the ChromaDB index. Takes ~30 seconds.

### Command line queries

```bash
cd RAG/
python rag_query.py "What features are in the heat wave stream?"
python rag_query.py   # interactive mode
```

### Streamlit app

```bash
cd wattson_app/
streamlit run wattson_draft.py
```

Navigate to the "Ask ClimateFEAT" page in the sidebar.

### Filtering by source

In the Streamlit UI, use the sidebar radio buttons. On the command line:

```bash
python rag_query.py
cec: what is the data center utilization assumption
cf: what is the cross-attention fusion dimension
```

## Dependencies

```
voyageai          # Embedding API
chromadb          # Vector store
anthropic         # Claude API
python-dotenv     # Local secret management
streamlit         # UI
```

## Cost

At current usage levels, the system costs effectively nothing:

- **Voyage AI**: 200M free tokens. Full corpus embedding uses ~37K tokens. Each query uses ~50 tokens.
- **Claude Haiku**: ~$0.01 per query. $5 credit covers 500+ questions.
- **ChromaDB**: Free, runs locally.