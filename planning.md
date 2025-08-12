0) Purpose

Build a local-first RAG PoC you can run on a laptop that:
	•	Lets you choose any folder (recursively) containing Markdown .md files.
	•	Indexes them with heading-aware chunking, hybrid retrieval (BM25 + vectors), and a cross-encoder reranker.
	•	Serves a browser UI (Gradio) to chat with strict, cited answers grounded in your corpus.
	•	Supports OpenAI / Anthropic / Ollama for the chat model via config, with local embeddings + reranker.
	•	Uses Apple Metal (MPS) when available; otherwise falls back to CPU automatically.

Non-goals (v1): multi-user auth, background file watcher, multi-tenant corpora, document editing. (We can add later.)

⸻

1) High-level architecture

[Browser UI (Gradio)]
      │
      ▼
[FastAPI-like handlers inside app.py]
  │                 │
  │                 ├── [Indexing Pipeline]
  │                 │      - Read .md recursively
  │                 │      - Markdown-aware chunking
  │                 │      - Embeddings -> Vector store (Chroma)
  │                 │      - BM25 lexical index (in-memory)
  │                 │      - Persist cache per-folder
  │                 │
  │                 └── [Query Pipeline]
  │                        - Hybrid retrieve (vectors + BM25) + RRF
  │                        - Cross-encoder rerank
  │                        - Compose prompt (strict grounding)
  │                        - Call LLM (OpenAI/Anthropic/Ollama)
  │                        - Return answer + citations
  │
  └── [Config/Env + Model factories]
          - LLM provider/model selection
          - Device selection (MPS/CPU)
          - Paths & persistence


⸻

2) Tech stack
	•	Python: 3.10+
	•	UI: Gradio (simple chat UI + server-side folder browser modal)
	•	RAG Framework: LlamaIndex (core, MarkdownNodeParser, QueryFusionRetriever, BM25 retriever, rerank postprocessor)
	•	Vector store: Chroma (persistent, local)
	•	Embeddings: BAAI/bge-small-en-v1.5 (HuggingFace via sentence-transformers)
	•	Reranker: BAAI/bge-reranker-base (sentence-transformers CrossEncoder via LlamaIndex’s SentenceTransformerRerank)
	•	LLM: factory pattern for OpenAI / Anthropic / Ollama (env-configured)
	•	Device: auto-detect MPS → CUDA → CPU (we’ll use MPS on Apple Silicon when possible)
	•	Config: .env with fallbacks

⸻

3) Project layout

rag-poc/
├─ app.py                      # Gradio UI + handlers (index, query, export, open-source)
├─ backend/
│  ├─ config.py                # Env parsing, constants, paths, device selection
│  ├─ llm_factory.py           # Returns LLM object based on provider/model envs
│  ├─ embeddings.py            # Embedding model setup (HuggingFace), device-aware
│  ├─ reranker.py              # Cross-encoder (SentenceTransformerRerank), device-aware
│  ├─ ingest.py                # Folder walk, Markdown load, metadata enrich
│  ├─ chunking.py              # MarkdownNodeParser + safeguards (don’t split code/tables)
│  ├─ indexing.py              # Build/reuse Chroma index + BM25; persistence
│  ├─ retrieval.py             # Hybrid retrieval (BM25 + vector) + RRF + neighbor expansion
│  ├─ prompting.py             # System/user prompts; strict grounding; answer/citation format
│  ├─ qa_engine.py             # Composes retriever + reranker + LLM; returns answer + sources
│  └─ utils.py                 # Helpers (hashing, timing, token counts, truncation)
├─ ui/
│  ├─ components.py            # Gradio components: folder browser, chat, source panel
│  └─ styles.css               # Optional light styling
├─ storage/
│  └─ (created at runtime)     # Persistent DB files for Chroma per-corpus
├─ tests/
│  ├─ test_smoke.py            # Ingest small sample, answer a trivial Q
│  ├─ test_retrieval.py        # Ensure relevant chunk is in top-k
│  └─ fixtures/                # Sample .mds for CI smoke checks
├─ requirements.txt
├─ .env.example
└─ README.md


⸻

4) Configuration

.env keys

# LLM provider & model
LLM_PROVIDER=openai            # openai | anthropic | ollama
LLM_MODEL=gpt-5-thinking       # or claude-3.7-sonnet | llama3.1:8b

# API keys (if applicable)
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...

# Ollama
OLLAMA_HOST=http://localhost:11434

# Embeddings & reranker (local)
EMBEDDINGS_MODEL=BAAI/bge-small-en-v1.5
RERANKER_MODEL=BAAI/bge-reranker-base

# Persistence
CACHE_HOME=~/.rag_poc          # central cache root

Device selection (in config.py)

import torch
def pick_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


⸻

5) Ingestion & chunking

Input: Folder path (recursively load *.md).
Loader: LlamaIndex SimpleDirectoryReader (recursive=True).
Chunking: MarkdownNodeParser for heading-aware splits.

Constraints / rules:
	•	Target chunk size: ~1,000 tokens with ~150 token overlap.
	•	Never split code blocks or tables. If MarkdownNodeParser risks splitting, reassemble in chunking.py by scanning for fenced code/pipe-table boundaries and merging accordingly.
	•	Metadata per chunk:
	•	doc_id: stable hash of file path
	•	file_path: absolute or repo-relative path
	•	title: H1 (or filename)
	•	header_path: breadcrumb (H1 > H2 > …)
	•	section_id: stable hash of header_path + local index
	•	last_modified: file mtime
	•	anchor: generated from header text (kebab-case)
	•	version: integer (optional, future use)

Output: List of nodes with text + metadata.

⸻

6) Indexing & persistence
	•	Vector index: Chroma (persist to CACHE_HOME/<hash_of_folder>/chroma/).
	•	Lexical index: BM25 retriever from the same docstore.
	•	Reuse policy: If an index exists and file mtimes match, reuse; otherwise re-embed changed files only.
	•	Cache key: hash(canonical_folder_path).

Re-index button: Clears/rebuilds index for the selected folder.

⸻

7) Retrieval & reranking
	•	Hybrid retrieval:
	•	Vector retriever: top_k=30
	•	BM25 retriever: top_k=20
	•	Fuse with RRF (reciprocal rank fusion) to ~50 candidates
	•	Neighbor expansion: For each final candidate, optionally include ±1 adjacent chunk (header-aware) until a grounding token budget (~5–8k) is met.
	•	Cross-encoder rerank: BAAI/bge-reranker-base trims to final 8–12 passages.
	•	Citations: keep chunk_id + (file_path, header_path, anchor) for links.

⸻

8) Answering & prompting
	•	System prompt (core):
	•	“You are a strict documentation expert. Answer only from the provided context. If the answer is not in context, say ‘Not found in the corpus.’ Provide concise, accurate steps. Cite after each claim using [n] mapping to sources.”
	•	User prompt template:
	•	Original user question
	•	Context list: numbered chunks, each with brief 1-line descriptor (title › header_path)
	•	Output contract:
	•	answer_text (Markdown)
	•	citations: [ {index: 1, file_path, header_path, anchor, snippet} ... ]

⸻

9) UI/UX (Gradio)

Main layout
	•	Top bar: Folder path input + “Browse…” button → opens server-side directory modal (lists directories/files; click to navigate; choose folder).
	•	Left panel:
	•	“Index status” (docs, chunks, last indexed)
	•	Buttons: Re-index, Export chat (Markdown)
	•	Center: Chat area (streaming responses).
	•	Right panel: Sources for the last answer (clickable items open a modal showing the source chunk + “Open file” to render the whole Markdown with anchor).

Flows
	1.	Select folder → Index (or load cache) → Ready.
	2.	Ask → Query pipeline → Answer + cited sources.
	3.	Open source → Modal with the raw text around that chunk (±1 neighbor) and heading breadcrumb.
	4.	Export → Save chat + citations to a .md file under CACHE_HOME/<hash>/exports/.

Notes
	•	Browsers cannot access arbitrary local files directly; the server renders sources and serves them in a modal.
	•	Optional small Markdown renderer to preview entire file with anchor highlight.

⸻

10) LLM provider factory

llm_factory.py returns a LlamaIndex LLM object based on env:
	•	OpenAI: model from LLM_MODEL, API key from env.
	•	Anthropic: same pattern.
	•	Ollama: host from OLLAMA_HOST, model from LLM_MODEL.

All are wrapped to support streaming tokens to Gradio.

⸻

11) Apple Metal (MPS) usage
	•	Reranker and embeddings prefer device="mps" when available (fall back to cuda/cpu).
	•	SentenceTransformers accepts device (we pass from pick_device()).

⸻

12) Error handling & UX edge cases
	•	Invalid path or permissions → friendly toast + keep previous state.
	•	Empty corpus (no .md) → instruct user; disable chat.
	•	Index build failures (OOM, disk full) → surface traceback link + suggestion to reduce corpus.
	•	API errors (429/keys missing) → inline warning with “Settings” hint.
	•	Long responses → stream tokens; add “Stop generating” button.

⸻

13) Performance considerations
	•	1,000 pages → ~4–8k chunks.
	•	Embed once; persist and reuse.
	•	Batch embeddings (configurable batch size).
	•	Cap grounding tokens (≈ 6–8k) to keep LLM context efficient.
	•	Truncate overly long chunks at boundaries (never inside code/table).
	•	Optional: quantized reranker model if CPU-only and slow (future toggle).

⸻

14) Security & privacy
	•	All data stays local; only chat LLM calls may leave the machine (OpenAI/Anthropic).
	•	Option to switch to Ollama to keep everything local.
	•	No documents are uploaded from the UI; the server reads locally and renders text.
	•	Export files written under CACHE_HOME.

⸻

15) Testing & acceptance

Smoke tests
	•	Index a tiny tests/fixtures/ folder (3–5 MDs); ensure top-k contains the right section.
	•	Ask a known Q → must return correct answer with at least one citation.
	•	“Not in corpus” query → model must refuse and say it explicitly.

Manual checks
	•	Re-index after adding/removing a file.
	•	Switch LLM providers via .env; verify no code changes needed.
	•	On Apple Silicon, confirm device == "mps" in logs.

Success criteria
	•	End-to-end index time < 3 min for ~1k pages on laptop (first run).
	•	Typical query latency: retrieval + rerank < 1s (excluding LLM).
	•	Accurate, succinct answers with clickable citations.

⸻

16) Implementation notes (function-level)
	•	backend/ingest.py
	•	load_markdown(folder: str) -> list[Document]
	•	backend/chunking.py
	•	split_markdown(docs) -> list[Node] using MarkdownNodeParser
	•	Post-pass to merge nodes if a code/table fence was split
	•	backend/indexing.py
	•	get_or_build_indexes(nodes, cache_dir) -> (vector_index, bm25_retriever, docstore)
	•	Uses Chroma as VectorStoreIndex backend; persists to cache_dir
	•	BM25 from LlamaIndex BM25Retriever.from_defaults(docstore=...)
	•	backend/retrieval.py
	•	build_hybrid_retriever(vector_index, bm25) -> QueryFusionRetriever
	•	neighbor_expand(selected_nodes, k=1, token_budget=8000) -> list[Node]
	•	backend/reranker.py
	•	get_reranker(model_name, device) -> SentenceTransformerRerank
	•	backend/embeddings.py
	•	get_embedder(model_name, device) -> HuggingFaceEmbedding
	•	backend/llm_factory.py
	•	get_llm(provider, model) -> BaseLLM (OpenAI/Anthropic/Ollama)
	•	backend/prompting.py
	•	build_messages(question, context_nodes) -> list[Message]
	•	backend/qa_engine.py
	•	answer(question) -> {answer_text, citations:[...]}
	•	app.py
	•	Gradio UI wiring; folder picker modal; invoke index/query/export handlers
	•	Log device and provider on startup

⸻

17) Commands

Setup

python -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install -U llama-index llama-index-embeddings-huggingface \
  llama-index-retrievers-bm25 chromadb sentence-transformers gradio \
  python-dotenv
cp .env.example .env  # edit provider/model/keys

Run

python app.py
# Open the printed local URL in your browser


⸻

18) Future extensions (post-PoC)
	•	Background file watcher to auto-reindex changed files.
	•	Per-doc versioning and time-aware querying (“as of date”).
	•	Elastic/OpenSearch for lexical search at larger scales.
	•	Graph layer (entities/relations) for “who depends on X?” queries.
	•	Multi-user support + auth.
	•	Evaluations: RAGAS-style faithfulness, Recall@k dashboards.

⸻

19) Deliverables checklist
	•	requirements.txt and .env.example
	•	Working Gradio app with folder selection, chat, citations, source viewer
	•	Local embeddings + reranker with MPS/CPU fallback
	•	Hybrid retrieval (BM25 + vectors) + RRF + rerank
	•	Persistent Chroma index per folder cache
	•	README with setup/run instructions
	•	Basic tests (smoke + retrieval)

