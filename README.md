# MD2Chat - Local RAG for Markdown Documentation

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A **local-first RAG (Retrieval-Augmented Generation) system** that lets you chat with your Markdown documentation using advanced AI. Built for privacy, performance, and accuracy.

## ✨ Features

🔍 **Advanced Retrieval**
- Hybrid search combining vector similarity (BAAI/bge-small-en-v1.5) and BM25 lexical search
- Cross-encoder reranking (BAAI/bge-reranker-base) for precision
- Reciprocal Rank Fusion (RRF) for optimal result combination
- Context-aware neighbor expansion

📝 **Smart Chunking**
- Markdown-aware parsing that preserves document structure  
- Heading-based chunking with breadcrumb navigation
- Code block and table boundary protection
- Metadata-rich chunks with file paths, headers, and anchors

🤖 **Multiple LLM Support**
- **OpenAI**: GPT-4, GPT-4 Turbo, GPT-3.5 Turbo
- **Anthropic**: Claude 3 (Opus, Sonnet, Haiku) 
- **Ollama**: Local models (Llama 3.1, Mistral, CodeLlama, etc.)

🚀 **Performance Optimized**
- Apple Metal (MPS) acceleration when available
- Automatic CPU/GPU device detection
- Persistent vector indexes with Chroma
- Intelligent caching and reuse

🔒 **Privacy First**
- All data stays local (except LLM API calls)
- Option for fully local operation with Ollama
- No document upload required
- Export conversations to Markdown

🎨 **Modern UI**
- Clean Gradio-based web interface
- Real-time streaming responses
- Clickable citations with source preview
- Folder browser and index management
- Configuration panel with connection testing

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd md2chat

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up configuration
cp .env.example .env
```

### 2. Configuration

Edit `.env` file with your settings:

```bash
# LLM Configuration
LLM_PROVIDER=openai  # or anthropic, ollama
LLM_MODEL=gpt-4

# API Keys (choose one)
OPENAI_API_KEY=your_openai_api_key_here
ANTHROPIC_API_KEY=your_anthropic_api_key_here

# For local models (Ollama)
OLLAMA_HOST=http://localhost:11434

# Optional: Customize paths and parameters
CACHE_HOME=~/.md2chat
EMBEDDINGS_MODEL=BAAI/bge-small-en-v1.5
RERANKER_MODEL=BAAI/bge-reranker-base
```

### 3. Run the Application

```bash
python app.py
```

Open your browser to `http://localhost:7860` and start chatting with your docs!

## 📖 Usage

### Basic Workflow

1. **Select Folder**: Choose a folder containing your Markdown files
2. **Build Index**: Click "Build Index" to process your documents (first time may take a few minutes)
3. **Ask Questions**: Start asking questions about your documentation
4. **Get Cited Answers**: Receive accurate answers with clickable source citations

### Example Queries

- *"How do I authenticate with the API?"*
- *"What are the rate limits for different endpoints?"*
- *"Show me the installation steps"*
- *"How to troubleshoot connection errors?"*

### Advanced Features

**Index Management**
- Automatic caching and incremental updates
- Force rebuild when documents change
- Clear cache to start fresh

**Chat Features**
- Export conversations to Markdown
- Clear chat history
- Streaming responses (when supported)

**Source Citations**
- Click citations to see source snippets
- Navigate to original files
- Understand answer provenance

## 🏗️ Architecture

```
[Browser UI (Gradio)]
      │
      ▼
[FastAPI-like handlers in app.py]
  │                 │
  │                 ├── [Indexing Pipeline]
  │                 │      - Recursive .md loading
  │                 │      - Heading-aware chunking  
  │                 │      - Vector embeddings → Chroma
  │                 │      - BM25 lexical index
  │                 │      - Persistent caching
  │                 │
  │                 └── [Query Pipeline]
  │                        - Hybrid retrieval (Vector + BM25)
  │                        - RRF fusion + neighbor expansion
  │                        - Cross-encoder reranking
  │                        - LLM generation with strict grounding
  │                        - Citation extraction
  │
  └── [Configuration & Model Management]
          - Multi-provider LLM support
          - Device detection (MPS/CUDA/CPU)
          - Model caching and lifecycle
```

## 🔧 Configuration Options

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `LLM_PROVIDER` | LLM provider (openai/anthropic/ollama) | `openai` |
| `LLM_MODEL` | Model name | `gpt-4` |
| `OPENAI_API_KEY` | OpenAI API key | - |
| `ANTHROPIC_API_KEY` | Anthropic API key | - |
| `OLLAMA_HOST` | Ollama server URL | `http://localhost:11434` |
| `EMBEDDINGS_MODEL` | HuggingFace embedding model | `BAAI/bge-small-en-v1.5` |
| `RERANKER_MODEL` | Cross-encoder reranker model | `BAAI/bge-reranker-base` |
| `CACHE_HOME` | Cache directory | `~/.md2chat` |
| `VECTOR_TOP_K` | Vector search results | `30` |
| `BM25_TOP_K` | BM25 search results | `20` |
| `FINAL_TOP_K` | Final reranked results | `12` |
| `TOKEN_BUDGET` | Max context tokens | `8000` |
| `CHUNK_SIZE` | Target chunk size in tokens | `1000` |
| `CHUNK_OVERLAP` | Chunk overlap in tokens | `150` |

### Supported Models

**OpenAI**
- `gpt-4`, `gpt-4-turbo`, `gpt-4o`, `gpt-4o-mini`
- `gpt-3.5-turbo`

**Anthropic**
- `claude-3-opus-20240229`
- `claude-3-sonnet-20240229`
- `claude-3-haiku-20240307`
- `claude-3-5-sonnet-20240620`

**Ollama** (Local)
- `llama3.1:8b`, `llama3.1:70b`
- `llama2:7b`, `llama2:13b`
- `mistral:7b`
- `codellama:7b`
- Any other Ollama-supported model

## 🧪 Testing

Run the test suite to verify your installation:

```bash
# Run basic functionality tests
python -m pytest tests/test_smoke.py -v

# Run retrieval quality tests  
python -m pytest tests/test_retrieval.py -v

# Run all tests (requires API key for full coverage)
python -m pytest tests/ -v
```

### Test Coverage

- **Smoke Tests**: Basic pipeline functionality, indexing, chunking
- **Retrieval Tests**: Search quality, ranking, edge cases
- **Integration Tests**: End-to-end query processing (requires API key)

## 📊 Performance & Benchmarks

### Typical Performance

- **Index Build Time**: ~2-5 min for 1000 pages (first time)
- **Query Latency**: Retrieval + rerank < 1s (excluding LLM)
- **Memory Usage**: ~2-4 GB during indexing, ~500MB runtime
- **Storage**: ~10-50 MB per 1000 pages (compressed embeddings)

### Optimization Tips

1. **Use MPS/CUDA**: Ensure GPU acceleration is available
2. **Adjust Chunk Size**: Larger chunks = fewer chunks but more tokens per query
3. **Tune Retrieval Parameters**: Balance precision vs recall with `*_TOP_K` settings
4. **Local Models**: Use Ollama for complete privacy and no API costs
5. **Incremental Updates**: Indexes automatically detect file changes

## 🔍 Troubleshooting

### Common Issues

**Installation Problems**
```bash
# Make sure you're using Python 3.10+
python --version

# Check PyTorch installation for GPU support
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, MPS: {torch.backends.mps.is_available()}')"
```

**Model Loading Issues**
```bash
# Clear model cache if corrupted
rm -rf ~/.cache/huggingface/
rm -rf ~/.cache/torch/

# Test embedding model
python -c "from backend.embeddings import get_embedder; get_embedder()"
```

**API Connection Issues**
- Verify API keys are set correctly
- Check network connectivity
- Test with the built-in connection tester in Settings panel

**Performance Issues**
- Monitor system resources during indexing
- Reduce `CHUNK_SIZE` if running out of memory
- Use smaller models for resource-constrained systems

### Getting Help

1. Check the [Issues](https://github.com/yourrepo/md2chat/issues) page
2. Run the built-in diagnostics in the Settings panel
3. Enable debug logging by setting `LOG_LEVEL=DEBUG`
4. Include system info and error logs when reporting issues

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for details.

### Development Setup

```bash
# Clone and setup development environment
git clone <repository-url>
cd md2chat
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# Install development dependencies
pip install pytest black flake8 mypy

# Run tests
pytest tests/

# Format code
black .
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **LlamaIndex**: Core RAG framework and integrations
- **Chroma**: High-performance vector database
- **Gradio**: Excellent web UI framework
- **HuggingFace**: State-of-the-art embedding and reranker models
- **BAAI**: BGE embedding and reranker models

## 🗺️ Roadmap

### Near-term (v0.2)
- [ ] Background file watching and auto-reindexing
- [ ] Multi-format support (PDF, DOCX, HTML)
- [ ] Advanced citation formatting
- [ ] Query suggestions and autocomplete

### Medium-term (v0.3)
- [ ] Multi-user support and authentication
- [ ] REST API for programmatic access
- [ ] Custom prompt templates
- [ ] Evaluation metrics and RAGAS integration

### Long-term (v1.0)
- [ ] Graph-based entity relationships
- [ ] Time-aware versioning
- [ ] Elasticsearch/OpenSearch backend option
- [ ] Enterprise SSO integration

---

**Built with ❤️ for the developer community**

*Have questions? Found a bug? Want to contribute? We'd love to hear from you!*