import os
import torch
from pathlib import Path
from dotenv import load_dotenv
from typing import Optional

load_dotenv()

def pick_device() -> str:
    """Auto-detect the best available device for ML operations."""
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    else:
        return "cpu"

class Config:
    """Configuration class for the RAG PoC application."""
    
    def __init__(self):
        # LLM Configuration
        self.llm_provider = os.getenv("LLM_PROVIDER", "openai")
        self.llm_model = os.getenv("LLM_MODEL", "gpt-4")
        
        # API Keys
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
        
        # Ollama Configuration
        self.ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        
        # Model Configuration
        self.embeddings_model = os.getenv("EMBEDDINGS_MODEL", "BAAI/bge-small-en-v1.5")
        self.reranker_model = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
        
        # Device Configuration
        self.device = pick_device()
        
        # Storage Configuration
        cache_home = os.getenv("CACHE_HOME", "~/.rag_poc")
        self.cache_home = Path(cache_home).expanduser().resolve()
        self.cache_home.mkdir(parents=True, exist_ok=True)
        
        # Retrieval Configuration
        self.vector_top_k = int(os.getenv("VECTOR_TOP_K", "30"))
        self.bm25_top_k = int(os.getenv("BM25_TOP_K", "20"))
        self.final_top_k = int(os.getenv("FINAL_TOP_K", "12"))
        self.token_budget = int(os.getenv("TOKEN_BUDGET", "8000"))
        
        # Chunking Configuration
        self.chunk_size = int(os.getenv("CHUNK_SIZE", "1000"))
        self.chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "150"))
        
        # UI Configuration
        self.gradio_host = os.getenv("GRADIO_HOST", "127.0.0.1")
        self.gradio_port = int(os.getenv("GRADIO_PORT", "7860"))
        self.gradio_share = os.getenv("GRADIO_SHARE", "false").lower() == "true"
        
    def get_cache_dir(self, folder_path: str) -> Path:
        """Get cache directory for a specific folder."""
        import hashlib
        folder_hash = hashlib.md5(str(Path(folder_path).resolve()).encode()).hexdigest()
        cache_dir = self.cache_home / folder_hash
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir
    
    def validate_llm_config(self) -> bool:
        """Validate LLM configuration based on provider."""
        if self.llm_provider == "openai" and not self.openai_api_key:
            return False
        elif self.llm_provider == "anthropic" and not self.anthropic_api_key:
            return False
        # Ollama doesn't require API key validation here
        return True
    
    def __str__(self) -> str:
        return f"""Config:
  LLM: {self.llm_provider}/{self.llm_model}
  Device: {self.device}
  Embeddings: {self.embeddings_model}
  Reranker: {self.reranker_model}
  Cache: {self.cache_home}
  Retrieval: vector_k={self.vector_top_k}, bm25_k={self.bm25_top_k}, final_k={self.final_top_k}
  Chunking: size={self.chunk_size}, overlap={self.chunk_overlap}
"""

# Global config instance
config = Config()