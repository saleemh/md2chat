from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.bridge.pydantic import PrivateAttr
from typing import Any
from backend.config import config
from backend.utils import timing_decorator
from typing import List, Optional

_embedding_model = None  # type: ignore[var-annotated]

class SimpleSTEmbedding(BaseEmbedding):
    """Embedding backend using sentence-transformers, compatible with LlamaIndex BaseEmbedding."""
    _model: Any = PrivateAttr(default=None)

    def __init__(
        self,
        model_name: str,
        device: str,
        cache_folder: str,
        embed_batch_size: int = 32,
        normalize: bool = True,
    ):
        from sentence_transformers import SentenceTransformer

        # Initialize pydantic BaseEmbedding first (sets up private attrs)
        super().__init__(
            embed_batch_size=embed_batch_size,
            model_name=model_name,
            normalize=normalize,
        )
        # Now assign the private model
        self._model = SentenceTransformer(
            model_name,
            device=device,
            cache_folder=cache_folder,
            trust_remote_code=True,
        )

    def _encode(self, texts: List[str]) -> List[List[float]]:
        embs = self._model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=self.embed_batch_size,
        )
        return embs.tolist() if hasattr(embs, "tolist") else [list(e) for e in embs]

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._encode([text])[0]

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self._encode(texts)

    def _get_query_embedding(self, query: str) -> List[float]:
        # Some models support a specific prompt for queries; plain encode works well enough here
        return self._encode([query])[0]

    async def _aget_query_embedding(self, query: str) -> List[float]:
        # Simple synchronous fallback for async path
        return self._get_query_embedding(query)

@timing_decorator
def get_embedder(model_name: Optional[str] = None, device: Optional[str] = None):
    """
    Get or create the embedding model instance.
    
    Args:
        model_name: HuggingFace model name. Defaults to config.embeddings_model
        device: Device to use ('mps', 'cuda', 'cpu'). Defaults to config.device
    
    Returns:
        HuggingFaceEmbedding instance
    """
    global _embedding_model
    
    if _embedding_model is None:
        model_name = model_name or config.embeddings_model
        device = device or config.device
        
        print(f"🔧 Loading embedding model: {model_name} on {device}")
        
        cache_dir = str(config.cache_home / "embeddings")
        try:
            _embedding_model = HuggingFaceEmbedding(
                model_name=model_name,
                device=device,
                trust_remote_code=True,
                cache_folder=cache_dir,
            )
            print("✅ Embedding model loaded successfully")
            test_embedding = _embedding_model.get_text_embedding("test")
            print(f"🧪 Embedding dimension: {len(test_embedding)}")
        except Exception as e:
            print(f"❌ Failed to load embedding model: {e}")
            print("🔄 Falling back to sentence-transformers wrapper")
            # Lightweight wrapper avoids pydantic validation issues in some versions
            _embedding_model = SimpleSTEmbedding(
                model_name=model_name,
                device=device,
                cache_folder=cache_dir,
            )
    
    return _embedding_model

def embed_texts(texts: List[str], batch_size: int = 32) -> List[List[float]]:
    """
    Embed a list of texts in batches.
    
    Args:
        texts: List of texts to embed
        batch_size: Batch size for processing
    
    Returns:
        List of embedding vectors
    """
    embedder = get_embedder()
    embeddings = []
    
    print(f"🔤 Embedding {len(texts)} texts in batches of {batch_size}")
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        batch_embeddings = [embedder.get_text_embedding(text) for text in batch]
        embeddings.extend(batch_embeddings)
        
        if i + batch_size < len(texts):
            print(f"📊 Processed {i + batch_size}/{len(texts)} embeddings")
    
    print(f"✅ All embeddings complete")
    return embeddings

def embed_query(query: str) -> List[float]:
    """
    Embed a single query text.
    
    Args:
        query: Query text to embed
    
    Returns:
        Query embedding vector
    """
    embedder = get_embedder()
    return embedder.get_query_embedding(query)

def get_embedding_dimension() -> int:
    """Get the dimension of embeddings from the current model."""
    embedder = get_embedder()
    test_embedding = embedder.get_text_embedding("test")
    return len(test_embedding)

def reset_embedder():
    """Reset the global embedding model (useful for testing or switching models)."""
    global _embedding_model
    _embedding_model = None