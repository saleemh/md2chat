from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.embeddings import BaseEmbedding
from backend.config import config
from backend.utils import timing_decorator
from typing import List, Optional
import torch

_embedding_model: Optional[HuggingFaceEmbedding] = None

@timing_decorator
def get_embedder(model_name: Optional[str] = None, device: Optional[str] = None) -> HuggingFaceEmbedding:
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
        
        try:
            _embedding_model = HuggingFaceEmbedding(
                model_name=model_name,
                device=device,
                trust_remote_code=True,
                cache_folder=str(config.cache_home / "embeddings")
            )
            
            print(f"✅ Embedding model loaded successfully")
            
            # Test the model with a simple embedding
            test_embedding = _embedding_model.get_text_embedding("test")
            print(f"🧪 Embedding dimension: {len(test_embedding)}")
            
        except Exception as e:
            print(f"❌ Failed to load embedding model: {e}")
            print(f"🔄 Falling back to CPU device")
            
            # Fallback to CPU if device-specific loading fails
            _embedding_model = HuggingFaceEmbedding(
                model_name=model_name,
                device="cpu",
                trust_remote_code=True,
                cache_folder=str(config.cache_home / "embeddings")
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