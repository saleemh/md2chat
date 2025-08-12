try:
    # Newer versions
    from llama_index.core.postprocessor import BaseNodePostprocessor
except Exception:  # pragma: no cover
    # Some versions may expose a similar base via a different path; fall back to a minimal stub
    class BaseNodePostprocessor:  # type: ignore
        def postprocess_nodes(self, nodes, query_bundle=None):
            return nodes
from llama_index.core.schema import NodeWithScore, QueryBundle
from backend.config import config
from backend.utils import timing_decorator
from typing import List, Optional
import importlib

# We import the SentenceTransformerRerank lazily to avoid hard dependency issues.
_reranker = None  # type: ignore[var-annotated]

@timing_decorator
def get_reranker(model_name: Optional[str] = None, device: Optional[str] = None, top_n: Optional[int] = None):
    """
    Get or create the reranker model instance.
    
    Args:
        model_name: HuggingFace cross-encoder model name. Defaults to config.reranker_model
        device: Device to use ('mps', 'cuda', 'cpu'). Defaults to config.device  
        top_n: Number of top results to return. Defaults to config.final_top_k
    
    Returns:
        SentenceTransformerRerank instance
    """
    global _reranker
    
    if _reranker is None:
        model_name = model_name or config.reranker_model
        device = device or config.device
        top_n = top_n or config.final_top_k
        
        print(f"🔧 Loading reranker model: {model_name} on {device}")
        
        # Try modern import location; if unavailable, fall back to a no-op reranker
        try:
            module = importlib.import_module("llama_index.postprocessor.sentence_transformers_rerank")
            SentenceTransformerRerank = getattr(module, "SentenceTransformerRerank")
            _reranker = SentenceTransformerRerank(
                model=model_name,
                device=device,
                top_n=top_n,
                cache_folder=str(config.cache_home / "reranker")
            )
            print("✅ Reranker model loaded successfully")
        except Exception as e:
            print(f"⚠️  Reranker package not available or failed to load ({e}). Using simple score-preserving fallback.")
            _reranker = _FallbackReranker(top_n)
    
    return _reranker

@timing_decorator
def rerank_nodes(nodes: List[NodeWithScore], query: str, top_k: Optional[int] = None) -> List[NodeWithScore]:
    """
    Rerank nodes using cross-encoder model.
    
    Args:
        nodes: List of nodes with scores to rerank
        query: Query string
        top_k: Number of top results to return. If None, uses reranker's configured top_n
    
    Returns:
        Reranked list of nodes
    """
    if not nodes:
        return []
    
    reranker = get_reranker(top_n=top_k or config.final_top_k)
    
    print(f"🔄 Reranking {len(nodes)} nodes, returning top {reranker.top_n}")
    
    # Create QueryBundle for reranker
    query_bundle = QueryBundle(query_str=query)
    
    # Rerank the nodes
    reranked_nodes = reranker.postprocess_nodes(nodes, query_bundle)
    
    print(f"✅ Reranking complete, returned {len(reranked_nodes)} nodes")
    
    return reranked_nodes

def rerank_with_scores(texts: List[str], query: str, top_k: Optional[int] = None) -> List[tuple]:
    """
    Rerank texts and return with similarity scores.
    
    Args:
        texts: List of text strings to rerank
        query: Query string
        top_k: Number of top results to return
    
    Returns:
        List of (text, score) tuples, sorted by relevance score descending
    """
    from llama_index.core.schema import TextNode
    
    if not texts:
        return []
    
    # Convert texts to nodes
    nodes = [NodeWithScore(node=TextNode(text=text), score=1.0) for text in texts]
    
    # Rerank nodes
    reranked_nodes = rerank_nodes(nodes, query, top_k)
    
    # Extract text and scores
    results = [(node.node.text, node.score) for node in reranked_nodes]
    
    return results

def reset_reranker():
    """Reset the global reranker (useful for testing or switching models)."""
    global _reranker
    _reranker = None

class CustomReranker(BaseNodePostprocessor):
    """Custom reranker wrapper for more control over the reranking process."""
    
    def __init__(self, model_name: str, device: str, top_n: int, similarity_threshold: float = 0.0):
        self.model_name = model_name
        self.device = device
        self.top_n = top_n
        self.similarity_threshold = similarity_threshold
        self._reranker = None
    
    def _get_reranker(self):
        if self._reranker is None:
            try:
                module = importlib.import_module("llama_index.postprocessor.sentence_transformers_rerank")
                SentenceTransformerRerank = getattr(module, "SentenceTransformerRerank")
                self._reranker = SentenceTransformerRerank(
                    model=self.model_name,
                    device=self.device,
                    top_n=self.top_n,
                    cache_folder=str(config.cache_home / "reranker")
                )
            except Exception:
                self._reranker = _FallbackReranker(self.top_n)
        return self._reranker
    
    def _postprocess_nodes(
        self,
        nodes: List[NodeWithScore],
        query_bundle: Optional[QueryBundle] = None,
    ) -> List[NodeWithScore]:
        """
        Postprocess nodes with reranking and optional similarity threshold filtering.
        
        Args:
            nodes: Input nodes to rerank
            query_bundle: Query bundle containing query string
        
        Returns:
            Reranked and filtered nodes
        """
        if not nodes or not query_bundle:
            return nodes
        
        reranker = self._get_reranker()
        reranked_nodes = reranker.postprocess_nodes(nodes, query_bundle)
        
        # Apply similarity threshold if specified
        if self.similarity_threshold > 0.0:
            filtered_nodes = [
                node for node in reranked_nodes 
                if node.score >= self.similarity_threshold
            ]
            return filtered_nodes
        
        return reranked_nodes


class _FallbackReranker(BaseNodePostprocessor):
    """No-op reranker that preserves order and truncates to top_n."""
    def __init__(self, top_n: int):
        self.top_n = top_n
    
    def postprocess_nodes(self, nodes: List[NodeWithScore], query_bundle: Optional[QueryBundle] = None) -> List[NodeWithScore]:
        return nodes[: self.top_n]