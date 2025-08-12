from llama_index.core import VectorStoreIndex, QueryBundle
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.storage.docstore import SimpleDocumentStore
from backend.config import config
from backend.reranker import rerank_nodes
from backend.utils import timing_decorator, reciprocal_rank_fusion, count_tokens
from typing import List, Optional, Dict, Any, Tuple
import logging

logger = logging.getLogger(__name__)

class HybridRetriever(BaseRetriever):
    """
    Hybrid retriever that combines vector similarity and BM25 lexical search
    with Reciprocal Rank Fusion (RRF) and optional neighbor expansion.
    """
    
    def __init__(
        self,
        vector_index: VectorStoreIndex,
        bm25_retriever: BM25Retriever,
        docstore: SimpleDocumentStore,
        vector_top_k: int = None,
        bm25_top_k: int = None,
        final_top_k: int = None,
        enable_reranking: bool = True,
        enable_neighbor_expansion: bool = True,
        token_budget: int = None
    ):
        """
        Initialize hybrid retriever.
        
        Args:
            vector_index: Vector similarity index
            bm25_retriever: BM25 lexical retriever
            docstore: Document store for metadata
            vector_top_k: Number of results from vector search
            bm25_top_k: Number of results from BM25 search
            final_top_k: Final number of results after reranking
            enable_reranking: Whether to use cross-encoder reranking
            enable_neighbor_expansion: Whether to expand with adjacent chunks
            token_budget: Maximum tokens for context (for neighbor expansion)
        """
        self.vector_index = vector_index
        self.bm25_retriever = bm25_retriever
        self.docstore = docstore
        
        # Configuration
        self.vector_top_k = vector_top_k or config.vector_top_k
        self.bm25_top_k = bm25_top_k or config.bm25_top_k
        self.final_top_k = final_top_k or config.final_top_k
        self.enable_reranking = enable_reranking
        self.enable_neighbor_expansion = enable_neighbor_expansion
        self.token_budget = token_budget or config.token_budget
        
        # Create vector retriever
        self.vector_retriever = vector_index.as_retriever(
            similarity_top_k=self.vector_top_k
        )
        
        super().__init__()
    
    @timing_decorator
    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        """
        Retrieve relevant nodes using hybrid approach.
        
        Args:
            query_bundle: Query bundle containing query string
        
        Returns:
            List of relevant nodes with scores
        """
        query_str = query_bundle.query_str
        print(f"🔍 Hybrid retrieval for query: '{query_str[:50]}...'")
        
        # Step 1: Retrieve from both sources
        vector_nodes = self._retrieve_vector(query_bundle)
        bm25_nodes = self._retrieve_bm25(query_bundle)
        
        print(f"📊 Vector results: {len(vector_nodes)}, BM25 results: {len(bm25_nodes)}")
        
        # Step 2: Perform Reciprocal Rank Fusion
        fused_nodes = self._reciprocal_rank_fusion([vector_nodes, bm25_nodes])
        
        print(f"🔗 Fused results: {len(fused_nodes)}")
        
        # Step 3: Expand with neighbor chunks if enabled
        if self.enable_neighbor_expansion:
            expanded_nodes = self._expand_with_neighbors(fused_nodes)
            print(f"📈 Expanded results: {len(expanded_nodes)}")
        else:
            expanded_nodes = fused_nodes
        
        # Step 4: Rerank using cross-encoder if enabled
        if self.enable_reranking:
            final_nodes = rerank_nodes(expanded_nodes, query_str, self.final_top_k)
            print(f"🎯 Reranked results: {len(final_nodes)}")
        else:
            # Just take top-k by existing scores
            final_nodes = expanded_nodes[:self.final_top_k]
        
        return final_nodes
    
    def _retrieve_vector(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        """Retrieve using vector similarity."""
        try:
            return self.vector_retriever.retrieve(query_bundle)
        except Exception as e:
            logger.error(f"Vector retrieval failed: {e}")
            return []
    
    def _retrieve_bm25(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        """Retrieve using BM25 lexical search."""
        try:
            return self.bm25_retriever.retrieve(query_bundle)
        except Exception as e:
            logger.error(f"BM25 retrieval failed: {e}")
            return []
    
    def _reciprocal_rank_fusion(self, result_lists: List[List[NodeWithScore]], k: int = 60) -> List[NodeWithScore]:
        """
        Apply Reciprocal Rank Fusion to combine multiple result lists.
        
        Args:
            result_lists: List of ranked result lists
            k: RRF parameter
        
        Returns:
            Fused and re-ranked results
        """
        # Create mapping from node ID to node
        all_nodes = {}
        
        for result_list in result_lists:
            for rank, node_with_score in enumerate(result_list):
                node_id = node_with_score.node.id_
                if node_id not in all_nodes:
                    all_nodes[node_id] = {
                        'node': node_with_score.node,
                        'rrf_score': 0,
                        'original_scores': []
                    }
                
                # Apply RRF: 1 / (k + rank)
                rrf_contribution = 1.0 / (k + rank + 1)
                all_nodes[node_id]['rrf_score'] += rrf_contribution
                all_nodes[node_id]['original_scores'].append(node_with_score.score)
        
        # Sort by RRF score and convert back to NodeWithScore
        sorted_items = sorted(
            all_nodes.items(),
            key=lambda x: x[1]['rrf_score'],
            reverse=True
        )
        
        fused_nodes = []
        for node_id, data in sorted_items:
            node_with_score = NodeWithScore(
                node=data['node'],
                score=data['rrf_score']
            )
            fused_nodes.append(node_with_score)
        
        return fused_nodes
    
    def _expand_with_neighbors(self, nodes: List[NodeWithScore]) -> List[NodeWithScore]:
        """
        Expand selected nodes with adjacent chunks to provide more context.
        
        Args:
            nodes: List of selected nodes
        
        Returns:
            Expanded list including neighbor nodes
        """
        if not nodes:
            return nodes
        
        expanded_nodes = []
        current_tokens = 0
        processed_docs = set()
        
        for node_with_score in nodes:
            node = node_with_score.node
            doc_id = node.metadata.get('doc_id')
            
            if not doc_id or doc_id in processed_docs:
                # Add the node if we haven't processed this document
                if current_tokens + count_tokens(node.text) <= self.token_budget:
                    expanded_nodes.append(node_with_score)
                    current_tokens += count_tokens(node.text)
                continue
            
            processed_docs.add(doc_id)
            
            # Find neighbors for this node
            neighbors = self._find_neighbor_chunks(node)
            
            # Add the main node and its neighbors within budget
            node_group = [node_with_score] + neighbors
            
            for neighbor in node_group:
                neighbor_tokens = count_tokens(neighbor.node.text)
                if current_tokens + neighbor_tokens <= self.token_budget:
                    expanded_nodes.append(neighbor)
                    current_tokens += neighbor_tokens
                else:
                    break  # Stop if we exceed budget
            
            if current_tokens >= self.token_budget:
                break  # Stop processing if we're near budget
        
        return expanded_nodes
    
    def _find_neighbor_chunks(self, node: TextNode, context_window: int = 1) -> List[NodeWithScore]:
        """
        Find adjacent chunks for a given node.
        
        Args:
            node: Node to find neighbors for
            context_window: Number of chunks before/after to include
        
        Returns:
            List of neighbor nodes with scores
        """
        neighbors = []
        
        try:
            doc_id = node.metadata.get('doc_id')
            chunk_index = node.metadata.get('chunk_index', 0)
            
            if doc_id is None or chunk_index is None:
                return neighbors
            
            # Get all nodes from the same document
            doc_nodes = self._get_document_nodes(doc_id)
            
            # Find neighbors within context window
            for i in range(max(0, chunk_index - context_window),
                          min(len(doc_nodes), chunk_index + context_window + 1)):
                if i != chunk_index and i < len(doc_nodes):
                    neighbor_node = doc_nodes[i]
                    neighbor_with_score = NodeWithScore(
                        node=neighbor_node,
                        score=0.5  # Lower score for neighbors
                    )
                    neighbors.append(neighbor_with_score)
            
        except Exception as e:
            logger.error(f"Failed to find neighbors: {e}")
        
        return neighbors
    
    def _get_document_nodes(self, doc_id: str) -> List[TextNode]:
        """Get all nodes for a specific document, sorted by chunk index."""
        try:
            # This is a simplified approach - in a real implementation,
            # you'd want to maintain a more efficient index of document chunks
            all_nodes = []
            
            # Get all documents from docstore
            for node_id in self.docstore.get_all_document_hashes():
                try:
                    node = self.docstore.get_document(node_id)
                    if isinstance(node, TextNode) and node.metadata.get('doc_id') == doc_id:
                        all_nodes.append(node)
                except Exception:
                    continue
            
            # Sort by chunk index
            all_nodes.sort(key=lambda x: x.metadata.get('chunk_index', 0))
            return all_nodes
            
        except Exception as e:
            logger.error(f"Failed to get document nodes: {e}")
            return []

def build_hybrid_retriever(
    vector_index: VectorStoreIndex,
    bm25_retriever: BM25Retriever,
    docstore: SimpleDocumentStore,
    **kwargs
) -> HybridRetriever:
    """
    Build a hybrid retriever instance.
    
    Args:
        vector_index: Vector similarity index
        bm25_retriever: BM25 lexical retriever
        docstore: Document store
        **kwargs: Additional arguments for HybridRetriever
    
    Returns:
        HybridRetriever instance
    """
    return HybridRetriever(
        vector_index=vector_index,
        bm25_retriever=bm25_retriever,
        docstore=docstore,
        **kwargs
    )

def test_retrieval(
    retriever: HybridRetriever,
    query: str,
    debug: bool = False
) -> Dict[str, Any]:
    """
    Test retrieval with a query and return detailed results.
    
    Args:
        retriever: HybridRetriever instance
        query: Query string to test
        debug: Whether to include debug information
    
    Returns:
        Dictionary with retrieval results and statistics
    """
    query_bundle = QueryBundle(query_str=query)
    
    start_time = time.time()
    results = retriever.retrieve(query_bundle)
    end_time = time.time()
    
    # Compile results
    test_results = {
        'query': query,
        'num_results': len(results),
        'retrieval_time': end_time - start_time,
        'results': []
    }
    
    for i, node_with_score in enumerate(results):
        node = node_with_score.node
        result_info = {
            'rank': i + 1,
            'score': node_with_score.score,
            'text_preview': node.text[:200] + "..." if len(node.text) > 200 else node.text,
            'metadata': {
                'file_path': node.metadata.get('file_path', 'unknown'),
                'header_path': node.metadata.get('header_path'),
                'chunk_index': node.metadata.get('chunk_index'),
            }
        }
        
        if debug:
            result_info['full_text'] = node.text
            result_info['full_metadata'] = node.metadata
        
        test_results['results'].append(result_info)
    
    return test_results

import time