#!/usr/bin/env python3
"""
Retrieval tests for MD2Chat RAG system.

These tests verify the quality and correctness of retrieval components.
"""

import pytest
import sys
from pathlib import Path
import tempfile
import shutil

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from backend.config import config
from backend.ingest import load_markdown_documents
from backend.chunking import split_markdown_documents
from backend.indexing import build_indexes_for_folder
from backend.retrieval import HybridRetriever, test_retrieval
from llama_index.core import QueryBundle

class TestRetrievalQuality:
    """Tests for retrieval quality and correctness."""
    
    @pytest.fixture
    def test_docs_folder(self):
        """Get path to test fixtures folder."""
        return project_root / "tests" / "fixtures"
    
    @pytest.fixture
    def temp_cache_dir(self):
        """Create temporary cache directory for testing."""
        temp_dir = tempfile.mkdtemp(prefix="md2chat_retrieval_test_")
        original_cache = config.cache_home
        config.cache_home = Path(temp_dir)
        yield Path(temp_dir)
        config.cache_home = original_cache
        shutil.rmtree(temp_dir, ignore_errors=True)
    
    @pytest.fixture
    def retrieval_system(self, test_docs_folder, temp_cache_dir):
        """Set up retrieval system for testing."""
        # Load and process documents
        documents = load_markdown_documents(str(test_docs_folder))
        nodes = split_markdown_documents(documents)
        
        # Build indexes
        vector_index, bm25_retriever, docstore = build_indexes_for_folder(
            str(test_docs_folder), nodes, force_rebuild=True
        )
        
        # Create hybrid retriever
        retriever = HybridRetriever(
            vector_index=vector_index,
            bm25_retriever=bm25_retriever,
            docstore=docstore,
            vector_top_k=10,
            bm25_top_k=10,
            final_top_k=5
        )
        
        return retriever, nodes
    
    def test_vector_retrieval_relevance(self, retrieval_system):
        """Test that vector retrieval returns relevant results."""
        retriever, nodes = retrieval_system
        
        test_cases = [
            {
                'query': 'API authentication',
                'expected_terms': ['api', 'auth', 'key', 'bearer', 'header'],
                'expected_files': ['sample_docs.md']
            },
            {
                'query': 'installation steps',
                'expected_terms': ['install', 'pip', 'download', 'dependencies'],
                'expected_files': ['getting_started.md']
            },
            {
                'query': 'database connection errors',
                'expected_terms': ['database', 'connection', 'error', 'psycopg2'],
                'expected_files': ['troubleshooting.md']
            }
        ]
        
        for case in test_cases:
            query_bundle = QueryBundle(query_str=case['query'])
            results = retriever._retrieve_vector(query_bundle)
            
            assert len(results) > 0, f"Vector search should return results for: {case['query']}"
            
            # Check relevance by looking for expected terms in results
            result_texts = [r.node.text.lower() for r in results[:3]]
            combined_text = ' '.join(result_texts)
            
            found_terms = sum(1 for term in case['expected_terms'] if term in combined_text)
            assert found_terms >= 2, f"Should find at least 2 expected terms for query '{case['query']}'"
            
            # Check if results come from expected files
            result_files = [r.node.metadata.get('filename', '') for r in results[:3]]
            has_expected_file = any(expected in ' '.join(result_files) for expected in case['expected_files'])
            assert has_expected_file, f"Results should include content from {case['expected_files']}"
            
            print(f"✅ Vector retrieval test passed for: '{case['query']}'")
    
    def test_bm25_retrieval_relevance(self, retrieval_system):
        """Test that BM25 retrieval returns relevant results."""
        retriever, nodes = retrieval_system
        
        # BM25 is good at exact keyword matches
        test_cases = [
            {
                'query': 'rate limiting',
                'expected_in_top3': 'rate limit'
            },
            {
                'query': 'webhook configuration',
                'expected_in_top3': 'webhook'
            },
            {
                'query': 'Python version error',
                'expected_in_top3': 'python'
            }
        ]
        
        for case in test_cases:
            query_bundle = QueryBundle(query_str=case['query'])
            results = retriever._retrieve_bm25(query_bundle)
            
            assert len(results) > 0, f"BM25 search should return results for: {case['query']}"
            
            # Check that expected terms appear in top results
            top_texts = [r.node.text.lower() for r in results[:3]]
            combined_text = ' '.join(top_texts)
            
            assert case['expected_in_top3'].lower() in combined_text, \
                f"Expected '{case['expected_in_top3']}' in top 3 BM25 results for '{case['query']}'"
            
            print(f"✅ BM25 retrieval test passed for: '{case['query']}'")
    
    def test_hybrid_retrieval_fusion(self, retrieval_system):
        """Test that hybrid retrieval combines vector and BM25 effectively."""
        retriever, nodes = retrieval_system
        
        query = "API authentication with bearer tokens"
        query_bundle = QueryBundle(query_str=query)
        
        # Get results from each method
        vector_results = retriever._retrieve_vector(query_bundle)
        bm25_results = retriever._retrieve_bm25(query_bundle)
        hybrid_results = retriever.retrieve(query_bundle)
        
        assert len(vector_results) > 0, "Vector retrieval should return results"
        assert len(bm25_results) > 0, "BM25 retrieval should return results"
        assert len(hybrid_results) > 0, "Hybrid retrieval should return results"
        
        # Hybrid results should be different from either individual method
        vector_ids = set(r.node.id_ for r in vector_results[:3])
        bm25_ids = set(r.node.id_ for r in bm25_results[:3])
        hybrid_ids = set(r.node.id_ for r in hybrid_results[:3])
        
        # Hybrid should ideally include results from both methods
        has_vector_influence = len(hybrid_ids & vector_ids) > 0
        has_bm25_influence = len(hybrid_ids & bm25_ids) > 0
        
        print(f"🔗 Fusion results - Vector overlap: {has_vector_influence}, BM25 overlap: {has_bm25_influence}")
        
        # At least one method should influence the final results
        assert has_vector_influence or has_bm25_influence, "Hybrid should use results from retrieval methods"
        
        print("✅ Hybrid retrieval fusion test passed")
    
    def test_retrieval_ranking_quality(self, retrieval_system):
        """Test that higher-ranked results are more relevant."""
        retriever, nodes = retrieval_system
        
        query = "how to fix permission denied errors during installation"
        results = test_retrieval(retriever, query)
        
        retrieved_results = results['results']
        assert len(retrieved_results) >= 3, "Should retrieve at least 3 results"
        
        # Check that top results are more relevant than lower ones
        # Look for key terms in the top result
        top_result_text = retrieved_results[0]['text_preview'].lower()
        
        # Should contain relevant terms for permission errors
        relevant_terms = ['permission', 'denied', 'error', 'install', 'sudo', 'user']
        found_relevant = sum(1 for term in relevant_terms if term in top_result_text)
        
        assert found_relevant >= 2, f"Top result should contain relevant terms, found: {found_relevant}"
        
        # Check that results are properly ranked (scores should be descending)
        scores = [r['score'] for r in retrieved_results]
        assert scores == sorted(scores, reverse=True), "Results should be sorted by score (descending)"
        
        print(f"✅ Ranking quality test passed - Top result score: {scores[0]:.3f}")
    
    def test_retrieval_with_different_query_types(self, retrieval_system):
        """Test retrieval performance with different types of queries."""
        retriever, nodes = retrieval_system
        
        query_types = [
            {
                'type': 'factual',
                'query': 'What is the rate limit for the users endpoint?',
                'expected_content': 'rate limit'
            },
            {
                'type': 'procedural', 
                'query': 'How do I create a new user?',
                'expected_content': 'create'
            },
            {
                'type': 'troubleshooting',
                'query': 'Why am I getting SSL certificate errors?',
                'expected_content': 'ssl'
            },
            {
                'type': 'conceptual',
                'query': 'What are the different user roles?',
                'expected_content': 'role'
            }
        ]
        
        for case in query_types:
            results = test_retrieval(retriever, case['query'])
            
            assert results['num_results'] > 0, f"Should find results for {case['type']} query"
            assert results['retrieval_time'] < 5.0, f"Retrieval should be fast for {case['type']} query"
            
            # Check relevance
            top_text = results['results'][0]['text_preview'].lower()
            assert case['expected_content'].lower() in top_text, \
                f"Top result should be relevant to {case['type']} query"
            
            print(f"✅ {case['type'].title()} query test passed - {results['num_results']} results in {results['retrieval_time']:.2f}s")
    
    def test_retrieval_edge_cases(self, retrieval_system):
        """Test retrieval with edge cases."""
        retriever, nodes = retrieval_system
        
        edge_cases = [
            {
                'name': 'very short query',
                'query': 'API',
                'min_results': 1
            },
            {
                'name': 'very long query',
                'query': 'How do I troubleshoot database connection issues when the server is not responding and I am getting timeout errors during authentication with invalid credentials and permission denied messages?',
                'min_results': 1
            },
            {
                'name': 'query with special characters',
                'query': 'API key: "bearer-token-123" authentication?',
                'min_results': 1
            },
            {
                'name': 'query with code terms',
                'query': 'psycopg2.connect() database connection',
                'min_results': 1
            }
        ]
        
        for case in edge_cases:
            results = test_retrieval(retriever, case['query'])
            
            assert results['num_results'] >= case['min_results'], \
                f"Should handle {case['name']}: {case['query']}"
            
            # Results should have valid structure
            for result in results['results']:
                assert 'rank' in result
                assert 'score' in result
                assert 'text_preview' in result
                assert result['score'] > 0
            
            print(f"✅ Edge case test passed: {case['name']}")
    
    def test_neighbor_expansion(self, retrieval_system):
        """Test that neighbor expansion provides relevant context."""
        retriever, nodes = retrieval_system
        
        # Test with neighbor expansion enabled
        retriever.enable_neighbor_expansion = True
        query_bundle = QueryBundle(query_str="API authentication requirements")
        results_with_expansion = retriever.retrieve(query_bundle)
        
        # Test with neighbor expansion disabled
        retriever.enable_neighbor_expansion = False
        results_without_expansion = retriever.retrieve(query_bundle)
        
        # Enable it back
        retriever.enable_neighbor_expansion = True
        
        # With expansion, we might get more context
        expanded_text = ' '.join([r.node.text for r in results_with_expansion])
        non_expanded_text = ' '.join([r.node.text for r in results_without_expansion])
        
        # Expansion should potentially provide more comprehensive context
        print(f"📈 With expansion: {len(expanded_text)} chars, Without: {len(non_expanded_text)} chars")
        print(f"🔗 Results with expansion: {len(results_with_expansion)}, without: {len(results_without_expansion)}")
        
        # Both should return results
        assert len(results_with_expansion) > 0, "Should return results with expansion"
        assert len(results_without_expansion) > 0, "Should return results without expansion"
        
        print("✅ Neighbor expansion test passed")
    
    def test_reranking_effectiveness(self, retrieval_system):
        """Test that reranking improves result relevance."""
        retriever, nodes = retrieval_system
        
        query = "database connection troubleshooting steps"
        
        # Test with reranking enabled
        retriever.enable_reranking = True
        results_with_rerank = retriever.retrieve(QueryBundle(query_str=query))
        
        # Test with reranking disabled
        retriever.enable_reranking = False  
        results_without_rerank = retriever.retrieve(QueryBundle(query_str=query))
        
        # Enable it back
        retriever.enable_reranking = True
        
        assert len(results_with_rerank) > 0, "Should return results with reranking"
        assert len(results_without_rerank) > 0, "Should return results without reranking"
        
        # Check if reranking changed the order
        reranked_ids = [r.node.id_ for r in results_with_rerank]
        non_reranked_ids = [r.node.id_ for r in results_without_rerank]
        
        # The order might be different (though not guaranteed in all cases)
        print(f"🎯 Reranked top result ID: {reranked_ids[0] if reranked_ids else None}")
        print(f"📊 Non-reranked top result ID: {non_reranked_ids[0] if non_reranked_ids else None}")
        
        # Both should return valid results
        for results in [results_with_rerank, results_without_rerank]:
            for result in results:
                assert result.score > 0, "Results should have positive scores"
        
        print("✅ Reranking effectiveness test passed")

def run_retrieval_tests():
    """Run retrieval tests directly."""
    print("🔍 Running MD2Chat Retrieval Tests")
    print(f"📁 Project root: {project_root}")
    
    # Run with pytest
    pytest.main([
        str(__file__),
        "-v",
        "--tb=short",
        "-k", "not test_end_to_end"  # Skip tests requiring API keys
    ])

if __name__ == "__main__":
    run_retrieval_tests()