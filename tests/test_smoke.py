#!/usr/bin/env python3
"""
Smoke tests for MD2Chat RAG system.

These tests verify basic functionality of the entire pipeline.
"""

import pytest
import sys
import os
from pathlib import Path
import tempfile
import shutil

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from backend.config import config
from backend.ingest import load_markdown_documents, get_folder_stats
from backend.chunking import split_markdown_documents, get_chunking_stats
from backend.indexing import build_indexes_for_folder
from backend.qa_engine import create_qa_engine_for_folder, QAEngine

class TestSmokeTests:
    """Smoke tests for basic functionality."""
    
    @pytest.fixture
    def test_docs_folder(self):
        """Get path to test fixtures folder."""
        return project_root / "tests" / "fixtures"
    
    @pytest.fixture
    def temp_cache_dir(self):
        """Create temporary cache directory for testing."""
        temp_dir = tempfile.mkdtemp(prefix="md2chat_test_")
        # Override config cache for testing
        original_cache = config.cache_home
        config.cache_home = Path(temp_dir)
        yield Path(temp_dir)
        # Cleanup
        config.cache_home = original_cache
        shutil.rmtree(temp_dir, ignore_errors=True)
    
    def test_folder_validation(self, test_docs_folder):
        """Test folder validation and stats."""
        from backend.ingest import validate_folder_path
        
        # Test valid folder
        is_valid, message = validate_folder_path(str(test_docs_folder))
        assert is_valid, f"Test folder should be valid: {message}"
        
        # Test invalid folder
        is_valid, message = validate_folder_path("/nonexistent/folder")
        assert not is_valid, "Nonexistent folder should be invalid"
        
        # Test folder stats
        stats = get_folder_stats(str(test_docs_folder))
        assert stats['exists']
        assert stats['file_count'] >= 3  # We created 3 test files
        assert 'sample_docs.md' in str(stats['sample_files'])
    
    def test_document_loading(self, test_docs_folder):
        """Test markdown document loading."""
        documents = load_markdown_documents(str(test_docs_folder))
        
        assert len(documents) >= 3, "Should load at least 3 test documents"
        
        # Check document content
        doc_texts = [doc.text for doc in documents]
        combined_text = " ".join(doc_texts)
        
        # Should contain content from our test files
        assert "API Documentation" in combined_text
        assert "Getting Started Guide" in combined_text
        assert "Troubleshooting Guide" in combined_text
        
        # Check metadata
        for doc in documents:
            assert 'file_path' in doc.metadata
            assert 'doc_id' in doc.metadata
            assert 'title' in doc.metadata
            assert doc.metadata['title'] is not None
    
    def test_document_chunking(self, test_docs_folder):
        """Test document chunking."""
        documents = load_markdown_documents(str(test_docs_folder))
        nodes = split_markdown_documents(documents)
        
        assert len(nodes) > len(documents), "Should create more chunks than documents"
        
        # Check chunk metadata
        for node in nodes:
            assert hasattr(node, 'text')
            assert hasattr(node, 'metadata')
            assert 'chunk_index' in node.metadata
            assert 'section_id' in node.metadata
            assert 'file_path' in node.metadata
            assert len(node.text.strip()) > 0
        
        # Get chunking stats
        stats = get_chunking_stats(nodes)
        assert stats['total_chunks'] == len(nodes)
        assert stats['avg_tokens'] > 0
        assert stats['documents'] >= 3
        
        print(f"✅ Chunking test passed: {stats['total_chunks']} chunks from {stats['documents']} documents")
    
    def test_index_building(self, test_docs_folder, temp_cache_dir):
        """Test index building process."""
        # Load and chunk documents
        documents = load_markdown_documents(str(test_docs_folder))
        nodes = split_markdown_documents(documents)
        
        # Build indexes
        vector_index, bm25_retriever, docstore = build_indexes_for_folder(
            str(test_docs_folder), nodes, force_rebuild=True
        )
        
        assert vector_index is not None, "Vector index should be created"
        assert bm25_retriever is not None, "BM25 retriever should be created"
        assert docstore is not None, "Document store should be created"
        
        # Test retrieval
        from llama_index.core import QueryBundle
        
        query = QueryBundle(query_str="API authentication")
        vector_results = vector_index.as_retriever(similarity_top_k=5).retrieve(query)
        bm25_results = bm25_retriever.retrieve(query)
        
        assert len(vector_results) > 0, "Vector search should return results"
        assert len(bm25_results) > 0, "BM25 search should return results"
        
        print(f"✅ Index test passed: Vector={len(vector_results)}, BM25={len(bm25_results)} results")
    
    def test_qa_engine_creation(self, test_docs_folder, temp_cache_dir):
        """Test QA engine creation and basic functionality."""
        # This is the main integration test
        qa_engine, build_info = create_qa_engine_for_folder(str(test_docs_folder))
        
        assert isinstance(qa_engine, QAEngine), "Should create QAEngine instance"
        assert build_info['success'], f"Build should succeed: {build_info}"
        assert build_info['documents_loaded'] >= 3, "Should load test documents"
        assert build_info['chunks_created'] > 0, "Should create chunks"
        
        print(f"✅ QA Engine created: {build_info['chunks_created']} chunks, {build_info['build_time']:.2f}s")
    
    @pytest.mark.skipif(
        not (config.openai_api_key or config.anthropic_api_key),
        reason="No LLM API key configured"
    )
    def test_end_to_end_query(self, test_docs_folder, temp_cache_dir):
        """Test end-to-end query processing (requires API key)."""
        # Create QA engine
        qa_engine, build_info = create_qa_engine_for_folder(str(test_docs_folder))
        
        # Test queries
        test_queries = [
            "How do I authenticate with the API?",
            "What are the rate limits?",
            "How do I install the application?",
            "What should I do if I get permission denied errors?"
        ]
        
        for query in test_queries:
            print(f"🧪 Testing query: {query}")
            
            try:
                response = qa_engine.answer(query)
                
                assert 'answer' in response, "Response should have answer"
                assert 'citations' in response, "Response should have citations"
                assert response.get('total_sources', 0) > 0, "Should have context sources"
                
                answer = response['answer']
                assert len(answer.strip()) > 10, "Answer should not be empty"
                assert "Not found in the corpus" not in answer, f"Should find answer for: {query}"
                
                print(f"   ✅ Answer: {answer[:100]}...")
                print(f"   📚 Sources: {response.get('cited_sources', 0)}/{response.get('total_sources', 0)}")
                
            except Exception as e:
                pytest.fail(f"Query failed: {query} - {str(e)}")
    
    def test_pipeline_with_empty_folder(self, temp_cache_dir):
        """Test pipeline behavior with empty folder."""
        # Create empty folder
        empty_folder = temp_cache_dir / "empty"
        empty_folder.mkdir()
        
        from backend.ingest import validate_folder_path
        
        # Should be invalid due to no markdown files
        is_valid, message = validate_folder_path(str(empty_folder))
        assert not is_valid, "Empty folder should be invalid"
        assert "No markdown files found" in message
    
    def test_pipeline_with_single_file(self, temp_cache_dir):
        """Test pipeline with single markdown file."""
        # Create folder with single file
        single_folder = temp_cache_dir / "single"
        single_folder.mkdir()
        
        test_file = single_folder / "test.md"
        test_file.write_text("""
# Test Document

This is a simple test document with some content.

## Section 1

Content for section 1.

## Section 2

Content for section 2 with more details.
""")
        
        # Test the pipeline
        documents = load_markdown_documents(str(single_folder))
        assert len(documents) == 1
        
        nodes = split_markdown_documents(documents)
        assert len(nodes) >= 1
        
        # Build indexes should work with single document
        vector_index, bm25_retriever, docstore = build_indexes_for_folder(
            str(single_folder), nodes, force_rebuild=True
        )
        
        assert vector_index is not None
        assert bm25_retriever is not None
        assert docstore is not None
        
        print("✅ Single file pipeline test passed")

def run_smoke_tests():
    """Run smoke tests directly."""
    print("🧪 Running MD2Chat Smoke Tests")
    print(f"📁 Project root: {project_root}")
    print(f"🗂️ Test fixtures: {project_root / 'tests' / 'fixtures'}")
    
    # Run with pytest
    pytest.main([
        str(__file__),
        "-v",
        "--tb=short"
    ])

if __name__ == "__main__":
    run_smoke_tests()