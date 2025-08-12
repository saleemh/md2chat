#!/usr/bin/env python3
"""
Basic functionality test for MD2Chat without LlamaIndex.
This verifies core dependencies are working properly.
"""

import sys
from pathlib import Path
import time

print("🧪 Testing MD2Chat Basic Functionality")
print("=" * 50)

def test_core_imports():
    """Test core Python and ML library imports."""
    print("\n1. Testing Core Imports...")
    
    # Core libraries
    import torch
    import numpy as np
    import pandas as pd
    print(f"   ✅ Scientific computing: PyTorch {torch.__version__}, NumPy {np.__version__}, Pandas {pd.__version__}")
    
    # Device detection
    mps_available = torch.backends.mps.is_available()
    cuda_available = torch.cuda.is_available()
    device = "mps" if mps_available else ("cuda" if cuda_available else "cpu")
    print(f"   ✅ Device detection: {device} (MPS: {mps_available}, CUDA: {cuda_available})")
    
    # ML libraries
    import sentence_transformers
    import chromadb
    import tiktoken
    print(f"   ✅ ML libraries: sentence-transformers {sentence_transformers.__version__}")
    
    # LLM providers
    import openai
    import anthropic
    print(f"   ✅ LLM providers: OpenAI {openai.__version__}, Anthropic {anthropic.__version__}")
    
    # Web UI
    import gradio as gr
    print(f"   ✅ Gradio UI: {gr.__version__}")

def test_config():
    """Test configuration loading."""
    print("\n2. Testing Configuration...")
    
    try:
        sys.path.insert(0, str(Path.cwd()))
        from backend.config import config
        print(f"   ✅ Config loaded successfully")
        print(f"   📋 LLM: {config.llm_provider}/{config.llm_model}")
        print(f"   🖥️  Device: {config.device}")
        print(f"   💾 Cache: {config.cache_home}")
        return config
    except Exception as e:
        print(f"   ❌ Config loading failed: {e}")
        return None

def test_file_operations():
    """Test basic file operations."""
    print("\n3. Testing File Operations...")
    
    try:
        from backend.ingest import validate_folder_path, get_folder_stats
        
        # Test with fixtures folder
        test_folder = Path("tests/fixtures")
        if test_folder.exists():
            is_valid, message = validate_folder_path(str(test_folder))
            print(f"   ✅ Folder validation: {is_valid} - {message}")
            
            if is_valid:
                stats = get_folder_stats(str(test_folder))
                print(f"   📊 Found {stats.get('file_count', 0)} markdown files")
                print(f"   📁 Total size: {stats.get('total_size_formatted', '0 B')}")
        else:
            print("   ⚠️  Test fixtures folder not found")
            
    except Exception as e:
        print(f"   ❌ File operations failed: {e}")

def test_embeddings():
    """Test embedding functionality."""
    print("\n4. Testing Embeddings...")
    
    try:
        from sentence_transformers import SentenceTransformer
        
        # Test loading a small model
        print("   🔧 Loading embedding model (this may take a moment)...")
        model = SentenceTransformer('all-MiniLM-L6-v2')  # Smaller, faster model
        
        # Test embedding
        test_texts = ["This is a test sentence.", "Another test sentence."]
        embeddings = model.encode(test_texts)
        
        print(f"   ✅ Embeddings generated: {len(embeddings)} vectors of dimension {len(embeddings[0])}")
        
    except Exception as e:
        print(f"   ❌ Embeddings test failed: {e}")

def test_vector_db():
    """Test ChromaDB functionality."""
    print("\n5. Testing Vector Database...")
    
    try:
        import chromadb
        import tempfile
        import shutil
        
        # Create temporary directory
        temp_dir = Path(tempfile.mkdtemp())
        
        try:
            # Initialize Chroma client
            client = chromadb.PersistentClient(path=str(temp_dir))
            
            # Create collection
            collection = client.create_collection("test_collection")
            
            # Add some test documents
            collection.add(
                documents=["This is a test document", "Another test document"],
                metadatas=[{"source": "test1"}, {"source": "test2"}],
                ids=["doc1", "doc2"]
            )
            
            # Test query
            results = collection.query(
                query_texts=["test document"],
                n_results=2
            )
            
            print(f"   ✅ Vector DB test passed: {len(results['documents'][0])} results returned")
            
        finally:
            # Cleanup
            shutil.rmtree(temp_dir, ignore_errors=True)
            
    except Exception as e:
        print(f"   ❌ Vector DB test failed: {e}")

def test_gradio():
    """Test Gradio UI functionality."""
    print("\n6. Testing Gradio UI...")
    
    try:
        import gradio as gr
        
        # Create a simple interface
        def test_fn(text):
            return f"Echo: {text}"
        
        demo = gr.Interface(
            fn=test_fn,
            inputs=gr.Textbox(placeholder="Enter test text"),
            outputs=gr.Textbox(),
            title="MD2Chat Test Interface"
        )
        
        print("   ✅ Gradio interface created successfully")
        print("   💡 Run 'gradio app.py' to test the full UI")
        
    except Exception as e:
        print(f"   ❌ Gradio test failed: {e}")

def main():
    """Run all tests."""
    start_time = time.time()
    
    try:
        test_core_imports()
        config = test_config()
        test_file_operations()
        test_embeddings()
        test_vector_db()
        test_gradio()
        
        end_time = time.time()
        
        print("\n" + "=" * 50)
        print(f"🎉 All basic functionality tests completed in {end_time - start_time:.2f}s")
        print("\nNext steps:")
        print("1. Configure your .env file with API keys")
        print("2. Run: python app.py")
        print("3. Open http://localhost:7860 in your browser")
        print("\nNote: Some advanced features require LlamaIndex components")
        print("which can be installed separately if needed.")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Test suite failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)