from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.schema import TextNode
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.storage.docstore import SimpleDocumentStore
from backend.config import config
from backend.embeddings import get_embedder
from backend.utils import timing_decorator, hash_file_path
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import chromadb
import pickle
import json
import os
import time

class IndexManager:
    """Manager for vector and BM25 indexes with persistence."""
    
    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Paths for different components
        self.chroma_dir = cache_dir / "chroma"
        self.bm25_path = cache_dir / "bm25_retriever.pkl"
        self.docstore_path = cache_dir / "docstore.json"
        self.metadata_path = cache_dir / "index_metadata.json"
        
        # Initialize components
        self._vector_index = None
        self._bm25_retriever = None
        self._docstore = None
        self._chroma_client = None
        self._collection_name = "md2chat_collection"
    
    @timing_decorator
    def get_or_build_indexes(self, nodes: List[TextNode], force_rebuild: bool = False) -> Tuple[VectorStoreIndex, BM25Retriever, SimpleDocumentStore]:
        """
        Get existing indexes or build new ones from nodes.
        
        Args:
            nodes: List of TextNode objects to index
            force_rebuild: Whether to force rebuild even if cache exists
        
        Returns:
            Tuple of (vector_index, bm25_retriever, docstore)
        """
        if not nodes:
            raise ValueError("No nodes provided for indexing")
        
        print(f"🔍 Building indexes for {len(nodes)} nodes")
        
        # Check if we should use cached indexes
        if not force_rebuild and self._should_use_cache(nodes):
            print("♻️  Using cached indexes")
            return self._load_cached_indexes()
        
        print("🔨 Building new indexes")
        
        # Build document store
        docstore = self._build_docstore(nodes)
        
        # Build vector index
        vector_index = self._build_vector_index(nodes, docstore)
        
        # Build BM25 retriever
        bm25_retriever = self._build_bm25_retriever(nodes, docstore)
        
        # Save indexes to cache
        self._save_indexes_to_cache(vector_index, bm25_retriever, docstore, nodes)
        
        # Store in instance variables
        self._vector_index = vector_index
        self._bm25_retriever = bm25_retriever
        self._docstore = docstore
        
        print("✅ Indexes built and cached successfully")
        
        return vector_index, bm25_retriever, docstore
    
    def _should_use_cache(self, nodes: List[TextNode]) -> bool:
        """Check if cached indexes are still valid."""
        if not all([
            self.metadata_path.exists(),
            self.chroma_dir.exists(),
            self.bm25_path.exists(),
            self.docstore_path.exists()
        ]):
            return False
        
        try:
            # Load cached metadata
            with open(self.metadata_path, 'r') as f:
                cached_metadata = json.load(f)
            
            # Check if node count matches
            if len(nodes) != cached_metadata.get('node_count', 0):
                return False
            
            # Check file modification times
            current_files = {}
            for node in nodes:
                file_path = node.metadata.get('file_path')
                last_modified = node.metadata.get('last_modified')
                if file_path and last_modified:
                    current_files[file_path] = last_modified
            
            cached_files = cached_metadata.get('file_mtimes', {})
            
            # Compare file modification times
            for file_path, mtime in current_files.items():
                if cached_files.get(file_path) != mtime:
                    print(f"🔄 File changed: {file_path}")
                    return False
            
            return True
            
        except Exception as e:
            print(f"⚠️  Cache validation failed: {e}")
            return False
    
    def _load_cached_indexes(self) -> Tuple[VectorStoreIndex, BM25Retriever, SimpleDocumentStore]:
        """Load indexes from cache."""
        try:
            # Load document store
            docstore = SimpleDocumentStore()
            docstore.load_from_dict(json.loads(self.docstore_path.read_text()))
            
            # Load BM25 retriever
            with open(self.bm25_path, 'rb') as f:
                bm25_retriever = pickle.load(f)
            
            # Initialize Chroma client and load vector index
            self._chroma_client = chromadb.PersistentClient(path=str(self.chroma_dir))
            collection = self._chroma_client.get_collection(self._collection_name)
            
            vector_store = ChromaVectorStore(chroma_collection=collection)
            storage_context = StorageContext.from_defaults(
                vector_store=vector_store,
                docstore=docstore
            )
            
            vector_index = VectorStoreIndex.from_vector_store(
                vector_store=vector_store,
                storage_context=storage_context,
                embed_model=get_embedder()
            )
            
            return vector_index, bm25_retriever, docstore
            
        except Exception as e:
            raise RuntimeError(f"Failed to load cached indexes: {e}")
    
    def _build_docstore(self, nodes: List[TextNode]) -> SimpleDocumentStore:
        """Build document store from nodes."""
        print("📚 Building document store")
        
        docstore = SimpleDocumentStore()
        for node in nodes:
            docstore.add_documents([node])
        
        return docstore
    
    @timing_decorator
    def _build_vector_index(self, nodes: List[TextNode], docstore: SimpleDocumentStore) -> VectorStoreIndex:
        """Build vector index with persistent Chroma if available, else in-memory fallback."""
        print("🔢 Building vector index")
        try:
            if self.chroma_dir.exists():
                import shutil
                shutil.rmtree(self.chroma_dir)
            self._chroma_client = chromadb.PersistentClient(path=str(self.chroma_dir))
            collection = self._chroma_client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            vector_store = ChromaVectorStore(chroma_collection=collection)
            storage_context = StorageContext.from_defaults(
                vector_store=vector_store,
                docstore=docstore
            )
            vector_index = VectorStoreIndex(
                nodes=nodes,
                storage_context=storage_context,
                embed_model=get_embedder(),
                show_progress=True
            )
        except Exception as e:
            print(f"⚠️  Chroma failed ({e}). Using in-memory index without persistence.")
            vector_index = VectorStoreIndex(
                nodes=nodes,
                embed_model=get_embedder(),
                show_progress=True
            )
        
        print(f"✅ Vector index built with {len(nodes)} nodes")
        
        return vector_index
    
    @timing_decorator
    def _build_bm25_retriever(self, nodes: List[TextNode], docstore: SimpleDocumentStore) -> BM25Retriever:
        """Build BM25 retriever for lexical search."""
        print("📝 Building BM25 retriever")
        
        bm25_retriever = BM25Retriever.from_defaults(
            docstore=docstore,
            similarity_top_k=config.bm25_top_k,
            verbose=True
        )
        
        print(f"✅ BM25 retriever built with {len(nodes)} nodes")
        
        return bm25_retriever
    
    def _save_indexes_to_cache(self, vector_index: VectorStoreIndex, bm25_retriever: BM25Retriever, 
                              docstore: SimpleDocumentStore, nodes: List[TextNode]):
        """Save indexes to cache for reuse."""
        print("💾 Saving indexes to cache")
        
        try:
            # Save BM25 retriever
            with open(self.bm25_path, 'wb') as f:
                pickle.dump(bm25_retriever, f)
            
            # Save document store
            docstore_dict = docstore.to_dict()
            with open(self.docstore_path, 'w') as f:
                json.dump(docstore_dict, f)
            
            # Save metadata
            file_mtimes = {}
            for node in nodes:
                file_path = node.metadata.get('file_path')
                last_modified = node.metadata.get('last_modified')
                if file_path and last_modified:
                    file_mtimes[file_path] = last_modified
            
            metadata = {
                'node_count': len(nodes),
                'file_mtimes': file_mtimes,
                'created_at': time.time(),
                'config': {
                    'chunk_size': config.chunk_size,
                    'chunk_overlap': config.chunk_overlap,
                    'embeddings_model': config.embeddings_model,
                }
            }
            
            with open(self.metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            # Vector index is automatically persisted by Chroma
            
            print("✅ Indexes saved to cache")
            
        except Exception as e:
            print(f"⚠️  Failed to save indexes to cache: {e}")
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the current indexes."""
        stats = {
            'cache_dir': str(self.cache_dir),
            'has_vector_index': self._vector_index is not None,
            'has_bm25_retriever': self._bm25_retriever is not None,
            'has_docstore': self._docstore is not None,
        }
        
        # Add metadata if available
        if self.metadata_path.exists():
            try:
                with open(self.metadata_path, 'r') as f:
                    metadata = json.load(f)
                stats.update(metadata)
            except Exception:
                pass
        
        # Add file sizes
        for path_name, path in [
            ('chroma_size', self.chroma_dir),
            ('bm25_size', self.bm25_path),
            ('docstore_size', self.docstore_path),
            ('metadata_size', self.metadata_path)
        ]:
            try:
                if path.exists():
                    if path.is_dir():
                        size = sum(f.stat().st_size for f in path.rglob('*') if f.is_file())
                    else:
                        size = path.stat().st_size
                    stats[path_name] = size
                else:
                    stats[path_name] = 0
            except Exception:
                stats[path_name] = 0
        
        return stats
    
    def clear_cache(self):
        """Clear all cached indexes."""
        print("🗑️  Clearing index cache")
        
        try:
            import shutil
            
            if self.chroma_dir.exists():
                shutil.rmtree(self.chroma_dir)
            
            for path in [self.bm25_path, self.docstore_path, self.metadata_path]:
                if path.exists():
                    path.unlink()
            
            # Reset instance variables
            self._vector_index = None
            self._bm25_retriever = None
            self._docstore = None
            self._chroma_client = None
            
            print("✅ Cache cleared successfully")
            
        except Exception as e:
            print(f"⚠️  Failed to clear cache: {e}")

@timing_decorator
def build_indexes_for_folder(folder_path: str, nodes: List[TextNode], force_rebuild: bool = False) -> Tuple[VectorStoreIndex, BM25Retriever, SimpleDocumentStore]:
    """
    Build or load indexes for a specific folder.
    
    Args:
        folder_path: Path to the folder being indexed
        nodes: List of TextNode objects to index
        force_rebuild: Whether to force rebuild even if cache exists
    
    Returns:
        Tuple of (vector_index, bm25_retriever, docstore)
    """
    cache_dir = config.get_cache_dir(folder_path)
    index_manager = IndexManager(cache_dir)
    
    return index_manager.get_or_build_indexes(nodes, force_rebuild)

def get_index_manager_for_folder(folder_path: str) -> IndexManager:
    """Get IndexManager instance for a specific folder."""
    cache_dir = config.get_cache_dir(folder_path)
    return IndexManager(cache_dir)

def get_folder_index_stats(folder_path: str) -> Dict[str, Any]:
    """Get index statistics for a folder."""
    index_manager = get_index_manager_for_folder(folder_path)
    return index_manager.get_index_stats()

def clear_folder_cache(folder_path: str):
    """Clear cache for a specific folder."""
    index_manager = get_index_manager_for_folder(folder_path)
    index_manager.clear_cache()