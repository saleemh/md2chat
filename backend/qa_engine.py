from llama_index.core import VectorStoreIndex, QueryBundle
from llama_index.core.schema import NodeWithScore
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.llms import LLM
from backend.config import config
from backend.llm_factory import get_llm
from backend.retrieval import HybridRetriever
from backend.prompting import (
    build_qa_messages, parse_llm_response, format_final_response,
    validate_context_length, create_fallback_response, truncate_context_to_fit
)
from backend.utils import timing_decorator
from typing import Dict, Any, Optional, List, Tuple
import logging
import time

logger = logging.getLogger(__name__)

class QAEngine:
    """
    Complete QA engine that orchestrates retrieval, prompting, and LLM generation.
    """
    
    def __init__(
        self,
        vector_index: VectorStoreIndex,
        bm25_retriever: BM25Retriever,
        docstore: SimpleDocumentStore,
        llm: Optional[LLM] = None,
        **retriever_kwargs
    ):
        """
        Initialize QA engine.
        
        Args:
            vector_index: Vector similarity index
            bm25_retriever: BM25 lexical retriever  
            docstore: Document store for metadata
            llm: Language model instance. If None, creates one from config
            **retriever_kwargs: Additional arguments for HybridRetriever
        """
        self.vector_index = vector_index
        self.bm25_retriever = bm25_retriever
        self.docstore = docstore
        
        # Initialize LLM
        self.llm = llm or get_llm()
        
        # Initialize hybrid retriever
        self.retriever = HybridRetriever(
            vector_index=vector_index,
            bm25_retriever=bm25_retriever,
            docstore=docstore,
            **retriever_kwargs
        )
        
        # Track usage statistics
        self.stats = {
            'total_queries': 0,
            'successful_queries': 0,
            'failed_queries': 0,
            'avg_retrieval_time': 0,
            'avg_generation_time': 0,
            'total_tokens_used': 0
        }
    
    @timing_decorator
    def answer(self, question: str, stream: bool = False) -> Dict[str, Any]:
        """
        Generate an answer to a question using RAG pipeline.
        
        Args:
            question: User's question
            stream: Whether to stream the response (not implemented yet)
        
        Returns:
            Dictionary with answer, citations, and metadata
        """
        start_time = time.time()
        self.stats['total_queries'] += 1
        
        try:
            # Step 1: Retrieve relevant context
            print(f"❓ Question: {question}")
            
            retrieval_start = time.time()
            query_bundle = QueryBundle(query_str=question)
            context_nodes = self.retriever.retrieve(query_bundle)
            retrieval_time = time.time() - retrieval_start
            
            print(f"📚 Retrieved {len(context_nodes)} context nodes")
            
            # Step 2: Handle empty results
            if not context_nodes:
                print("⚠️  No relevant context found")
                self.stats['failed_queries'] += 1
                return create_fallback_response(question)
            
            # Step 3: Build messages for LLM
            messages = build_qa_messages(question, context_nodes)
            
            # Step 4: Validate context length and truncate if needed
            is_valid, total_tokens = validate_context_length(messages, config.llm_model)
            if not is_valid:
                print(f"⚠️  Context too long ({total_tokens} tokens), truncating")
                context_nodes = truncate_context_to_fit(
                    context_nodes, 
                    max_tokens=config.token_budget,
                    model=config.llm_model
                )
                messages = build_qa_messages(question, context_nodes)
                is_valid, total_tokens = validate_context_length(messages, config.llm_model)
                
                if not is_valid:
                    print("❌ Context still too long after truncation")
                    self.stats['failed_queries'] += 1
                    return create_fallback_response(question)
            
            # Step 5: Generate answer using LLM
            generation_start = time.time()
            print(f"🤖 Generating answer with {config.llm_provider}/{config.llm_model}")
            
            # Use chat method for conversation models
            if hasattr(self.llm, 'chat'):
                response = self.llm.chat(messages)
                answer_text = response.message.content
            else:
                # Fallback for completion models
                response = self.llm.complete(messages[-1].content)  # Use user message
                answer_text = response.text
            
            generation_time = time.time() - generation_start
            
            # Step 6: Parse response and format final answer
            parsed_response = parse_llm_response(answer_text)
            
            # Get citation information from context
            citations = []
            for i, node_with_score in enumerate(context_nodes, 1):
                from backend.prompting import create_citation_info
                citation = create_citation_info(node_with_score.node, i)
                citations.append(citation)
            
            # Format final response
            final_response = format_final_response(
                parsed_response['answer_text'],
                citations,
                parsed_response['cited_indices']
            )
            
            # Add metadata
            total_time = time.time() - start_time
            final_response.update({
                'question': question,
                'retrieval_time': retrieval_time,
                'generation_time': generation_time, 
                'total_time': total_time,
                'total_tokens': total_tokens,
                'context_nodes_count': len(context_nodes),
                'model': f"{config.llm_provider}/{config.llm_model}",
                'timestamp': time.time()
            })
            
            # Update statistics
            self._update_stats(retrieval_time, generation_time, total_tokens, success=True)
            
            print(f"✅ Answer generated in {total_time:.2f}s")
            return final_response
            
        except Exception as e:
            logger.error(f"QA Engine error: {e}", exc_info=True)
            print(f"❌ Failed to generate answer: {e}")
            
            self.stats['failed_queries'] += 1
            
            return {
                'answer': f"Sorry, I encountered an error while processing your question: {str(e)}",
                'citations': [],
                'total_sources': 0,
                'cited_sources': 0,
                'error': True,
                'error_message': str(e),
                'question': question,
                'timestamp': time.time()
            }
    
    def _update_stats(self, retrieval_time: float, generation_time: float, tokens_used: int, success: bool):
        """Update internal statistics."""
        if success:
            self.stats['successful_queries'] += 1
        
        # Update running averages
        total_queries = self.stats['successful_queries']
        if total_queries > 0:
            self.stats['avg_retrieval_time'] = (
                (self.stats['avg_retrieval_time'] * (total_queries - 1) + retrieval_time) / total_queries
            )
            self.stats['avg_generation_time'] = (
                (self.stats['avg_generation_time'] * (total_queries - 1) + generation_time) / total_queries
            )
        
        self.stats['total_tokens_used'] += tokens_used
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current usage statistics."""
        return {
            **self.stats,
            'success_rate': (
                self.stats['successful_queries'] / self.stats['total_queries'] 
                if self.stats['total_queries'] > 0 else 0
            )
        }
    
    def test_pipeline(self, test_questions: List[str]) -> List[Dict[str, Any]]:
        """
        Test the QA pipeline with a list of questions.
        
        Args:
            test_questions: List of test questions
        
        Returns:
            List of test results
        """
        test_results = []
        
        for i, question in enumerate(test_questions, 1):
            print(f"\n🧪 Test {i}/{len(test_questions)}: {question}")
            
            start_time = time.time()
            result = self.answer(question)
            test_time = time.time() - start_time
            
            test_result = {
                'test_number': i,
                'question': question,
                'answer': result.get('answer', ''),
                'citations_count': result.get('cited_sources', 0),
                'success': not result.get('error', False),
                'test_time': test_time,
                'has_citations': result.get('cited_sources', 0) > 0
            }
            
            test_results.append(test_result)
            
            # Print summary
            status = "✅" if test_result['success'] else "❌"
            print(f"   {status} {test_result['citations_count']} citations, {test_time:.2f}s")
        
        return test_results

def create_qa_engine_from_indexes(
    vector_index: VectorStoreIndex,
    bm25_retriever: BM25Retriever,
    docstore: SimpleDocumentStore,
    llm: Optional[LLM] = None,
    **kwargs
) -> QAEngine:
    """
    Create a QA engine from existing indexes.
    
    Args:
        vector_index: Vector similarity index
        bm25_retriever: BM25 lexical retriever
        docstore: Document store
        llm: Optional LLM instance
        **kwargs: Additional arguments for QAEngine
    
    Returns:
        QAEngine instance
    """
    return QAEngine(
        vector_index=vector_index,
        bm25_retriever=bm25_retriever,
        docstore=docstore,
        llm=llm,
        **kwargs
    )

def create_qa_engine_for_folder(folder_path: str, **kwargs) -> Tuple[QAEngine, Dict[str, Any]]:
    """
    Create a QA engine for a specific folder by building indexes.
    
    Args:
        folder_path: Path to folder containing markdown files
        **kwargs: Additional arguments for components
    
    Returns:
        Tuple of (QAEngine instance, build_info)
    """
    from backend.ingest import load_markdown_documents
    from backend.chunking import split_markdown_documents
    from backend.indexing import build_indexes_for_folder
    
    print(f"🏗️  Building QA engine for folder: {folder_path}")
    
    build_info = {
        'folder_path': folder_path,
        'start_time': time.time()
    }
    
    try:
        # Step 1: Load documents
        documents = load_markdown_documents(folder_path)
        build_info['documents_loaded'] = len(documents)
        
        # Step 2: Chunk documents
        nodes = split_markdown_documents(documents)
        build_info['chunks_created'] = len(nodes)
        
        # Step 3: Build indexes
        vector_index, bm25_retriever, docstore = build_indexes_for_folder(
            folder_path, nodes, **kwargs
        )
        
        # Step 4: Create QA engine
        qa_engine = create_qa_engine_from_indexes(
            vector_index, bm25_retriever, docstore
        )
        
        build_info.update({
            'success': True,
            'build_time': time.time() - build_info['start_time'],
            'ready': True
        })
        
        print(f"✅ QA engine ready for {folder_path}")
        return qa_engine, build_info
        
    except Exception as e:
        logger.error(f"Failed to create QA engine: {e}", exc_info=True)
        build_info.update({
            'success': False,
            'error': str(e),
            'build_time': time.time() - build_info['start_time']
        })
        raise RuntimeError(f"Failed to create QA engine: {e}")

def export_conversation(questions_and_answers: List[Tuple[str, Dict[str, Any]]], 
                       folder_path: str, 
                       export_path: Optional[str] = None) -> str:
    """
    Export a conversation to markdown format.
    
    Args:
        questions_and_answers: List of (question, answer_dict) tuples
        folder_path: Source folder path for context
        export_path: Optional specific export path
    
    Returns:
        Path to exported file
    """
    from pathlib import Path
    import json
    
    if export_path is None:
        # Generate export path in cache directory
        cache_dir = config.get_cache_dir(folder_path)
        exports_dir = cache_dir / "exports"
        exports_dir.mkdir(exist_ok=True)
        
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        export_path = exports_dir / f"conversation_{timestamp}.md"
    
    export_path = Path(export_path)
    export_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Build markdown content
    markdown_parts = []
    
    # Header
    markdown_parts.append(f"# RAG Conversation Export")
    markdown_parts.append(f"**Source:** {folder_path}")
    markdown_parts.append(f"**Exported:** {time.strftime('%Y-%m-%d %H:%M:%S')}")
    markdown_parts.append(f"**Model:** {config.llm_provider}/{config.llm_model}")
    markdown_parts.append("")
    
    # Q&A pairs
    for i, (question, answer_data) in enumerate(questions_and_answers, 1):
        markdown_parts.append(f"## Q{i}: {question}")
        markdown_parts.append("")
        
        # Answer
        answer_text = answer_data.get('answer', 'No answer provided')
        markdown_parts.append(answer_text)
        markdown_parts.append("")
        
        # Citations
        citations = answer_data.get('citations', [])
        if citations:
            markdown_parts.append("### Sources")
            for citation in citations:
                file_path = citation.get('relative_path', citation.get('file_path', 'unknown'))
                header_path = citation.get('header_path', '')
                snippet = citation.get('snippet', '')
                
                if header_path:
                    location = f"{file_path} › {header_path}"
                else:
                    location = file_path
                
                markdown_parts.append(f"**[{citation['index']}]** {location}")
                if snippet:
                    markdown_parts.append(f"> {snippet}")
                markdown_parts.append("")
        
        # Metadata
        metadata = {
            'retrieval_time': answer_data.get('retrieval_time'),
            'generation_time': answer_data.get('generation_time'),
            'total_time': answer_data.get('total_time'),
            'sources_count': answer_data.get('total_sources'),
            'cited_sources': answer_data.get('cited_sources')
        }
        
        clean_metadata = {k: v for k, v in metadata.items() if v is not None}
        if clean_metadata:
            markdown_parts.append(f"*Metadata: {json.dumps(clean_metadata)}*")
        
        markdown_parts.append("---\n")
    
    # Write to file
    content = "\n".join(markdown_parts)
    export_path.write_text(content, encoding='utf-8')
    
    return str(export_path)