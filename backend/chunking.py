from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.core.schema import Document, TextNode
from backend.config import config
from backend.utils import (
    timing_decorator, extract_header_hierarchy, build_header_path,
    is_code_block_boundary, is_table_boundary, find_safe_split_point,
    clean_text_for_embedding, create_anchor, hash_string, count_tokens
)
from typing import List, Dict, Any, Optional
import time

@timing_decorator
def split_markdown_documents(documents: List[Document]) -> List[TextNode]:
    """
    Split markdown documents into heading-aware chunks.
    
    Args:
        documents: List of Document objects to chunk
    
    Returns:
        List of TextNode objects with enhanced metadata
    """
    print(f"✂️  Chunking {len(documents)} documents")
    
    all_nodes = []
    
    for doc in documents:
        print(f"📄 Processing: {doc.metadata.get('filename', 'unknown')}")
        nodes = _chunk_single_document(doc)
        all_nodes.extend(nodes)
        print(f"   → Generated {len(nodes)} chunks")
    
    print(f"✅ Total chunks created: {len(all_nodes)}")
    return all_nodes

def _chunk_single_document(doc: Document) -> List[TextNode]:
    """
    Chunk a single document using heading-aware splitting.
    
    Args:
        doc: Document to chunk
    
    Returns:
        List of TextNode objects
    """
    # Initialize the MarkdownNodeParser
    parser = MarkdownNodeParser(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        include_metadata=True,
        include_prev_next_rel=True
    )
    
    # Parse the document into initial nodes
    initial_nodes = parser.get_nodes_from_documents([doc])
    
    # Post-process nodes to ensure we don't break code blocks or tables
    processed_nodes = _post_process_chunks(initial_nodes, doc)
    
    # Add enhanced metadata to each node
    final_nodes = []
    headers = extract_header_hierarchy(doc.text)
    
    for i, node in enumerate(processed_nodes):
        enhanced_node = _enhance_chunk_metadata(node, doc, headers, i)
        final_nodes.append(enhanced_node)
    
    return final_nodes

def _post_process_chunks(nodes: List[TextNode], original_doc: Document) -> List[TextNode]:
    """
    Post-process chunks to ensure code blocks and tables aren't split.
    
    Args:
        nodes: Initial chunks from MarkdownNodeParser
        original_doc: Original document for reference
    
    Returns:
        Processed chunks with intact code blocks and tables
    """
    processed_nodes = []
    
    for node in nodes:
        # Check if this chunk has broken code blocks or tables
        if _has_broken_structures(node.text):
            # Attempt to repair by merging with adjacent content
            repaired_text = _repair_broken_structures(node.text, original_doc.text)
            node.text = repaired_text
        
        # Ensure chunk doesn't exceed token limits after repair
        if count_tokens(node.text) > config.chunk_size * 1.5:  # Allow some overflow
            # Split the chunk more carefully
            sub_chunks = _safe_split_large_chunk(node.text)
            for sub_text in sub_chunks:
                sub_node = TextNode(
                    text=sub_text,
                    metadata=node.metadata.copy()
                )
                processed_nodes.append(sub_node)
        else:
            processed_nodes.append(node)
    
    return processed_nodes

def _has_broken_structures(text: str) -> bool:
    """Check if text has broken code blocks or tables."""
    lines = text.split('\n')
    
    # Check for unmatched code fences
    fence_count = 0
    for line in lines:
        stripped = line.strip()
        if stripped.startswith('```') or stripped.startswith('~~~'):
            fence_count += 1
    
    # Odd number of fences means a broken code block
    if fence_count % 2 != 0:
        return True
    
    # Check for partial tables (table rows without headers)
    has_table_rows = any('|' in line for line in lines)
    has_table_header = any('|' in line and ('---' in line or '====' in line) for line in lines)
    
    if has_table_rows and not has_table_header:
        return True
    
    return False

def _repair_broken_structures(chunk_text: str, original_text: str) -> str:
    """
    Attempt to repair broken code blocks or tables by finding proper boundaries.
    
    Args:
        chunk_text: The potentially broken chunk
        original_text: The original document text for context
    
    Returns:
        Repaired chunk text
    """
    # Find the chunk's position in the original text
    chunk_start = original_text.find(chunk_text)
    if chunk_start == -1:
        # Can't find chunk in original, return as-is
        return chunk_text
    
    chunk_end = chunk_start + len(chunk_text)
    
    # Extend backwards to find a safe start point
    safe_start = _find_safe_boundary_backwards(original_text, chunk_start)
    
    # Extend forwards to find a safe end point
    safe_end = _find_safe_boundary_forwards(original_text, chunk_end)
    
    # Extract the repaired chunk
    repaired_text = original_text[safe_start:safe_end].strip()
    
    # Ensure it's not too much longer than the original chunk
    if len(repaired_text) > len(chunk_text) * 2:
        return chunk_text  # Keep original if repair makes it too long
    
    return repaired_text

def _find_safe_boundary_backwards(text: str, start_pos: int) -> int:
    """Find a safe starting boundary by moving backwards."""
    current_pos = start_pos
    
    while current_pos > 0:
        # Check if we're at the start of a line
        if current_pos == 0 or text[current_pos - 1] == '\n':
            line_start = current_pos
            line_end = text.find('\n', current_pos)
            if line_end == -1:
                line_end = len(text)
            
            line = text[line_start:line_end]
            
            # Safe if it's not a code block or table boundary
            if not (is_code_block_boundary(line) or is_table_boundary(line)):
                return current_pos
        
        current_pos -= 1
    
    return start_pos

def _find_safe_boundary_forwards(text: str, end_pos: int) -> int:
    """Find a safe ending boundary by moving forwards."""
    current_pos = end_pos
    
    while current_pos < len(text):
        # Check if we're at the end of a line
        if current_pos == len(text) or text[current_pos] == '\n':
            line_start = text.rfind('\n', 0, current_pos) + 1
            line = text[line_start:current_pos]
            
            # Safe if it's not a code block or table boundary
            if not (is_code_block_boundary(line) or is_table_boundary(line)):
                return current_pos
        
        current_pos += 1
    
    return end_pos

def _safe_split_large_chunk(text: str) -> List[str]:
    """
    Safely split a large chunk into smaller pieces without breaking structures.
    
    Args:
        text: Text to split
    
    Returns:
        List of smaller text chunks
    """
    target_size = config.chunk_size
    chunks = []
    remaining_text = text
    
    while len(remaining_text) > target_size:
        # Find a safe split point
        split_point = find_safe_split_point(remaining_text, target_size)
        
        if split_point >= target_size:
            # Found a good split point
            chunk = remaining_text[:split_point].strip()
            if chunk:
                chunks.append(chunk)
            remaining_text = remaining_text[split_point:].strip()
        else:
            # Can't split safely, include the rest
            break
    
    # Add remaining text
    if remaining_text.strip():
        chunks.append(remaining_text.strip())
    
    return chunks if chunks else [text]

def _enhance_chunk_metadata(node: TextNode, original_doc: Document, headers: List[Dict], chunk_index: int) -> TextNode:
    """
    Enhance chunk metadata with header context and other useful information.
    
    Args:
        node: TextNode to enhance
        original_doc: Original document
        headers: List of headers from the document
        chunk_index: Index of this chunk in the document
    
    Returns:
        Enhanced TextNode
    """
    # Find the most relevant header for this chunk
    current_header = _find_relevant_header(node.text, headers)
    
    # Build header path (breadcrumb)
    header_path = build_header_path(headers, current_header) if current_header else None
    
    # Generate anchor for linking
    anchor = create_anchor(current_header['text']) if current_header else None
    
    # Create section ID for stable referencing
    section_content = header_path or original_doc.metadata.get('title', 'document')
    section_id = hash_string(f"{section_content}:{chunk_index}")
    
    # Enhanced metadata
    enhanced_metadata = {
        # Original document metadata
        **original_doc.metadata,
        
        # Chunk-specific metadata  
        'chunk_index': chunk_index,
        'section_id': section_id,
        'header_path': header_path,
        'current_header': current_header['text'] if current_header else None,
        'header_level': current_header['level'] if current_header else 0,
        'anchor': anchor,
        
        # Content metadata
        'chunk_char_count': len(node.text),
        'chunk_token_count': count_tokens(node.text),
        'cleaned_text': clean_text_for_embedding(node.text),
        
        # Processing metadata
        'processed_at': time.time(),
    }
    
    # Create enhanced node
    enhanced_node = TextNode(
        text=node.text,
        metadata=enhanced_metadata,
        excluded_embed_metadata_keys=[
            'file_path', 'chunk_char_count', 'chunk_token_count', 'processed_at',
            'file_size', 'last_modified', 'char_count', 'line_count'
        ],
        excluded_llm_metadata_keys=[
            'doc_id', 'section_id', 'chunk_index', 'file_size', 'last_modified',
            'processed_at', 'cleaned_text'
        ]
    )
    
    # Set node ID
    enhanced_node.id_ = section_id
    
    return enhanced_node

def _find_relevant_header(chunk_text: str, headers: List[Dict]) -> Optional[Dict]:
    """
    Find the most relevant header for a chunk of text.
    
    Args:
        chunk_text: Text content of the chunk
        headers: List of headers from the document
    
    Returns:
        Most relevant header dict or None
    """
    if not headers:
        return None
    
    # First, check if the chunk contains a header
    chunk_lines = chunk_text.split('\n')
    for line in chunk_lines:
        line = line.strip()
        if line.startswith('#'):
            # Extract header text
            level = 0
            for char in line:
                if char == '#':
                    level += 1
                else:
                    break
            
            header_text = line[level:].strip()
            
            # Find matching header in the list
            for header in headers:
                if header['text'] == header_text and header['level'] == level:
                    return header
    
    # If no header in chunk, find the preceding header
    # This is a simplified approach - in practice you'd want to track
    # position more precisely
    first_words = ' '.join(chunk_text.split()[:10])
    
    for header in reversed(headers):  # Search backwards
        if header['text'] in chunk_text or any(word in header['text'] for word in first_words.split()):
            return header
    
    # Return the first header as fallback
    return headers[0] if headers else None

def get_chunking_stats(nodes: List[TextNode]) -> Dict[str, Any]:
    """
    Get statistics about the chunking process.
    
    Args:
        nodes: List of chunked nodes
    
    Returns:
        Dictionary with chunking statistics
    """
    if not nodes:
        return {'error': 'No nodes provided'}
    
    token_counts = [count_tokens(node.text) for node in nodes]
    char_counts = [len(node.text) for node in nodes]
    
    stats = {
        'total_chunks': len(nodes),
        'avg_tokens': sum(token_counts) // len(token_counts),
        'max_tokens': max(token_counts),
        'min_tokens': min(token_counts),
        'avg_chars': sum(char_counts) // len(char_counts),
        'max_chars': max(char_counts),
        'min_chars': min(char_counts),
        'total_tokens': sum(token_counts),
        'total_chars': sum(char_counts),
    }
    
    # Group by document
    docs = {}
    for node in nodes:
        filename = node.metadata.get('filename', 'unknown')
        if filename not in docs:
            docs[filename] = 0
        docs[filename] += 1
    
    stats['documents'] = len(docs)
    stats['chunks_per_doc'] = {k: v for k, v in docs.items()}
    
    return stats