import hashlib
import time
import tiktoken
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
from functools import wraps

def hash_string(text: str) -> str:
    """Generate a stable hash for a string."""
    return hashlib.md5(text.encode('utf-8')).hexdigest()

def hash_file_path(file_path: str) -> str:
    """Generate a stable hash for a file path."""
    return hashlib.md5(str(Path(file_path).resolve()).encode()).hexdigest()

def timing_decorator(func):
    """Decorator to measure function execution time."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"⏱️  {func.__name__} took {end_time - start_time:.2f}s")
        return result
    return wrapper

def count_tokens(text: str, model: str = "gpt-4") -> int:
    """Count tokens in text using tiktoken."""
    try:
        encoding = tiktoken.encoding_for_model(model)
        return len(encoding.encode(text))
    except:
        # Fallback: rough estimation (4 chars per token)
        return len(text) // 4

def truncate_text_by_tokens(text: str, max_tokens: int, model: str = "gpt-4") -> str:
    """Truncate text to fit within token limit."""
    try:
        encoding = tiktoken.encoding_for_model(model)
        tokens = encoding.encode(text)
        if len(tokens) <= max_tokens:
            return text
        truncated_tokens = tokens[:max_tokens]
        return encoding.decode(truncated_tokens)
    except:
        # Fallback: character-based truncation
        max_chars = max_tokens * 4
        if len(text) <= max_chars:
            return text
        return text[:max_chars]

def create_anchor(header_text: str) -> str:
    """Create a URL-safe anchor from header text (kebab-case)."""
    # Remove markdown formatting
    clean_text = re.sub(r'[#*`_~]', '', header_text)
    # Convert to lowercase and replace spaces/special chars with hyphens
    anchor = re.sub(r'[^\w\s-]', '', clean_text).strip().lower()
    anchor = re.sub(r'[-\s]+', '-', anchor)
    return anchor.strip('-')

def extract_header_hierarchy(text: str) -> List[Dict[str, Any]]:
    """Extract header hierarchy from markdown text."""
    headers = []
    lines = text.split('\n')
    
    for i, line in enumerate(lines):
        line = line.strip()
        if line.startswith('#'):
            # Count the number of # characters
            level = 0
            for char in line:
                if char == '#':
                    level += 1
                else:
                    break
            
            # Extract header text
            header_text = line[level:].strip()
            if header_text:
                headers.append({
                    'level': level,
                    'text': header_text,
                    'anchor': create_anchor(header_text),
                    'line_number': i + 1
                })
    
    return headers

def build_header_path(headers: List[Dict[str, Any]], current_header: Dict[str, Any]) -> str:
    """Build breadcrumb path for a header (e.g., 'H1 > H2 > H3')."""
    current_idx = None
    for i, header in enumerate(headers):
        if header == current_header:
            current_idx = i
            break
    
    if current_idx is None:
        return current_header['text']
    
    path_parts = []
    current_level = current_header['level']
    
    # Work backwards to build the path
    for i in range(current_idx, -1, -1):
        header = headers[i]
        if header['level'] < current_level:
            path_parts.insert(0, header['text'])
            current_level = header['level']
        elif header['level'] == current_header['level'] and header == current_header:
            path_parts.insert(0, header['text'])
    
    return ' > '.join(path_parts)

def is_code_block_boundary(line: str) -> bool:
    """Check if a line is a code block boundary (fenced code block)."""
    stripped = line.strip()
    return (stripped.startswith('```') or 
            stripped.startswith('~~~') or
            stripped.startswith('    ') and len(stripped) > 4)  # indented code

def is_table_boundary(line: str) -> bool:
    """Check if a line is part of a markdown table."""
    stripped = line.strip()
    return '|' in stripped and (stripped.startswith('|') or stripped.endswith('|'))

def find_safe_split_point(text: str, max_length: int) -> int:
    """Find a safe point to split text without breaking code blocks or tables."""
    lines = text[:max_length].split('\n')
    
    in_code_block = False
    code_block_markers = ['```', '~~~']
    
    safe_point = 0
    current_pos = 0
    
    for line in lines:
        line_length = len(line) + 1  # +1 for newline
        
        # Check for code block markers
        stripped_line = line.strip()
        for marker in code_block_markers:
            if stripped_line.startswith(marker):
                in_code_block = not in_code_block
                break
        
        # If we're not in a code block and not in a table, this is a safe split point
        if not in_code_block and not is_table_boundary(line):
            safe_point = current_pos + line_length
        
        current_pos += line_length
        
        if current_pos >= max_length:
            break
    
    # If we couldn't find a safe split point, just use the max length
    return max(safe_point, max_length // 2)

def clean_text_for_embedding(text: str) -> str:
    """Clean text for better embedding quality."""
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove markdown link syntax but keep the text
    text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
    
    # Remove inline code backticks
    text = re.sub(r'`([^`]+)`', r'\1', text)
    
    # Remove excessive punctuation
    text = re.sub(r'[*_~]{2,}', '', text)
    
    return text.strip()

def format_file_size(size_bytes: int) -> str:
    """Format file size in human-readable format."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024**2:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024**3:
        return f"{size_bytes / 1024**2:.1f} MB"
    else:
        return f"{size_bytes / 1024**3:.1f} GB"

def get_file_info(file_path: Path) -> Dict[str, Any]:
    """Get comprehensive file information."""
    try:
        stat = file_path.stat()
        return {
            'path': str(file_path),
            'size': stat.st_size,
            'size_formatted': format_file_size(stat.st_size),
            'modified': stat.st_mtime,
            'exists': True
        }
    except (OSError, FileNotFoundError):
        return {
            'path': str(file_path),
            'size': 0,
            'size_formatted': '0 B',
            'modified': 0,
            'exists': False
        }

def reciprocal_rank_fusion(results_list: List[List[Any]], k: int = 60) -> List[Any]:
    """
    Perform Reciprocal Rank Fusion on multiple result lists.
    
    Args:
        results_list: List of ranked result lists
        k: RRF parameter (typically 60)
    
    Returns:
        Fused and re-ranked results
    """
    # Collect all unique items
    all_items = {}
    
    for results in results_list:
        for rank, item in enumerate(results):
            item_id = getattr(item, 'id_', str(item))
            if item_id not in all_items:
                all_items[item_id] = {'item': item, 'score': 0}
            
            # RRF formula: 1 / (k + rank)
            all_items[item_id]['score'] += 1 / (k + rank + 1)
    
    # Sort by RRF score (descending)
    fused_results = sorted(
        all_items.values(),
        key=lambda x: x['score'],
        reverse=True
    )
    
    return [item['item'] for item in fused_results]