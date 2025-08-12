from llama_index.core import SimpleDirectoryReader
from llama_index.core.schema import Document
from backend.config import config
from backend.utils import timing_decorator, get_file_info, hash_file_path
from pathlib import Path
from typing import List, Optional, Dict, Any
import os

@timing_decorator
def load_markdown_documents(folder_path: str, recursive: bool = True) -> List[Document]:
    """
    Load markdown documents from a folder.
    
    Args:
        folder_path: Path to folder containing markdown files
        recursive: Whether to search recursively in subdirectories
    
    Returns:
        List of Document objects with enhanced metadata
    
    Raises:
        ValueError: If folder path is invalid or no markdown files found
        OSError: If folder cannot be accessed
    """
    folder_path = Path(folder_path).resolve()
    
    if not folder_path.exists():
        raise ValueError(f"Folder does not exist: {folder_path}")
    
    if not folder_path.is_dir():
        raise ValueError(f"Path is not a directory: {folder_path}")
    
    print(f"📁 Loading markdown files from: {folder_path}")
    print(f"🔄 Recursive search: {recursive}")
    
    try:
        # Use SimpleDirectoryReader to load markdown files
        reader = SimpleDirectoryReader(
            input_dir=str(folder_path),
            required_exts=[".md"],
            recursive=recursive,
            exclude_hidden=True,
            filename_as_id=True
        )
        
        documents = reader.load_data()
        
        if not documents:
            raise ValueError(f"No markdown files found in {folder_path}")
        
        print(f"📄 Found {len(documents)} markdown files")
        
        # Enhance documents with additional metadata
        enhanced_documents = []
        for doc in documents:
            enhanced_doc = _enhance_document_metadata(doc, folder_path)
            enhanced_documents.append(enhanced_doc)
        
        print(f"✅ Successfully loaded and enhanced {len(enhanced_documents)} documents")
        
        return enhanced_documents
        
    except Exception as e:
        raise OSError(f"Failed to load documents from {folder_path}: {e}")

def _enhance_document_metadata(doc: Document, base_folder: Path) -> Document:
    """
    Enhance document with additional metadata for better retrieval.
    
    Args:
        doc: Original document from SimpleDirectoryReader
        base_folder: Base folder path for relative path calculation
    
    Returns:
        Document with enhanced metadata
    """
    file_path = Path(doc.metadata.get('file_path', ''))
    
    # Get file information
    file_info = get_file_info(file_path)
    
    # Calculate relative path from base folder
    try:
        relative_path = file_path.relative_to(base_folder)
    except ValueError:
        relative_path = file_path
    
    # Extract title from first H1 header or use filename
    title = _extract_title_from_content(doc.text) or file_path.stem
    
    # Enhanced metadata
    enhanced_metadata = {
        # Original metadata
        **doc.metadata,
        
        # File information
        'doc_id': hash_file_path(str(file_path)),
        'file_path': str(file_path),
        'relative_path': str(relative_path),
        'filename': file_path.name,
        'file_size': file_info['size'],
        'last_modified': file_info['modified'],
        
        # Content metadata
        'title': title,
        'char_count': len(doc.text),
        'line_count': len(doc.text.split('\n')),
        
        # Processing metadata
        'base_folder': str(base_folder),
        'processed_at': None,  # Will be set during chunking
    }
    
    # Create new document with enhanced metadata
    enhanced_doc = Document(
        text=doc.text,
        metadata=enhanced_metadata,
        excluded_embed_metadata_keys=['file_path', 'char_count', 'line_count', 'processed_at'],
        excluded_llm_metadata_keys=['doc_id', 'file_size', 'last_modified', 'processed_at']
    )
    
    return enhanced_doc

def _extract_title_from_content(content: str) -> Optional[str]:
    """Extract title from the first H1 header in markdown content."""
    lines = content.split('\n')
    
    for line in lines:
        line = line.strip()
        if line.startswith('# '):
            # Remove the # and any additional whitespace
            title = line[1:].strip()
            if title:
                return title
    
    return None

def get_folder_stats(folder_path: str, recursive: bool = True) -> Dict[str, Any]:
    """
    Get statistics about markdown files in a folder.
    
    Args:
        folder_path: Path to folder to analyze
        recursive: Whether to search recursively
    
    Returns:
        Dictionary with folder statistics
    """
    folder_path = Path(folder_path).resolve()
    
    if not folder_path.exists() or not folder_path.is_dir():
        return {
            'exists': False,
            'error': f"Invalid folder path: {folder_path}"
        }
    
    try:
        # Find all markdown files
        if recursive:
            md_files = list(folder_path.rglob("*.md"))
        else:
            md_files = list(folder_path.glob("*.md"))
        
        if not md_files:
            return {
                'exists': True,
                'file_count': 0,
                'total_size': 0,
                'error': "No markdown files found"
            }
        
        total_size = sum(f.stat().st_size for f in md_files)
        
        # Calculate some basic stats
        file_sizes = [f.stat().st_size for f in md_files]
        
        stats = {
            'exists': True,
            'folder_path': str(folder_path),
            'file_count': len(md_files),
            'total_size': total_size,
            'total_size_formatted': _format_file_size(total_size),
            'avg_file_size': sum(file_sizes) // len(file_sizes) if file_sizes else 0,
            'largest_file': max(file_sizes) if file_sizes else 0,
            'smallest_file': min(file_sizes) if file_sizes else 0,
            'sample_files': [f.name for f in md_files[:5]]  # First 5 files as samples
        }
        
        return stats
        
    except Exception as e:
        return {
            'exists': True,
            'error': f"Failed to analyze folder: {e}"
        }

def _format_file_size(size_bytes: int) -> str:
    """Format file size in human-readable format."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024**2:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024**3:
        return f"{size_bytes / 1024**2:.1f} MB"
    else:
        return f"{size_bytes / 1024**3:.1f} GB"

def validate_folder_path(folder_path: str) -> tuple[bool, str]:
    """
    Validate a folder path for markdown ingestion.
    
    Args:
        folder_path: Path to validate
    
    Returns:
        Tuple of (is_valid, message)
    """
    if not folder_path or not folder_path.strip():
        return False, "Folder path cannot be empty"
    
    try:
        path = Path(folder_path).resolve()
        
        if not path.exists():
            return False, f"Path does not exist: {path}"
        
        if not path.is_dir():
            return False, f"Path is not a directory: {path}"
        
        # Check if we can read the directory
        try:
            list(path.iterdir())
        except PermissionError:
            return False, f"Permission denied: cannot read directory {path}"
        
        # Check for markdown files
        md_files = list(path.rglob("*.md"))
        if not md_files:
            return False, f"No markdown files found in {path}"
        
        return True, f"Valid folder with {len(md_files)} markdown files"
        
    except Exception as e:
        return False, f"Path validation error: {e}"

def get_markdown_files_list(folder_path: str, recursive: bool = True) -> List[Dict[str, Any]]:
    """
    Get detailed list of markdown files in a folder.
    
    Args:
        folder_path: Path to folder
        recursive: Whether to search recursively
    
    Returns:
        List of file information dictionaries
    """
    folder_path = Path(folder_path).resolve()
    
    if not folder_path.exists() or not folder_path.is_dir():
        return []
    
    try:
        if recursive:
            md_files = list(folder_path.rglob("*.md"))
        else:
            md_files = list(folder_path.glob("*.md"))
        
        files_info = []
        for file_path in sorted(md_files):
            try:
                stat = file_path.stat()
                relative_path = file_path.relative_to(folder_path)
                
                files_info.append({
                    'name': file_path.name,
                    'path': str(file_path),
                    'relative_path': str(relative_path),
                    'size': stat.st_size,
                    'size_formatted': _format_file_size(stat.st_size),
                    'modified': stat.st_mtime,
                    'doc_id': hash_file_path(str(file_path))
                })
            except (OSError, ValueError):
                # Skip files that can't be accessed
                continue
        
        return files_info
        
    except Exception:
        return []