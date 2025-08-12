from llama_index.core.schema import NodeWithScore
from llama_index.core.llms import ChatMessage, MessageRole
from backend.utils import count_tokens, truncate_text_by_tokens
from typing import List, Dict, Any, Tuple
import json

SYSTEM_PROMPT = """You are a strict documentation expert and assistant. Your role is to provide accurate, helpful answers based ONLY on the provided context from the user's documentation corpus.

CRITICAL RULES:
1. Answer ONLY using information from the provided context sections
2. If the answer is not in the context, respond with: "Not found in the corpus."  
3. Provide concise, accurate, and actionable responses
4. Always cite your sources using [n] notation after each claim
5. Be precise and factual - do not make assumptions or add information not in the context
6. When providing steps or instructions, ensure they are complete and accurate
7. If multiple sources support the same information, cite all relevant sources

RESPONSE FORMAT:
- Provide a clear, direct answer to the question
- Include [n] citations after each claim, referencing the source number
- Keep responses concise but comprehensive
- Use markdown formatting for readability

Remember: Your credibility depends on strict adherence to the provided context. Never hallucinate or extrapolate beyond what's explicitly stated."""

USER_PROMPT_TEMPLATE = """Question: {question}

Context:
{context}

Please provide a comprehensive answer based on the context above, following the citation format [n] for each source referenced."""

def build_qa_messages(question: str, context_nodes: List[NodeWithScore], max_context_tokens: int = 6000) -> List[ChatMessage]:
    """
    Build chat messages for the LLM with system prompt and user question + context.
    
    Args:
        question: User's question
        context_nodes: Retrieved context nodes with scores
        max_context_tokens: Maximum tokens to use for context
    
    Returns:
        List of ChatMessage objects for the LLM
    """
    # Build context string from nodes
    context_str, citations = build_context_with_citations(context_nodes, max_context_tokens)
    
    # Format user message with question and context
    user_content = USER_PROMPT_TEMPLATE.format(
        question=question,
        context=context_str
    )
    
    # Create messages
    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content=SYSTEM_PROMPT),
        ChatMessage(role=MessageRole.USER, content=user_content)
    ]
    
    return messages

def build_context_with_citations(context_nodes: List[NodeWithScore], max_tokens: int = 6000) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Build context string with numbered citations from nodes.
    
    Args:
        context_nodes: List of nodes with scores
        max_tokens: Maximum tokens for context
    
    Returns:
        Tuple of (context_string, citations_list)
    """
    context_parts = []
    citations = []
    current_tokens = 0
    
    for i, node_with_score in enumerate(context_nodes, 1):
        node = node_with_score.node
        
        # Create context entry with citation number
        file_path = node.metadata.get('relative_path', node.metadata.get('file_path', 'unknown'))
        header_path = node.metadata.get('header_path', '')
        
        # Create a brief descriptor for the chunk
        if header_path:
            descriptor = f"{file_path} › {header_path}"
        else:
            title = node.metadata.get('title', node.metadata.get('filename', 'Document'))
            descriptor = f"{file_path} › {title}"
        
        # Format the context entry
        context_entry = f"[{i}] {descriptor}\n{node.text}\n"
        
        # Check token count
        entry_tokens = count_tokens(context_entry)
        if current_tokens + entry_tokens > max_tokens:
            # Truncate the text if needed
            available_tokens = max_tokens - current_tokens - count_tokens(f"[{i}] {descriptor}\n\n")
            if available_tokens > 100:  # Only include if we have reasonable space
                truncated_text = truncate_text_by_tokens(node.text, available_tokens)
                context_entry = f"[{i}] {descriptor}\n{truncated_text}...\n"
                context_parts.append(context_entry)
                
                # Add citation info
                citation = create_citation_info(node, i)
                citations.append(citation)
            break
        else:
            context_parts.append(context_entry)
            current_tokens += entry_tokens
            
            # Add citation info
            citation = create_citation_info(node, i)
            citations.append(citation)
    
    context_str = "\n".join(context_parts)
    return context_str, citations

def create_citation_info(node, citation_number: int) -> Dict[str, Any]:
    """Create citation information for a node."""
    metadata = node.metadata
    
    citation = {
        'index': citation_number,
        'file_path': metadata.get('file_path', 'unknown'),
        'relative_path': metadata.get('relative_path', metadata.get('file_path', 'unknown')),
        'title': metadata.get('title', 'Untitled'),
        'header_path': metadata.get('header_path', ''),
        'anchor': metadata.get('anchor', ''),
        'chunk_index': metadata.get('chunk_index', 0),
        'snippet': node.text[:200] + "..." if len(node.text) > 200 else node.text
    }
    
    return citation

def parse_llm_response(response_text: str) -> Dict[str, Any]:
    """
    Parse LLM response to extract answer and cited sources.
    
    Args:
        response_text: Raw response from LLM
    
    Returns:
        Dictionary with parsed answer and citations found
    """
    import re
    
    # Find all citation patterns [n] in the response
    citation_pattern = r'\[(\d+)\]'
    found_citations = re.findall(citation_pattern, response_text)
    
    # Convert to integers and remove duplicates while preserving order
    cited_indices = []
    for citation in found_citations:
        idx = int(citation)
        if idx not in cited_indices:
            cited_indices.append(idx)
    
    return {
        'answer_text': response_text,
        'cited_indices': cited_indices,
        'has_citations': len(cited_indices) > 0
    }

def format_final_response(
    answer_text: str,
    citations: List[Dict[str, Any]],
    cited_indices: List[int]
) -> Dict[str, Any]:
    """
    Format the final response with answer and relevant citations.
    
    Args:
        answer_text: The LLM's answer text
        citations: Full list of available citations
        cited_indices: Which citations were actually referenced
    
    Returns:
        Formatted response dictionary
    """
    # Filter citations to only include those that were referenced
    relevant_citations = []
    for idx in cited_indices:
        # Citations are 1-indexed
        if 1 <= idx <= len(citations):
            relevant_citations.append(citations[idx - 1])
    
    return {
        'answer': answer_text,
        'citations': relevant_citations,
        'total_sources': len(citations),
        'cited_sources': len(relevant_citations)
    }

def build_context_for_export(question: str, response_data: Dict[str, Any]) -> str:
    """
    Build a markdown export of the Q&A with citations for saving.
    
    Args:
        question: Original question
        response_data: Response data with answer and citations
    
    Returns:
        Markdown formatted string
    """
    markdown_parts = []
    
    # Add question
    markdown_parts.append(f"## Question\n\n{question}\n")
    
    # Add answer
    answer = response_data.get('answer', '')
    markdown_parts.append(f"## Answer\n\n{answer}\n")
    
    # Add citations
    citations = response_data.get('citations', [])
    if citations:
        markdown_parts.append("## Sources\n")
        
        for citation in citations:
            file_path = citation.get('relative_path', citation.get('file_path', 'unknown'))
            header_path = citation.get('header_path', '')
            snippet = citation.get('snippet', '')
            
            if header_path:
                location = f"{file_path} › {header_path}"
            else:
                location = file_path
            
            markdown_parts.append(f"**[{citation['index']}]** {location}\n")
            if snippet:
                markdown_parts.append(f"> {snippet}\n")
            markdown_parts.append("")  # Empty line
    
    return "\n".join(markdown_parts)

def validate_context_length(messages: List[ChatMessage], model: str = "gpt-4") -> Tuple[bool, int]:
    """
    Validate that the context length is within model limits.
    
    Args:
        messages: List of chat messages
        model: Model name for token counting
    
    Returns:
        Tuple of (is_valid, total_tokens)
    """
    total_tokens = 0
    for message in messages:
        total_tokens += count_tokens(message.content, model)
    
    # Model context limits (conservative estimates)
    context_limits = {
        "gpt-4": 8000,
        "gpt-4-turbo": 128000,
        "gpt-3.5-turbo": 4000,
        "claude-3": 200000,
        "claude-3-haiku": 200000,
        "claude-3-sonnet": 200000,
        "claude-3-opus": 200000,
    }
    
    # Get limit for model (default to conservative 8000)
    limit = context_limits.get(model, 8000)
    
    # Leave some buffer for the response (20% of limit)
    effective_limit = int(limit * 0.8)
    
    return total_tokens <= effective_limit, total_tokens

def create_fallback_response(question: str) -> Dict[str, Any]:
    """
    Create a fallback response when context is empty or retrieval fails.
    
    Args:
        question: Original question
    
    Returns:
        Fallback response dictionary
    """
    return {
        'answer': "Not found in the corpus.",
        'citations': [],
        'total_sources': 0,
        'cited_sources': 0,
        'fallback': True
    }

def truncate_context_to_fit(context_nodes: List[NodeWithScore], max_tokens: int, model: str = "gpt-4") -> List[NodeWithScore]:
    """
    Truncate context nodes to fit within token limit while preserving the most relevant ones.
    
    Args:
        context_nodes: List of nodes with scores
        max_tokens: Maximum tokens allowed
        model: Model name for token counting
    
    Returns:
        Truncated list of nodes that fit within the limit
    """
    if not context_nodes:
        return []
    
    # Sort by score (highest first) to prioritize most relevant
    sorted_nodes = sorted(context_nodes, key=lambda x: x.score, reverse=True)
    
    truncated_nodes = []
    current_tokens = 0
    
    for node_with_score in sorted_nodes:
        node_tokens = count_tokens(node_with_score.node.text, model)
        
        if current_tokens + node_tokens <= max_tokens:
            truncated_nodes.append(node_with_score)
            current_tokens += node_tokens
        else:
            # Try to fit a truncated version
            available_tokens = max_tokens - current_tokens
            if available_tokens > 100:  # Only if we have reasonable space
                truncated_text = truncate_text_by_tokens(node_with_score.node.text, available_tokens, model)
                
                # Create a new node with truncated text
                truncated_node = NodeWithScore(
                    node=node_with_score.node.__class__(
                        text=truncated_text,
                        metadata=node_with_score.node.metadata
                    ),
                    score=node_with_score.score
                )
                truncated_nodes.append(truncated_node)
            break
    
    return truncated_nodes