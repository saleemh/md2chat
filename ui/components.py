import gradio as gr
import os
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from backend.config import config
from backend.ingest import get_folder_stats, validate_folder_path, get_markdown_files_list
from backend.indexing import get_folder_index_stats, clear_folder_cache

def create_folder_selector() -> gr.Interface:
    """Create folder selection interface."""
    
    def browse_folders(current_path: str = None) -> Tuple[dict, str]:
        """Browse folders and return dropdown options."""
        if not current_path:
            current_path = str(Path.home())
        
        try:
            current_path = Path(current_path).resolve()
            if not current_path.exists() or not current_path.is_dir():
                current_path = Path.home()
            
            # Get directories in current path
            directories = []
            try:
                for item in current_path.iterdir():
                    if item.is_dir() and not item.name.startswith('.'):
                        directories.append(str(item))
                        
                # Add parent directory option
                if current_path != current_path.parent:
                    directories.insert(0, str(current_path.parent))
                    
            except PermissionError:
                directories = [str(Path.home())]
            
            directories.sort()
            
            return gr.update(choices=directories, value=str(current_path)), str(current_path)
            
        except Exception as e:
            return gr.update(choices=[str(Path.home())], value=str(Path.home())), str(Path.home())
    
    def validate_and_get_stats(folder_path: str) -> Tuple[str, bool]:
        """Validate folder and return stats."""
        if not folder_path:
            return "❌ No folder selected", False
        
        is_valid, message = validate_folder_path(folder_path)
        
        if is_valid:
            stats = get_folder_stats(folder_path)
            stats_text = f"""✅ **Valid folder**
📁 **Path:** {folder_path}
📄 **Files:** {stats.get('file_count', 0)} markdown files
💾 **Size:** {stats.get('total_size_formatted', '0 B')}
🔍 **Sample files:** {', '.join(stats.get('sample_files', [])[:3])}"""
            return stats_text, True
        else:
            return f"❌ **Invalid folder:** {message}", False
    
    # Components for folder selection
    with gr.Row():
        folder_input = gr.Textbox(
            label="Folder Path",
            placeholder="Enter path or use Browse button",
            value=str(Path.home()),
            scale=4
        )
        browse_btn = gr.Button("Browse", scale=1)
    
    folder_dropdown = gr.Dropdown(
        label="Select Directory",
        choices=[],
        visible=False
    )
    
    folder_stats = gr.Markdown("Select a folder to see stats")
    folder_status = gr.State(value=False)  # Track if folder is valid
    
    # Event handlers
    browse_btn.click(
        fn=browse_folders,
        inputs=[folder_input],
        outputs=[folder_dropdown, folder_input]
    ).then(
        fn=lambda: gr.update(visible=True),
        outputs=[folder_dropdown]
    )
    
    folder_dropdown.select(
        fn=lambda selected: selected,
        inputs=[folder_dropdown],
        outputs=[folder_input]
    )
    
    folder_input.change(
        fn=validate_and_get_stats,
        inputs=[folder_input],
        outputs=[folder_stats, folder_status]
    )
    
    return {
        'folder_input': folder_input,
        'browse_btn': browse_btn,
        'folder_dropdown': folder_dropdown,
        'folder_stats': folder_stats,
        'folder_status': folder_status
    }

def create_index_panel() -> Dict[str, gr.Component]:
    """Create index management panel."""
    
    def get_index_status(folder_path: str) -> str:
        """Get current index status for folder."""
        if not folder_path:
            return "No folder selected"
        
        try:
            stats = get_folder_index_stats(folder_path)
            # If any size > 0 or node_count present, show Ready
            has_any_cache = any([
                stats.get('chroma_size', 0) > 0,
                stats.get('bm25_size', 0) > 0,
                stats.get('docstore_size', 0) > 0,
                stats.get('metadata_size', 0) > 0,
                stats.get('node_count', 0) > 0,
            ])
            if has_any_cache:
                created_at = stats.get('created_at')
                if created_at:
                    import time
                    created_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(created_at))
                else:
                    created_str = "Unknown"
                
                return f"""🔍 **Index Status: Ready**
📊 **Chunks:** {stats.get('node_count', 0)}
📁 **Documents:** {stats.get('documents', 'Unknown')}  
⏰ **Last indexed:** {created_str}
💾 **Cache size:** {stats.get('chroma_size', 0) // 1024 // 1024:.1f} MB"""
            else:
                return "⏳ **Index Status: Not built**\nClick 'Build Index' to start"
                
        except Exception as e:
            return f"❌ **Index Status: Error**\n{str(e)}"
    
    def build_index_for_folder(folder_path: str, force_rebuild: bool = False) -> Tuple[str, Any]:
        """Build or rebuild index for folder."""
        if not folder_path:
            return "❌ No folder selected", None
        
        try:
            from backend.qa_engine import create_qa_engine_for_folder
            
            # This will trigger index building
            qa_engine, build_info = create_qa_engine_for_folder(
                folder_path, force_rebuild=force_rebuild
            )
            
            success_msg = f"""✅ **Index built successfully!**
📄 **Documents loaded:** {build_info.get('documents_loaded', 0)}
✂️ **Chunks created:** {build_info.get('chunks_created', 0)}
⏱️ **Build time:** {build_info.get('build_time', 0):.2f}s
🚀 **Ready for queries!**"""
            
            return success_msg, qa_engine
            
        except Exception as e:
            return f"❌ **Index build failed:** {str(e)}", None
    
    def clear_folder_index(folder_path: str) -> str:
        """Clear index cache for folder."""
        if not folder_path:
            return "❌ No folder selected"
        
        try:
            clear_folder_cache(folder_path)
            return "🗑️ **Index cache cleared**\nBuild a new index to use this folder"
        except Exception as e:
            return f"❌ **Failed to clear cache:** {str(e)}"
    
    # Index status display
    index_status = gr.Markdown("Select a folder to see index status")
    
    # Control buttons
    with gr.Row():
        build_index_btn = gr.Button("Build Index", variant="primary", scale=2)
        rebuild_index_btn = gr.Button("Rebuild Index", scale=2)
        clear_cache_btn = gr.Button("Clear Cache", variant="secondary", scale=1)
    
    # Hidden state for QA engine
    qa_engine_state = gr.State(value=None)
    
    return {
        'index_status': index_status,
        'build_index_btn': build_index_btn,
        'rebuild_index_btn': rebuild_index_btn,
        'clear_cache_btn': clear_cache_btn,
        'qa_engine_state': qa_engine_state,
        'get_index_status': get_index_status,
        'build_index_for_folder': build_index_for_folder,
        'clear_folder_index': clear_folder_index
    }

def create_chat_interface() -> Dict[str, gr.Component]:
    """Create chat interface components."""
    
    def respond_to_query(message: str, history: List, qa_engine, folder_path: str) -> Tuple[str, List, str]:
        """Generate response to user query."""
        if not qa_engine:
            return "", history, "❌ No index loaded. Please build an index first."
        
        if not message.strip():
            return "", history, "❌ Please enter a question."
        
        try:
            # Generate answer
            response = qa_engine.answer(message.strip())
            
            # Format response with citations
            answer_text = response.get('answer', 'No answer generated')
            citations = response.get('citations', [])
            
            # Add response to history
            history.append((message, answer_text))
            
            # Format sources for display
            if citations:
                sources_text = "📚 **Sources:**\n\n"
                for citation in citations:
                    file_path = citation.get('relative_path', citation.get('file_path', 'unknown'))
                    header_path = citation.get('header_path', '')
                    snippet = citation.get('snippet', '')[:150] + "..."
                    
                    if header_path:
                        location = f"{file_path} › {header_path}"
                    else:
                        location = file_path
                    
                    sources_text += f"**[{citation['index']}]** {location}\n"
                    if snippet:
                        sources_text += f"*{snippet}*\n\n"
            else:
                sources_text = "No sources cited"
            
            return "", history, sources_text
            
        except Exception as e:
            error_msg = f"❌ Error generating response: {str(e)}"
            return "", history, error_msg
    
    def clear_chat() -> Tuple[List, str]:
        """Clear chat history."""
        return [], "Chat cleared"
    
    def export_chat(history: List, folder_path: str) -> str:
        """Export chat history to markdown."""
        if not history:
            return "❌ No chat history to export"
        
        try:
            # Convert history to Q&A format for export
            questions_and_answers = []
            for question, answer in history:
                # Create mock answer data (in real implementation, you'd store this)
                answer_data = {
                    'answer': answer,
                    'citations': [],  # Would be stored from actual responses
                }
                questions_and_answers.append((question, answer_data))
            
            from backend.qa_engine import export_conversation
            export_path = export_conversation(questions_and_answers, folder_path)
            
            return f"✅ **Chat exported to:** {export_path}"
            
        except Exception as e:
            return f"❌ **Export failed:** {str(e)}"
    
    # Chat interface
    chatbot = gr.Chatbot(
        label="RAG Assistant",
        height=400,
        show_copy_button=True,
        bubble_full_width=False,
        type="tuples"
    )
    
    # Input and controls
    with gr.Row():
        msg_input = gr.Textbox(
            label="Ask a question",
            placeholder="Type your question here...",
            scale=4,
            lines=2
        )
        send_btn = gr.Button("Send", variant="primary", scale=1)
    
    with gr.Row():
        clear_btn = gr.Button("Clear Chat", variant="secondary")
        export_btn = gr.Button("Export Chat", variant="secondary")
    
    # Sources panel
    sources_display = gr.Markdown("Sources will appear here after asking questions")
    
    return {
        'chatbot': chatbot,
        'msg_input': msg_input,
        'send_btn': send_btn,
        'clear_btn': clear_btn,
        'export_btn': export_btn,
        'sources_display': sources_display,
        'respond_to_query': respond_to_query,
        'clear_chat': clear_chat,
        'export_chat': export_chat
    }

def create_settings_panel() -> Dict[str, gr.Component]:
    """Create settings and configuration panel."""
    
    def get_current_config() -> Dict[str, str]:
        """Get current configuration values."""
        return {
            'llm_provider': config.llm_provider,
            'llm_model': config.llm_model,
            'device': config.device,
            'embeddings_model': config.embeddings_model,
            'reranker_model': config.reranker_model,
            'cache_home': str(config.cache_home)
        }
    
    def test_llm_connection() -> str:
        """Test current LLM configuration."""
        try:
            from backend.llm_factory import test_llm_connection, validate_llm_config
            
            # First validate config
            is_valid, message = validate_llm_config()
            if not is_valid:
                return f"❌ **Configuration invalid:** {message}"
            
            # Test connection
            success, result = test_llm_connection()
            if success:
                return f"✅ **LLM connection successful**\nResponse: {result[:100]}..."
            else:
                return f"❌ **LLM connection failed:** {result}"
                
        except Exception as e:
            return f"❌ **Test failed:** {str(e)}"
    
    # Configuration display
    config_display = gr.JSON(
        label="Current Configuration",
        value=get_current_config()
    )
    
    # LLM test
    with gr.Row():
        test_llm_btn = gr.Button("Test LLM Connection", variant="secondary")
        refresh_config_btn = gr.Button("Refresh Config", variant="secondary")
    
    test_result = gr.Markdown("Click 'Test LLM Connection' to verify your setup")
    
    # System info
    system_info = gr.Markdown(f"""**System Information:**
- **Device:** {config.device}
- **Cache Directory:** {config.cache_home}
- **Python Environment:** {os.environ.get('VIRTUAL_ENV', 'Not in virtual environment')}
""")
    
    return {
        'config_display': config_display,
        'test_llm_btn': test_llm_btn,
        'refresh_config_btn': refresh_config_btn,
        'test_result': test_result,
        'system_info': system_info,
        'get_current_config': get_current_config,
        'test_llm_connection': test_llm_connection
    }

def create_file_browser_modal() -> gr.Interface:
    """Create a modal-like file browser interface."""
    
    def list_files_in_folder(folder_path: str) -> str:
        """List markdown files in folder for preview."""
        if not folder_path:
            return "No folder selected"
        
        try:
            files_info = get_markdown_files_list(folder_path)
            
            if not files_info:
                return "No markdown files found in this folder"
            
            # Format file list
            files_text = f"**📁 {folder_path}**\n\n"
            files_text += f"**Found {len(files_info)} markdown files:**\n\n"
            
            for file_info in files_info[:20]:  # Limit to 20 files
                name = file_info['name']
                size = file_info['size_formatted']
                rel_path = file_info['relative_path']
                
                files_text += f"- **{name}** ({size}) - `{rel_path}`\n"
            
            if len(files_info) > 20:
                files_text += f"\n... and {len(files_info) - 20} more files"
            
            return files_text
            
        except Exception as e:
            return f"❌ Error listing files: {str(e)}"
    
    return {
        'list_files_in_folder': list_files_in_folder
    }