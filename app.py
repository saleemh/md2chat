#!/usr/bin/env python3
"""
MD2Chat RAG Application

A local-first RAG system for chatting with Markdown documentation.
"""

import gradio as gr
import logging
import sys
import os
from pathlib import Path
from typing import Dict, Any, Optional

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from backend.config import config
from backend.llm_factory import validate_llm_config, test_llm_connection
from ui.components import (
    create_folder_selector, create_index_panel, 
    create_chat_interface, create_settings_panel, create_file_browser_modal
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(config.cache_home / 'app.log')
    ]
)

logger = logging.getLogger(__name__)

def create_main_interface():
    """Create the main Gradio interface."""
    
    # Global state
    current_qa_engine = gr.State(value=None)
    current_folder = gr.State(value="")
    chat_history = gr.State(value=[])
    
    with gr.Blocks(
        title="MD2Chat - Local RAG for Markdown",
        theme=gr.themes.Soft(),
        css="""
        .gradio-container {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        .folder-panel {
            background-color: #f8f9fa;
            padding: 15px;
            border-radius: 8px;
            border: 1px solid #e9ecef;
        }
        .status-panel {
            background-color: #fff3cd;
            padding: 10px;
            border-radius: 6px;
            border: 1px solid #ffeaa7;
        }
        """
    ) as demo:
        
        # Header
        gr.Markdown("""
        # 🤖 MD2Chat - Local RAG for Markdown
        
        **Chat with your Markdown documentation using advanced RAG (Retrieval-Augmented Generation)**
        
        Features: Vector + BM25 hybrid search • Cross-encoder reranking • Heading-aware chunking • Local embeddings • Cited answers
        """)
        
        # Display current configuration
        with gr.Row():
            gr.Markdown(f"""
            **Current Setup:** {config.llm_provider}/{config.llm_model} • Device: {config.device} • Cache: {config.cache_home}
            """)
        
        # Main layout
        with gr.Row():
            # Left panel - Folder selection and index management
            with gr.Column(scale=1, elem_classes=["folder-panel"]):
                gr.Markdown("## 📁 Document Source")
                
                # Create folder selector components
                folder_components = create_folder_selector()
                folder_input = folder_components['folder_input']
                browse_btn = folder_components['browse_btn']
                folder_dropdown = folder_components['folder_dropdown']
                folder_stats = folder_components['folder_stats']
                folder_status = folder_components['folder_status']
                
                gr.Markdown("## 🔍 Index Management")
                
                # Create index panel components
                index_components = create_index_panel()
                index_status = index_components['index_status']
                build_index_btn = index_components['build_index_btn']
                rebuild_index_btn = index_components['rebuild_index_btn']
                clear_cache_btn = index_components['clear_cache_btn']
                qa_engine_state = index_components['qa_engine_state']
                
                # File browser
                gr.Markdown("## 📄 Files Preview")
                file_browser = create_file_browser_modal()
                files_list = gr.Markdown("Select a folder to see files")
        
            # Right panel - Chat interface
            with gr.Column(scale=2):
                gr.Markdown("## 💬 Chat Interface")
                
                # Create chat components
                chat_components = create_chat_interface()
                chatbot = chat_components['chatbot']
                msg_input = chat_components['msg_input']
                send_btn = chat_components['send_btn']
                clear_btn = chat_components['clear_btn']
                export_btn = chat_components['export_btn']
                sources_display = chat_components['sources_display']
        
        # Settings panel (collapsible)
        with gr.Accordion("⚙️ Settings & Configuration", open=False):
            settings_components = create_settings_panel()
            config_display = settings_components['config_display']
            test_llm_btn = settings_components['test_llm_btn']
            refresh_config_btn = settings_components['refresh_config_btn']
            test_result = settings_components['test_result']
            system_info = settings_components['system_info']
        
        # Event handlers
        
        # Folder selection events
        folder_input.change(
            fn=lambda folder_path: (
                index_components['get_index_status'](folder_path),
                file_browser['list_files_in_folder'](folder_path),
                folder_path
            ),
            inputs=[folder_input],
            outputs=[index_status, files_list, current_folder]
        )
        
        # Index management events
        build_index_btn.click(
            fn=lambda folder_path: index_components['build_index_for_folder'](folder_path, False),
            inputs=[current_folder],
            outputs=[index_status, qa_engine_state]
        ).then(
            fn=lambda folder_path: index_components['get_index_status'](folder_path),
            inputs=[current_folder],
            outputs=[index_status]
        )
        
        rebuild_index_btn.click(
            fn=lambda folder_path: index_components['build_index_for_folder'](folder_path, True),
            inputs=[current_folder],
            outputs=[index_status, qa_engine_state]
        ).then(
            fn=lambda folder_path: index_components['get_index_status'](folder_path),
            inputs=[current_folder],
            outputs=[index_status]
        )
        
        clear_cache_btn.click(
            fn=lambda folder_path: (
                index_components['clear_folder_index'](folder_path),
                None  # Clear QA engine
            ),
            inputs=[current_folder],
            outputs=[index_status, qa_engine_state]
        )
        
        # Chat events
        def handle_message_submit(message, history, qa_engine, folder_path):
            """Handle message submission."""
            if not qa_engine:
                return "", history, "❌ Please build an index first", history
            
            response_tuple = chat_components['respond_to_query'](
                message, history, qa_engine, folder_path
            )
            
            return response_tuple + (response_tuple[1],)  # Add history to outputs
        
        # Message submission via button
        send_btn.click(
            fn=handle_message_submit,
            inputs=[msg_input, chat_history, qa_engine_state, current_folder],
            outputs=[msg_input, chatbot, sources_display, chat_history]
        )
        
        # Message submission via Enter
        msg_input.submit(
            fn=handle_message_submit,
            inputs=[msg_input, chat_history, qa_engine_state, current_folder],
            outputs=[msg_input, chatbot, sources_display, chat_history]
        )
        
        # Clear chat
        clear_btn.click(
            fn=lambda: chat_components['clear_chat'](),
            outputs=[chatbot, sources_display]
        ).then(
            fn=lambda: [],
            outputs=[chat_history]
        )
        
        # Export chat
        export_btn.click(
            fn=lambda history, folder_path: chat_components['export_chat'](history, folder_path),
            inputs=[chat_history, current_folder],
            outputs=[sources_display]
        )
        
        # Settings events
        test_llm_btn.click(
            fn=settings_components['test_llm_connection'],
            outputs=[test_result]
        )
        
        refresh_config_btn.click(
            fn=settings_components['get_current_config'],
            outputs=[config_display]
        )
    
    return demo

def startup_checks():
    """Perform startup validation checks."""
    print("🚀 Starting MD2Chat RAG Application")
    print(f"📋 Configuration:\n{config}")
    
    # Validate LLM configuration
    is_valid, message = validate_llm_config()
    if is_valid:
        print(f"✅ LLM Configuration: {message}")
    else:
        print(f"⚠️  LLM Configuration Warning: {message}")
        print("   → You can still use the app, but configure your API keys for full functionality")
    
    # Test LLM connection (optional)
    if config.llm_provider in ["openai", "anthropic"] and is_valid:
        print("🧪 Testing LLM connection...")
        try:
            success, result = test_llm_connection()
            if success:
                print(f"✅ LLM Connection: Working")
            else:
                print(f"❌ LLM Connection: {result}")
        except Exception as e:
            print(f"⚠️  LLM Connection Test: {e}")
    
    # Check cache directory
    print(f"📂 Cache Directory: {config.cache_home}")
    if not config.cache_home.exists():
        config.cache_home.mkdir(parents=True, exist_ok=True)
        print("   → Created cache directory")
    
    print("🎯 Startup checks complete")

def main():
    """Main application entry point."""
    
    # Perform startup checks
    startup_checks()
    
    # Create and launch interface
    try:
        demo = create_main_interface()
        
        print(f"🌐 Launching on http://{config.gradio_host}:{config.gradio_port}")
        print("📖 Usage:")
        print("   1. Select a folder containing Markdown files")
        print("   2. Build the index (this may take a few minutes)")  
        print("   3. Start asking questions!")
        print("\n💡 Tip: The first time you use the app, models will be downloaded which may take some time")
        
        demo.launch(
            server_name=config.gradio_host,
            server_port=config.gradio_port,
            share=config.gradio_share,
            show_api=False,
            show_error=True
        )
        
    except KeyboardInterrupt:
        print("\n👋 Shutting down gracefully...")
    except Exception as e:
        print(f"❌ Application error: {e}")
        logger.error(f"Application error: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()