#!/usr/bin/env python3
"""
MD2Chat RAG - CLI

Interactive command-line interface to index a folder of Markdown files and chat with it.

Usage:
  python app.py --folder /path/to/md --rebuild

Commands inside the chat:
  /reindex       Force rebuild the index for the same folder
  /stats         Show engine and index statistics
  /exit | /quit  Exit the chat
"""

import argparse
import logging
import sys
import signal
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List

# Ensure project root is on path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from backend.config import config
from backend.llm_factory import validate_llm_config, test_llm_connection
from backend.indexing import (
    get_folder_index_stats,
    clear_folder_cache,
)
from backend.qa_engine import create_qa_engine_for_folder, QAEngine


def _print_header() -> None:
    print("🚀 MD2Chat (CLI) - Local RAG for Markdown")
    print(f"📋 Configuration:\n{config}")


def _startup_checks() -> None:
    """Perform startup validation checks for CLI usage."""
    is_valid, message = validate_llm_config()
    if is_valid:
        print(f"✅ LLM Configuration: {message}")
    else:
        print(f"⚠️  LLM Configuration Warning: {message}")
        print("   → You can still run indexing, but LLM queries will fail without valid credentials.")

    if config.llm_provider in ["openai", "anthropic"] and is_valid:
        print("🧪 Testing LLM connection...")
        success, result = test_llm_connection()
        if success:
            print("✅ LLM Connection: Working")
        else:
            print(f"❌ LLM Connection: {result}")

    # Ensure cache directory exists
    if not config.cache_home.exists():
        config.cache_home.mkdir(parents=True, exist_ok=True)
    print(f"📂 Cache Directory: {config.cache_home}")


def _print_build_summary(build_info: Dict[str, Any]) -> None:
    """Pretty-print build summary information."""
    print("✅ Index built successfully!")
    print(f"   📄 Documents loaded: {build_info.get('documents_loaded', 0)}")
    print(f"   ✂️  Chunks created:   {build_info.get('chunks_created', 0)}")
    print(f"   ⏱️  Build time:       {build_info.get('build_time', 0):.2f}s")


def _format_citations(citations: List[Dict[str, Any]], max_snippet_len: int = 160) -> str:
    lines = []
    for c in citations:
        idx = c.get('index', '?')
        rel_path = c.get('relative_path', c.get('file_path', 'unknown'))
        header_path = c.get('header_path') or ''
        if header_path:
            location = f"{rel_path} › {header_path}"
        else:
            location = rel_path
        snippet = (c.get('snippet', '') or '')
        if len(snippet) > max_snippet_len:
            snippet = snippet[:max_snippet_len] + '...'
        lines.append(f"  [{idx}] {location}\n      {snippet}".rstrip())
    return "\n".join(lines) if lines else "  (no sources)"


def build_engine_for_folder(folder: str, force_rebuild: bool) -> Tuple[QAEngine, Dict[str, Any]]:
    """Create or rebuild the QA engine for a folder."""
    if force_rebuild:
        # Clear cache explicitly to guarantee fresh build
        try:
            clear_folder_cache(folder)
        except Exception:
            pass
    qa_engine, build_info = create_qa_engine_for_folder(folder, force_rebuild=force_rebuild)
    return qa_engine, build_info


def chat_loop(folder: str, qa_engine: QAEngine) -> None:
    """Run the interactive chat loop."""
    print("\n💬 Enter your questions. Type /help for commands.")
    last_answer: Optional[Dict[str, Any]] = None

    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Bye!")
            break

        if not user_input:
            continue

        # Commands
        if user_input in {"/exit", "/quit", ":q"}:
            print("👋 Bye!")
            break
        if user_input in {"/help", "?"}:
            print("Commands:\n  /reindex   Force rebuild the index for this folder\n  /stats     Show engine and index statistics\n  /exit      Exit the chat")
            continue
        if user_input == "/stats":
            stats = qa_engine.get_stats()
            idx_stats = get_folder_index_stats(folder)
            print("\n📈 Engine Stats:")
            for k, v in stats.items():
                print(f"  - {k}: {v}")
            print("\n💾 Index Stats:")
            for k in sorted(idx_stats.keys()):
                print(f"  - {k}: {idx_stats[k]}")
            print("")
            continue
        if user_input == "/reindex":
            print("\n🔄 Rebuilding index...")
            qa_engine, build_info = build_engine_for_folder(folder, force_rebuild=True)
            _print_build_summary(build_info)
            print("")
            continue

        # Ask the engine
        try:
            result = qa_engine.answer(user_input)
            last_answer = result
            print("\nAssistant>")
            print(result.get('answer', ''))
            print("\n📚 Sources:\n" + _format_citations(result.get('citations', [])))
            print("")
        except Exception as e:
            print(f"❌ Error: {e}")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MD2Chat - Chat with a folder of Markdown files (CLI)")
    parser.add_argument("--folder", "-f", required=True, help="Path to folder containing .md files")
    parser.add_argument("--rebuild", action="store_true", help="Force re-index the folder before chatting")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    _print_header()
    _startup_checks()

    args = parse_args(argv)
    folder_path = str(Path(args.folder).expanduser().resolve())

    # Build or load engine
    try:
        print(f"\n🏗️  Preparing index for: {folder_path}")
        qa_engine, build_info = build_engine_for_folder(folder_path, force_rebuild=args.rebuild)
        _print_build_summary(build_info)
    except Exception as e:
        print(f"❌ Failed to prepare index: {e}")
        return 1

    # Graceful Ctrl+C handling inside chat loop
    def _sigint_handler(signum, frame):
        print("\n👋 Bye!")
        sys.exit(0)

    signal.signal(signal.SIGINT, _sigint_handler)

    # Start chat loop
    chat_loop(folder_path, qa_engine)
    return 0


if __name__ == "__main__":
    sys.exit(main())