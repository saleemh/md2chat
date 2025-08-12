from llama_index.llms.openai import OpenAI
from llama_index.llms.anthropic import Anthropic
from llama_index.llms.ollama import Ollama
from llama_index.core.llms import LLM
from backend.config import config
from typing import Optional
import os

def get_llm(provider: Optional[str] = None, model: Optional[str] = None) -> LLM:
    """
    Factory function to create LLM instances based on provider configuration.
    
    Args:
        provider: LLM provider ('openai', 'anthropic', 'ollama'). Defaults to config.llm_provider
        model: Model name. Defaults to config.llm_model
    
    Returns:
        LLM instance ready for use with LlamaIndex
    
    Raises:
        ValueError: If provider is unsupported or configuration is invalid
        RuntimeError: If required API keys are missing
    """
    provider = provider or config.llm_provider
    model = model or config.llm_model
    
    print(f"🤖 Initializing LLM: {provider}/{model}")
    
    if provider.lower() == "openai":
        return _create_openai_llm(model)
    elif provider.lower() == "anthropic":
        return _create_anthropic_llm(model)
    elif provider.lower() == "ollama":
        return _create_ollama_llm(model)
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}. Supported: openai, anthropic, ollama")

def _create_openai_llm(model: str) -> OpenAI:
    """Create OpenAI LLM instance."""
    api_key = config.openai_api_key
    if not api_key:
        raise RuntimeError(
            "OpenAI API key not found. Please set OPENAI_API_KEY in your .env file or environment variables."
        )
    
    try:
        llm = OpenAI(
            model=model,
            api_key=api_key,
            temperature=0.1,  # Low temperature for more consistent, factual responses
            max_tokens=2048,
            request_timeout=60.0,
            # Newer pydantic model requires explicit defaults for these fields in some versions
            default_headers={},
            logprobs=False,
        )
        print(f"✅ OpenAI LLM created: {model}")
        return llm
        
    except Exception as e:
        raise RuntimeError(f"Failed to create OpenAI LLM: {e}")

def _create_anthropic_llm(model: str) -> Anthropic:
    """Create Anthropic LLM instance."""
    api_key = config.anthropic_api_key
    if not api_key:
        raise RuntimeError(
            "Anthropic API key not found. Please set ANTHROPIC_API_KEY in your .env file or environment variables."
        )
    
    try:
        llm = Anthropic(
            model=model,
            api_key=api_key,
            temperature=0.1,  # Low temperature for more consistent, factual responses
            max_tokens=2048,
            timeout=60.0,
        )
        print(f"✅ Anthropic LLM created: {model}")
        return llm
        
    except Exception as e:
        raise RuntimeError(f"Failed to create Anthropic LLM: {e}")

def _create_ollama_llm(model: str) -> Ollama:
    """Create Ollama LLM instance."""
    base_url = config.ollama_host
    
    try:
        llm = Ollama(
            model=model,
            base_url=base_url,
            temperature=0.1,  # Low temperature for more consistent, factual responses
            request_timeout=120.0,  # Longer timeout for local models
        )
        print(f"✅ Ollama LLM created: {model} at {base_url}")
        return llm
        
    except Exception as e:
        raise RuntimeError(f"Failed to create Ollama LLM: {e}")

def validate_llm_config() -> tuple[bool, str]:
    """
    Validate the current LLM configuration.
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    try:
        provider = config.llm_provider.lower()
        
        if provider == "openai":
            if not config.openai_api_key:
                return False, "OpenAI API key is required but not set"
        elif provider == "anthropic":
            if not config.anthropic_api_key:
                return False, "Anthropic API key is required but not set"  
        elif provider == "ollama":
            # For Ollama, we just need to check if the host is reachable
            # This is a basic validation - actual model availability is checked during use
            pass
        else:
            return False, f"Unsupported provider: {provider}"
            
        return True, "Configuration valid"
        
    except Exception as e:
        return False, f"Configuration validation error: {e}"

def test_llm_connection(llm: Optional[LLM] = None) -> tuple[bool, str]:
    """
    Test LLM connection with a simple query.
    
    Args:
        llm: LLM instance to test. If None, creates one from config
    
    Returns:
        Tuple of (is_connected, response_or_error)
    """
    if llm is None:
        try:
            llm = get_llm()
        except Exception as e:
            return False, f"Failed to create LLM: {e}"
    
    try:
        print("🧪 Testing LLM connection...")
        response = llm.complete("Say 'Hello' if you can hear me.")
        
        if response and response.text:
            print("✅ LLM connection test successful")
            return True, response.text.strip()
        else:
            return False, "Empty response from LLM"
            
    except Exception as e:
        print(f"❌ LLM connection test failed: {e}")
        return False, str(e)

def get_supported_providers() -> list[str]:
    """Get list of supported LLM providers."""
    return ["openai", "anthropic", "ollama"]

def get_model_suggestions() -> dict[str, list[str]]:
    """Get suggested models for each provider."""
    return {
        "openai": [
            "gpt-4",
            "gpt-4-turbo",
            "gpt-3.5-turbo",
            "gpt-4o",
            "gpt-4o-mini"
        ],
        "anthropic": [
            "claude-3-opus-20240229",
            "claude-3-sonnet-20240229", 
            "claude-3-haiku-20240307",
            "claude-3-5-sonnet-20240620"
        ],
        "ollama": [
            "llama3.1:8b",
            "llama3.1:70b",
            "llama2:7b",
            "llama2:13b",
            "mistral:7b",
            "codellama:7b"
        ]
    }

class LLMManager:
    """Manager class for handling multiple LLM instances and switching between them."""
    
    def __init__(self):
        self._llms = {}
        self._current_llm = None
    
    def get_or_create_llm(self, provider: str, model: str) -> LLM:
        """Get existing LLM or create new one."""
        key = f"{provider}:{model}"
        
        if key not in self._llms:
            self._llms[key] = get_llm(provider, model)
        
        return self._llms[key]
    
    def set_current_llm(self, provider: str, model: str):
        """Set the current active LLM."""
        self._current_llm = self.get_or_create_llm(provider, model)
    
    def get_current_llm(self) -> Optional[LLM]:
        """Get the current active LLM."""
        if self._current_llm is None:
            self._current_llm = get_llm()  # Use default from config
        return self._current_llm
    
    def clear_cache(self):
        """Clear cached LLM instances."""
        self._llms.clear()
        self._current_llm = None