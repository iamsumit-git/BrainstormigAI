"""
llm.py — LLM factory (Ollama-first, cloud fallback)

PRIMARY: Ollama running locally — 100% free, no API keys needed.
FALLBACK: Claude or GPT-4o if OLLAMA_AVAILABLE=false in .env

Key concept: LangChain's unified interface means Ollama, Claude,
and GPT-4o are ALL called identically — same .invoke(), .stream(),
.bind_tools(). Swap providers without touching agent code.

OLLAMA SETUP (one time):
  1. Install: https://ollama.com/download
  2. Pull a model:
       ollama pull llama3.1        # Best overall (8B) — recommended
       ollama pull mistral         # Fast + good at tool calling
       ollama pull qwen2.5         # Great for structured output
       ollama pull deepseek-r1     # Best reasoning model locally
  3. Ollama runs automatically at http://localhost:11434

RECOMMENDED MODELS BY TASK:
  - Best all-round:   llama3.1 or qwen2.5:14b
  - Tool calling:     mistral or llama3.1
  - Structured JSON:  qwen2.5 or llama3.1
  - Fast/lightweight: llama3.2:3b or mistral:7b
"""

import os
from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel

load_dotenv()


def get_llm(temperature: float = 0.7) -> BaseChatModel:
    """
    Returns Ollama LLM by default.
    Falls back to cloud provider if OLLAMA_AVAILABLE=false in .env
    """
    use_ollama = os.getenv("OLLAMA_AVAILABLE", "true").lower() != "false"

    if use_ollama:
        return _get_ollama(temperature=temperature)

    # Cloud fallback
    model = os.getenv("LLM_MODEL", "claude-3-5-sonnet-20241022")
    if "claude" in model:
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=model,
            temperature=temperature,
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
        )
    else:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            openai_api_key=os.getenv("OPENAI_API_KEY"),
        )


def get_fast_llm() -> BaseChatModel:
    """
    Faster/lighter model for quick tasks like planning.
    Uses a smaller Ollama model to save memory.
    """
    use_ollama = os.getenv("OLLAMA_AVAILABLE", "true").lower() != "false"

    if use_ollama:
        # Use a smaller model for fast tasks — less RAM needed
        fast_model = os.getenv("OLLAMA_FAST_MODEL", "llama3.2:3b")
        return _get_ollama(model=fast_model, temperature=0.3)

    # Cloud fallback — cheapest fast model
    model = os.getenv("LLM_MODEL", "claude-3-5-sonnet-20241022")
    if "claude" in model:
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model="claude-3-haiku-20240307",
            temperature=0.3,
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
        )
    else:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.3,
            openai_api_key=os.getenv("OPENAI_API_KEY"),
        )


def _get_ollama(model: str = None, temperature: float = 0.7) -> BaseChatModel:
    """
    Initialise Ollama LLM via LangChain.

    KEY CONCEPT:
    Ollama runs a local REST server at http://localhost:11434
    langchain-ollama wraps it with the exact same interface as
    ChatAnthropic or ChatOpenAI — zero code changes needed in agents.

    Tool calling support:
    - llama3.1, mistral, qwen2.5 all support .bind_tools()
    - This means the Researcher's ReAct agent works identically locally
    """
    try:
        from langchain_ollama import ChatOllama
    except ImportError:
        raise ImportError(
            "langchain-ollama not installed.\n"
            "Run: pip install langchain-ollama"
        )

    ollama_model = model or os.getenv("OLLAMA_MODEL", "llama3.1")
    ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    return ChatOllama(
        model=ollama_model,
        temperature=temperature,
        base_url=ollama_base_url,
        # These settings improve structured output reliability
        format=None,           # Let agents control format per-call
        num_predict=4096,      # Max tokens to generate
        num_ctx=8192,          # Context window (increase for long research)
    )


def check_ollama_connection() -> dict:
    """
    Utility: verify Ollama is running and list available models.
    Call this from CLI to debug connection issues.

    Usage:
        from utils.llm import check_ollama_connection
        print(check_ollama_connection())
    """
    import requests
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=3)
        models = [m["name"] for m in resp.json().get("models", [])]
        return {
            "connected": True,
            "url": base_url,
            "available_models": models,
            "recommended": [m for m in models if any(
                x in m for x in ["llama3", "mistral", "qwen", "deepseek"]
            )],
        }
    except Exception as e:
        return {
            "connected": False,
            "url": base_url,
            "error": str(e),
            "fix": "Run 'ollama serve' or install from https://ollama.com",
        }
