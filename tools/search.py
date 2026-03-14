"""
search.py — Web search tool using Tavily

Tavily is purpose-built for AI agents — returns clean,
LLM-ready summaries instead of raw HTML.

Key concept: Tools in LangGraph are just Python functions
decorated with @tool. The LLM decides WHEN to call them.
"""

import os
from langchain_core.tools import tool
from dotenv import load_dotenv

load_dotenv()


@tool
def web_search(query: str) -> str:
    """
    Search the web for current information on a topic.
    Returns a clean summary with sources.
    Use this to find facts, recent events, and supporting evidence.
    
    Args:
        query: The search query string
    
    Returns:
        String with search results and source URLs
    """
    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        
        response = client.search(
            query=query,
            search_depth="advanced",   # Deep search for better results
            max_results=5,
            include_answer=True,        # Get AI-synthesized answer
            include_raw_content=False,
        )
        
        # Format results cleanly for the LLM
        output = f"Query: {query}\n\n"
        
        if response.get("answer"):
            output += f"Summary: {response['answer']}\n\n"
        
        output += "Sources:\n"
        for i, result in enumerate(response.get("results", []), 1):
            output += f"{i}. [{result['title']}]({result['url']})\n"
            output += f"   {result.get('content', '')[:300]}...\n\n"
        
        return output
        
    except ImportError:
        return _fallback_search(query)
    except Exception as e:
        return f"Search failed for '{query}': {str(e)}"


def _fallback_search(query: str) -> str:
    """Fallback if Tavily not available — returns placeholder."""
    return (
        f"[MOCK SEARCH for: {query}]\n"
        "Note: Install tavily-python and set TAVILY_API_KEY for real results.\n"
        "For now, the agent will work with its training knowledge only."
    )
