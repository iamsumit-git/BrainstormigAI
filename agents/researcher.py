"""
researcher.py — Researcher Agent (Parallel version using Send() API)

BEFORE (sequential):
  sub_questions = [Q1, Q2, Q3, Q4, Q5]
  research Q1 → wait → research Q2 → wait → ... → done
  Total time = sum of all question times

AFTER (parallel with Send()):
  sub_questions = [Q1, Q2, Q3, Q4, Q5]
  research Q1 ─┐
  research Q2 ─┤
  research Q3 ─┼─ all fire simultaneously
  research Q4 ─┤
  research Q5 ─┘
  Total time = time of slowest single question (3x–5x faster)

HOW Send() WORKS — THE KEY CONCEPT:
  Normal node:   receives state → does work → returns dict
  Send() fanout: a routing function returns a LIST of Send() objects
                 LangGraph spawns one parallel worker per Send()
                 Each worker gets its own isolated child state
                 All worker results are merged back via operator.add

THE PATTERN:
  ┌─────────────────────────────────────────────────────────┐
  │  dispatch_research(state) → [                           │
  │      Send("research_worker", {topic, sub_question: Q1}) │
  │      Send("research_worker", {topic, sub_question: Q2}) │
  │      Send("research_worker", {topic, sub_question: Q3}) │
  │  ]                                                      │
  └─────────────────────────────────────────────────────────┘
       │              │              │
       ▼              ▼              ▼
  [worker Q1]   [worker Q2]   [worker Q3]   ← run in parallel
       │              │              │
       └──────────────┴──────────────┘
                      │ fan-in: operator.add merges results
                      ▼
              research_results = [R1, R2, R3]
"""

import re
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent as lg_react_agent
from langgraph.types import Send

from utils.state import PipelineState, SingleQuestionState, ResearchResult
from utils.llm import get_llm
from tools.search import web_search
from rich.console import Console

console = Console()


# ── Fan-out: dispatch function ─────────────────────────────────────────────
def dispatch_research(state: PipelineState) -> list[Send]:
    """
    ROUTING FUNCTION — called by add_conditional_edges in graph.py.

    This function does NOT do any research itself.
    It simply reads the sub_questions list and returns one Send()
    object per question. LangGraph then spawns each as a parallel worker.

    Send(node_name, child_state_dict):
      - node_name:        which node to run ("research_worker")
      - child_state_dict: the state to pass to that worker
                          must match SingleQuestionState schema

    WHY a routing function instead of a node?
    - Nodes return state updates (dicts)
    - Routing functions return Send() lists — a different return type
    - LangGraph calls routing functions via add_conditional_edges
    - This is the ONLY way to dynamically spawn parallel workers at runtime
    """
    console.rule("[bold yellow]🚀 DISPATCHING PARALLEL RESEARCH")
    console.print(f"[yellow]Spawning {len(state.sub_questions)} parallel workers...[/yellow]")

    for i, q in enumerate(state.sub_questions, 1):
        console.print(f"  [cyan]{i}.[/cyan] {q[:70]}...")

    # One Send() per sub-question = one parallel worker per question
    return [
        Send(
            "research_worker",          # node name to invoke
            {                           # SingleQuestionState fields
                "topic": state.topic,
                "sub_question": question,
            }
        )
        for question in state.sub_questions
    ]


# ── Worker: runs once per sub-question, in parallel ────────────────────────
def research_worker(state: SingleQuestionState) -> dict:
    """
    PARALLEL WORKER NODE — runs once per sub-question, all simultaneously.

    Receives: SingleQuestionState (topic + ONE sub_question)
    Returns:  {"research_results": [one ResearchResult]}

    Because PipelineState.research_results uses operator.add,
    each worker's single-item list gets APPENDED to the shared list.
    LangGraph handles the merge automatically — no locking, no race conditions.

    This node is registered in graph.py as "research_worker".
    It can run N times concurrently where N = len(sub_questions).
    """
    question = state["sub_question"] if isinstance(state, dict) else state.sub_question
    topic    = state["topic"]        if isinstance(state, dict) else state.topic

    console.print(f"[yellow]  🔍 Worker started:[/yellow] {question[:60]}...")

    llm = get_llm(temperature=0.1)   # Low temp for factual research
    agent = lg_react_agent(llm, [web_search])

    try:
        result = agent.invoke({
            "messages": [
                HumanMessage(content=f"""Research this question thoroughly with specific facts and data.

Question: {question}
Context: Part of a larger report on: {topic}

Instructions:
- Search for current, accurate information
- Include specific statistics or examples
- Note the most important sources
- Be comprehensive but focused on this specific question""")
            ]
        })

        final_answer = result["messages"][-1].content
        sources = _extract_sources(result["messages"])

        console.print(f"[green]  ✓ Worker done:[/green] {question[:50]}... ({len(final_answer)} chars)")

        # Return a list with ONE result — operator.add appends it to parent state
        return {
            "research_results": [
                ResearchResult(
                    sub_question=question,
                    answer=final_answer,
                    sources=sources[:3],
                )
            ]
        }

    except Exception as e:
        console.print(f"[red]  ✗ Worker failed:[/red] {question[:50]}... → {e}")
        # Never crash a parallel worker — return empty result so others continue
        return {
            "research_results": [
                ResearchResult(
                    sub_question=question,
                    answer=f"Research failed: {str(e)}",
                    sources=[],
                )
            ]
        }


# ── Helper ─────────────────────────────────────────────────────────────────
def _extract_sources(messages) -> list[str]:
    """Extract unique URLs from all tool result messages."""
    sources = []
    for msg in messages:
        content = str(getattr(msg, "content", ""))
        urls = re.findall(r'https?://[^\s\)]+', content)
        sources.extend(urls)
    seen = set()
    unique = []
    for url in sources:
        if url not in seen:
            seen.add(url)
            unique.append(url)
    return unique
