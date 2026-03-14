"""
writer.py — Writer Agent

ROLE: Takes all research results and synthesizes them into a
well-structured, readable report/article.

On revision loops (revision_count > 0), it also receives
critic feedback and improves the previous draft accordingly.

KEY LANGGRAPH CONCEPTS:
  1. Conditional behaviour — same node acts differently based on state
  2. Accessing history — reads critic_feedback_history for context
  3. Prompt engineering — structured prompts with dynamic context injection
"""

from utils.state import PipelineState
from utils.llm import get_llm
from rich.console import Console

console = Console()


def writer_node(state: PipelineState) -> dict:
    """
    Writer agent node.
    
    First pass: synthesizes research into clean draft
    Revision pass: improves draft based on critic feedback
    
    Returns partial state with updated draft.
    """
    console.rule("[bold green]✍️  WRITER AGENT")
    
    is_revision = state.revision_count > 0
    
    if is_revision:
        console.print(f"[yellow]Revision #{state.revision_count} based on critic feedback[/yellow]")
    else:
        console.print("[dim]First draft...[/dim]")
    
    llm = get_llm(temperature=0.7)  # Higher temp for creative writing
    
    # Format all research into a context block
    research_context = _format_research(state)
    
    # Build prompt differently for first draft vs revision
    if not is_revision:
        prompt = _build_first_draft_prompt(state.topic, research_context, state.research_plan)
    else:
        prompt = _build_revision_prompt(state.topic, state.draft, state.latest_feedback, research_context)
    
    response = llm.invoke(prompt)
    draft = response.content
    
    console.print(f"[green]✓ Draft written ({len(draft.split())} words)[/green]")
    
    return {
        "draft": draft,
        "revision_count": state.revision_count + 1,
        "current_node": "writer",
    }


def _format_research(state: PipelineState) -> str:
    """Format all research results into a clean context string."""
    parts = []
    for i, result in enumerate(state.research_results, 1):
        parts.append(f"### Research {i}: {result.sub_question}")
        parts.append(result.answer)
        if result.sources:
            parts.append(f"Sources: {', '.join(result.sources[:2])}")
        parts.append("")
    return "\n".join(parts)


def _build_first_draft_prompt(topic: str, research: str, plan: str) -> str:
    return f"""You are an expert writer creating a comprehensive, well-structured report.

TOPIC: {topic}

RESEARCH PLAN:
{plan}

RESEARCH FINDINGS:
{research}

Write a complete, engaging report that:
1. Starts with an executive summary (3-4 sentences)
2. Has clear sections with ## headers
3. Integrates all research findings naturally
4. Uses specific data points and examples
5. Has a conclusion with key takeaways
6. Is written for a smart, non-technical audience

Format: Markdown
Length: 600-900 words
Tone: Authoritative but accessible

Write the full report now:"""


def _build_revision_prompt(topic: str, draft: str, feedback, research: str) -> str:
    weaknesses = "\n".join(f"- {w}" for w in feedback.weaknesses) if feedback else ""
    improvements = "\n".join(f"- {i}" for i in feedback.specific_improvements) if feedback else ""
    
    return f"""You are revising a report based on expert feedback.

TOPIC: {topic}

ORIGINAL DRAFT:
{draft}

CRITIC FEEDBACK (Score: {feedback.score if feedback else 'N/A'}/10):
Weaknesses to fix:
{weaknesses}

Specific improvements needed:
{improvements}

ADDITIONAL RESEARCH CONTEXT:
{research}

Rewrite the full report addressing ALL feedback points.
Keep what was good. Fix everything flagged.
Maintain the same markdown structure but improve content quality.

Write the improved full report now:"""
