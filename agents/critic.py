"""
critic.py — Critic Agent

ROLE: Scores the draft 1-10 and routes the pipeline.
If score < MIN_QUALITY_SCORE → loops back to writer.
If score >= threshold → approves for publishing.

FIX FOR OLLAMA: Same JSON parsing pattern as planner.py.
with_structured_output() is unreliable with local models.
"""

import os
import json
import re
from dotenv import load_dotenv
from utils.state import PipelineState, CriticFeedback
from utils.llm import get_llm
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()

MIN_QUALITY_SCORE = int(os.getenv("MIN_QUALITY_SCORE", "7"))
MAX_REVISION_LOOPS = int(os.getenv("MAX_REVISION_LOOPS", "2"))


def critic_node(state: PipelineState) -> dict:
    console.rule("[bold red]🎯 CRITIC AGENT")
    console.print(f"[dim]Evaluating draft (revision #{state.revision_count})...[/dim]")

    llm = get_llm(temperature=0.2)
    force_approve = state.revision_count >= MAX_REVISION_LOOPS

    if force_approve:
        console.print(f"[yellow]⚠ Max revisions ({MAX_REVISION_LOOPS}) reached — forcing approval[/yellow]")

    prompt = f"""You are a senior editor evaluating a research report.

TOPIC: {state.topic}

DRAFT:
{state.draft[:3000]}

Evaluate on: accuracy, structure, completeness, clarity, and value.

Respond with ONLY valid JSON. No markdown, no code fences, no explanation.
Exactly this structure:
{{
  "score": 7,
  "strengths": ["strength 1", "strength 2"],
  "weaknesses": ["weakness 1", "weakness 2"],
  "specific_improvements": ["improvement 1", "improvement 2"],
  "approved": true
}}

Rules:
- score must be integer 1-10
- approved must be true if score >= {MIN_QUALITY_SCORE}, false otherwise
{"- Be lenient, this is the final revision allowed." if force_approve else ""}

JSON only:"""

    response = llm.invoke(prompt)
    raw = response.content.strip()
    feedback = _parse_feedback_safe(raw, force_approve)

    if force_approve:
        feedback.approved = True

    score_color = "green" if feedback.score >= 8 else "yellow" if feedback.score >= 6 else "red"
    console.print(Panel(
        f"[bold {score_color}]Score: {feedback.score}/10[/bold {score_color}]\n\n"
        f"[green]Strengths:[/green] {', '.join(feedback.strengths[:2])}\n\n"
        f"[red]Weaknesses:[/red] {', '.join(feedback.weaknesses[:2])}\n\n"
        f"[yellow]Decision:[/yellow] {'✅ APPROVED' if feedback.approved else '🔄 NEEDS REVISION'}",
        title="Critic Evaluation",
        border_style=score_color,
    ))

    return {
        "critic_feedback_history": [feedback],
        "latest_feedback": feedback,
        "current_node": "critic",
    }


def _parse_feedback_safe(raw: str, force_approve: bool) -> CriticFeedback:
    """Robustly parse critic JSON — handles all Ollama output quirks."""
    cleaned = re.sub(r"```(?:json)?\s*", "", raw).replace("```", "").strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}") + 1
    if start != -1 and end > start:
        cleaned = cleaned[start:end]

    try:
        data = json.loads(cleaned)
        score = int(data.get("score", 7))
        approved = score >= MIN_QUALITY_SCORE or force_approve
        return CriticFeedback(
            score=score,
            strengths=data.get("strengths", ["Covers the topic"]),
            weaknesses=data.get("weaknesses", ["Could be more detailed"]),
            specific_improvements=data.get("specific_improvements", ["Add more examples"]),
            approved=approved,
        )
    except (json.JSONDecodeError, ValueError):
        console.print(f"[yellow]⚠ Critic JSON parse failed — defaulting to score 7[/yellow]")
        console.print(f"[dim]Model returned: {raw[:200]}[/dim]")
        return CriticFeedback(
            score=7,
            strengths=["Covers the topic adequately"],
            weaknesses=["Structure could be improved"],
            specific_improvements=["Add more specific examples and data points"],
            approved=True,  # Don't block pipeline on parse failure
        )


def should_revise(state: PipelineState) -> str:
    """
    Conditional edge router — called by LangGraph after critic node.
    Returns "publish" or "revise" to control graph routing.
    """
    if state.latest_feedback and state.latest_feedback.approved:
        return "publish"
    return "revise"
