"""
planner.py — Planner Agent

ROLE: Breaks the topic into 5 focused sub-questions for research.

FIX FOR OLLAMA: Ollama models don't reliably support with_structured_output().
Instead we prompt for raw JSON explicitly and parse it manually with fallbacks.
This is the correct pattern for ALL local models.
"""

import json
import re
from pydantic import BaseModel
from utils.state import PipelineState
from utils.llm import get_fast_llm
from rich.console import Console

console = Console()


class PlannerOutput(BaseModel):
    sub_questions: list[str]
    research_plan: str


def planner_node(state: PipelineState) -> dict:
    console.rule("[bold blue]🧠 PLANNER AGENT")
    console.print(f"[dim]Topic: {state.topic}[/dim]")

    llm = get_fast_llm()

    # KEY FIX: Explicitly ask for raw JSON — no markdown, no explanation
    # Local models need very direct instructions to return clean JSON
    prompt = f"""You are a research planner. Break this topic into sub-questions.

Topic: {state.topic}

Respond with ONLY valid JSON. No markdown, no code fences, no explanation.
Exactly this structure:
{{
  "sub_questions": [
    "Question 1?",
    "Question 2?",
    "Question 3?",
    "Question 4?",
    "Question 5?"
  ],
  "research_plan": "One paragraph describing research approach."
}}

The 5 sub_questions must cover: background, current state, challenges, industry adoption, future outlook.

JSON only:"""

    response = llm.invoke(prompt)
    raw = response.content.strip()
    result = _parse_json_safe(raw, state.topic)

    console.print(f"[green]✓ Generated {len(result.sub_questions)} sub-questions[/green]")
    for i, q in enumerate(result.sub_questions, 1):
        console.print(f"  [cyan]{i}.[/cyan] {q}")

    return {
        "sub_questions": result.sub_questions,
        "research_plan": result.research_plan,
        "current_node": "planner",
    }


def _parse_json_safe(raw: str, topic: str) -> PlannerOutput:
    """
    Robustly parses JSON from Ollama output.

    Handles common Ollama quirks:
    - Wraps output in ```json ... ``` fences
    - Adds preamble text before the JSON
    - Adds explanation after the JSON
    - Slightly malformed JSON (trailing commas, etc.)
    """
    # Strip markdown code fences
    cleaned = re.sub(r"```(?:json)?\s*", "", raw).replace("```", "").strip()

    # Extract just the JSON object (first { to last })
    start = cleaned.find("{")
    end = cleaned.rfind("}") + 1
    if start != -1 and end > start:
        cleaned = cleaned[start:end]

    try:
        data = json.loads(cleaned)
        questions = data.get("sub_questions", [])
        plan = data.get("research_plan", "")

        if questions:
            return PlannerOutput(sub_questions=questions, research_plan=plan)

    except json.JSONDecodeError:
        console.print(f"[yellow]⚠ JSON parse failed — using fallback questions[/yellow]")
        console.print(f"[dim]Model returned: {raw[:300]}[/dim]")

    # Fallback: sensible default questions
    return PlannerOutput(
        sub_questions=[
            f"What is the current state of {topic}?",
            f"What are the key trends and drivers shaping {topic}?",
            f"What are the main challenges and limitations in {topic}?",
            f"Which industries are most impacted by {topic}?",
            f"What does the future look like for {topic} over the next 2 years?",
        ],
        research_plan=f"Research {topic} from multiple angles covering current state, key drivers, challenges, industry impact, and future outlook.",
    )
