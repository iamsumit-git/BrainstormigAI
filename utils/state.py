"""
state.py — Shared pipeline state

This is THE most important file in a LangGraph project.
Every agent reads from and writes to this state object.
LangGraph handles passing it through the graph automatically.

Key LangGraph concepts:
  - State is a TypedDict (or Pydantic model)
  - Each node receives the FULL state and returns a PARTIAL update
  - LangGraph merges the partial update into the full state
  - Annotated[list, operator.add] means "append to list" instead of "replace"

Send() API — TWO state classes needed:
  ┌─────────────────────────────────────────────────────┐
  │  PipelineState  (PARENT — shared by all top nodes)  │
  │    topic, sub_questions, research_results, draft... │
  └─────────────────────────────────────────────────────┘
            │  Send() spawns N parallel workers
            ▼
  ┌─────────────────────────────────────────────────────┐
  │  SingleQuestionState  (CHILD — per worker copy)     │
  │    topic + ONE sub_question per worker              │
  └─────────────────────────────────────────────────────┘
            │  Each worker returns ResearchResult
            ▼  operator.add merges all back into parent
  ┌─────────────────────────────────────────────────────┐
  │  PipelineState.research_results  (fan-in point)     │
  │    [result1, result2, result3, ...]  ← all merged   │
  └─────────────────────────────────────────────────────┘
"""

import operator
from typing import Annotated, Any
from pydantic import BaseModel, Field


class ResearchResult(BaseModel):
    """Single research result for one sub-question."""
    sub_question: str
    answer: str
    sources: list[str] = Field(default_factory=list)


class CriticFeedback(BaseModel):
    """Structured feedback from the Critic agent."""
    score: int = Field(description="Quality score 1-10")
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    specific_improvements: list[str] = Field(default_factory=list)
    approved: bool = Field(description="True if score >= threshold")


class SingleQuestionState(BaseModel):
    """
    CHILD state — used ONLY by the parallel research worker node.

    Send() API requires a dedicated state for each spawned worker.
    Each worker gets:
      - topic:        the overall research topic (for context)
      - sub_question: ONE specific question this worker must answer

    Why separate from PipelineState?
    - Workers run in parallel, each with their own isolated state copy
    - They don't need (or see) draft, critic_feedback, etc.
    - Keeping it minimal = less memory, cleaner separation
    - Workers write ONLY research_results back to PipelineState
    """
    topic: str
    sub_question: str


class PipelineState(BaseModel):
    """
    PARENT state — passed through every TOP-LEVEL node in the graph.

    LangGraph Key Concepts:
    - Simple fields (str, int) get REPLACED on each update
    - List fields with Annotated[list, operator.add] get APPENDED to
    - Optional fields start as None and get filled as pipeline progresses

    With Send() parallel research:
    - research_results still uses operator.add
    - Each parallel worker appends its ONE result
    - LangGraph merges all worker results automatically at fan-in
    - Order of results may vary (parallel = non-deterministic order)
    """

    # ── Input ──────────────────────────────────────────────
    topic: str = ""

    # ── Planner output ─────────────────────────────────────
    sub_questions: list[str] = Field(default_factory=list)
    research_plan: str = ""

    # ── Researcher output ──────────────────────────────────
    # operator.add = APPEND not replace
    # Each parallel worker adds ONE result → all get merged here
    research_results: Annotated[list[ResearchResult], operator.add] = Field(
        default_factory=list
    )

    # ── Writer output ──────────────────────────────────────
    draft: str = ""
    revision_count: int = 0

    # ── Critic output ──────────────────────────────────────
    critic_feedback_history: Annotated[list[CriticFeedback], operator.add] = Field(
        default_factory=list
    )
    latest_feedback: CriticFeedback | None = None

    # ── Publisher output ───────────────────────────────────
    final_content: str = ""
    output_path: str = ""
    published: bool = False

    # ── Pipeline control ───────────────────────────────────
    error: str = ""
    current_node: str = ""

    class Config:
        arbitrary_types_allowed = True
