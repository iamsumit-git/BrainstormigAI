"""
graph.py — THE MAIN LANGGRAPH PIPELINE (with Send() parallel research)

WHAT CHANGED vs original:
  - "researcher" single node  →  dispatch_research() + "research_worker" node
  - add_edge("planner", "researcher")  →  add_conditional_edges with dispatch
  - research_worker added as a new node
  - writer now fans-in after ALL parallel workers complete

GRAPH TOPOLOGY (updated):

  [START]
     │
     ▼
  [planner]              ← breaks topic into sub-questions
     │
     │  dispatch_research() returns [Send(), Send(), Send()...]
     ▼
  [research_worker] ×N   ← N workers run IN PARALLEL (one per sub-question)
  [research_worker] ×N       each writes one ResearchResult via operator.add
  [research_worker] ×N
     │
     │  fan-in: all workers must finish before writer starts
     ▼
  [writer]  ◄────────────────────────┐
     │                               │
     ▼                               │ "revise"
  [critic]  ──── should_revise() ────┤
     │                               │
     │ "publish"                     │
     ▼
  [publisher]
     │
     ▼
  [END]

KEY CONCEPT — Fan-out / Fan-in:
  Fan-out: dispatch_research() spawns N parallel Send() workers
  Fan-in:  LangGraph automatically waits for ALL workers to finish
           before letting the next node (writer) proceed.
           This is called a "superstep" — all parallel work in one step.
"""

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from utils.state import PipelineState, SingleQuestionState
from agents.planner import planner_node
from agents.researcher import dispatch_research, research_worker
from agents.writer import writer_node
from agents.critic import critic_node, should_revise
from agents.publisher import publisher_node


def build_pipeline(use_checkpointing: bool = False):
    """
    Builds and compiles the multi-agent pipeline with parallel research.

    Send() API changes vs original:
      BEFORE: graph.add_edge("planner", "researcher")
              — single researcher node ran questions one by one

      AFTER:  graph.add_conditional_edges("planner", dispatch_research)
              graph.add_node("research_worker", research_worker)
              graph.add_edge("research_worker", "writer")
              — dispatch_research fans out to N parallel workers
              — all workers feed into writer via fan-in
    """

    # ── 1. Initialise graph ────────────────────────────────────────────────
    graph = StateGraph(PipelineState)

    # ── 2. Register nodes ──────────────────────────────────────────────────
    graph.add_node("planner",         planner_node)

    # research_worker uses SingleQuestionState (child state for Send() workers)
    # LangGraph handles the state type mismatch automatically —
    # Send() passes SingleQuestionState, worker returns partial PipelineState update
    graph.add_node("research_worker", research_worker)

    graph.add_node("writer",          writer_node)
    graph.add_node("critic",          critic_node)
    graph.add_node("publisher",       publisher_node)

    # ── 3. Unconditional edges ─────────────────────────────────────────────
    graph.add_edge(START,              "planner")
    # Note: NO edge from planner → research_worker here
    # That connection is made below via add_conditional_edges + Send()

    # Fan-in edge: after ALL parallel workers finish → writer
    # LangGraph automatically waits for every research_worker to complete
    graph.add_edge("research_worker",  "writer")

    graph.add_edge("writer",           "critic")
    graph.add_edge("publisher",        END)

    # ── 4. Send() fan-out edge (THE KEY CHANGE) ────────────────────────────
    #
    # add_conditional_edges("planner", dispatch_research) means:
    #   "After planner runs, call dispatch_research(state)"
    #   "dispatch_research returns a list of Send() objects"
    #   "LangGraph spawns one parallel research_worker per Send()"
    #
    # Unlike normal conditional edges that return a string (route name),
    # dispatch_research returns Send() objects — LangGraph detects this
    # and treats it as a parallel fan-out automatically.
    #
    # No dict mapping needed — Send() carries both the target node
    # name AND the child state, so LangGraph knows exactly what to do.
    graph.add_conditional_edges(
        "planner",          # source node
        dispatch_research,  # returns list[Send] — triggers parallel fan-out
    )

    # ── 5. Critic loop (unchanged) ─────────────────────────────────────────
    graph.add_conditional_edges(
        "critic",
        should_revise,
        {
            "revise":  "writer",
            "publish": "publisher",
        }
    )

    # ── 6. Compile ─────────────────────────────────────────────────────────
    if use_checkpointing:
        memory = MemorySaver()
        return graph.compile(checkpointer=memory)

    return graph.compile()


def visualize_graph():
    """Print Mermaid diagram of graph structure."""
    pipeline = build_pipeline()
    try:
        img = pipeline.get_graph().draw_mermaid_png()
        with open("pipeline_graph.png", "wb") as f:
            f.write(img)
        print("Graph saved to pipeline_graph.png")
    except Exception:
        print(pipeline.get_graph().draw_mermaid())
