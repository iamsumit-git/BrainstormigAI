# 🤖 Multi-Agent Research Pipeline

A production-grade multi-agent AI system built with **LangGraph** that researches any topic and produces a polished, cited report — automatically.

## Architecture

```
[START]
   │
   ▼
[Planner]      → Breaks topic into 4-6 focused sub-questions
   │
   ▼
[Researcher]   → ReAct agent searches web for each sub-question
   │
   ▼
[Writer]  ◄────────────────────────┐
   │                               │ (if score < threshold)
   ▼                               │
[Critic]  ──── scores 1-10 ────────┘
   │
   │ (if score >= threshold)
   ▼
[Publisher]    → Formats + saves markdown report
   │
   ▼
[END]
```

## What You'll Learn

| Concept | Where it's used |
|---|---|
| **StateGraph + TypedDict state** | `graph.py`, `utils/state.py` |
| **Node functions + partial updates** | Every `agents/*.py` |
| **Unconditional edges** | `graph.py` → `add_edge()` |
| **Conditional edges (routing)** | `graph.py` → `add_conditional_edges()` |
| **Revision loops** | `critic.py` → `should_revise()` |
| **structured_output** | `planner.py`, `critic.py` |
| **ReAct agent with tools** | `researcher.py` |
| **Tool calling** | `tools/search.py` |
| **Streaming events** | `main.py` → `pipeline.stream()` |
| **Checkpointing / memory** | `graph.py` → `MemorySaver` |
| **State accumulation** | `state.py` → `Annotated[list, operator.add]` |

## Setup

```bash
# 1. Clone and enter project
cd multi_agent_pipeline

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
cp .env.example .env
# Edit .env and add your API keys:
#   ANTHROPIC_API_KEY  → https://console.anthropic.com
#   TAVILY_API_KEY     → https://tavily.com (1000 free searches/month)

# 5. Run!
python main.py "The future of agentic AI in enterprise"
```

## Usage

```bash
# Basic research
python main.py "Impact of AI on software engineering jobs"

# Watch agents work in real-time
python main.py "Quantum computing in 2026" --stream

# Enable checkpointing (resume interrupted runs)
python main.py "Climate tech investment trends" --checkpoint

# Interactive mode (keep entering topics)
python main.py --interactive

# Visualize the graph structure (needs graphviz)
python main.py --visualize
```

## Project Structure

```
multi_agent_pipeline/
├── main.py              # Entry point — CLI + pipeline runner
├── graph.py             # 🔑 LangGraph wiring — nodes, edges, routing
├── requirements.txt
├── .env.example
│
├── agents/
│   ├── planner.py       # Breaks topic → sub-questions (structured output)
│   ├── researcher.py    # ReAct agent with web search tool
│   ├── writer.py        # Synthesizes research → draft (handles revisions)
│   ├── critic.py        # Scores draft + controls routing (the loop!)
│   └── publisher.py     # Formats + saves final report
│
├── tools/
│   └── search.py        # Tavily web search tool (@tool decorator)
│
├── utils/
│   ├── state.py         # 🔑 Shared PipelineState (Pydantic model)
│   └── llm.py           # LLM factory (Claude / GPT-4o toggle)
│
└── outputs/             # Generated reports saved here (auto-created)
```

## Key LangGraph Concepts Explained

### 1. State — The Backbone
```python
# Every agent reads from and writes to ONE shared state object
# Partial updates: only return the keys you changed
def my_agent_node(state: PipelineState) -> dict:
    result = do_something(state.topic)
    return {"my_field": result}  # Only update this field
```

### 2. The Revision Loop
```python
# Conditional edges route based on function return value
graph.add_conditional_edges(
    "critic",
    should_revise,          # Returns "revise" or "publish"
    {"revise": "writer", "publish": "publisher"}
)
```

### 3. State Accumulation
```python
# Annotated[list, operator.add] = APPEND not REPLACE
research_results: Annotated[list[ResearchResult], operator.add]
# Each researcher call adds to the list, never overwrites it
```

### 4. Streaming
```python
# Watch each agent fire in real time
for event in pipeline.stream(state):
    for node_name, update in event.items():
        print(f"{node_name} updated: {list(update.keys())}")
```

## Extending This Project

Ideas to level up further:
- **Parallel research**: Use `Send()` API to run sub-questions concurrently
- **Human-in-the-loop**: Add `interrupt_before=["publisher"]` to approve before publishing
- **Persistent memory**: Swap `MemorySaver` for `SqliteSaver` for cross-session memory
- **Multi-format output**: Add a PDF/HTML publisher alongside markdown
- **Slack/email delivery**: Add a notification node after publisher
- **Vector storage**: Store all research in a vector DB for future retrieval
