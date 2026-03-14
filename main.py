"""
main.py — Pipeline entry point

Run:
  python main.py "The rise of agentic AI"
  python main.py "Future of remote work" --stream
  python main.py "Quantum computing" --checkpoint
  python main.py --visualize
"""

import sys
import io
import argparse
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv

load_dotenv()

# ── Force UTF-8 on Windows BEFORE importing rich or any agent ─────────────
# This must happen before ANY import that touches stdout/stderr.
# rich, colorama, and requests all capture the stream encoding at import time.
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer,
        encoding="utf-8",
        errors="replace",
        line_buffering=True,
    )
if hasattr(sys.stderr, "buffer"):
    sys.stderr = io.TextIOWrapper(
        sys.stderr.buffer,
        encoding="utf-8",
        errors="replace",
        line_buffering=True,
    )

# ── Now safe to import rich and agents ────────────────────────────────────
from rich.console import Console
from rich.panel import Panel

console = Console(highlight=False)


def run_pipeline(topic: str, stream: bool = False, checkpoint: bool = False):
    from graph import build_pipeline
    from utils.state import PipelineState

    console.print(Panel(
        f"[bold cyan]Multi-Agent Research Pipeline[/bold cyan]\n\n"
        f"[white]Topic:[/white] [yellow]{topic}[/yellow]\n"
        f"[white]Mode:[/white]  {'Streaming' if stream else 'Batch'}\n"
        f"[white]Started:[/white] {datetime.now().strftime('%H:%M:%S')}",
        border_style="cyan",
    ))

    pipeline      = build_pipeline(use_checkpointing=checkpoint)
    initial_state = PipelineState(topic=topic)
    config        = {"configurable": {"thread_id": f"research_{hash(topic)}"}} if checkpoint else {}
    start_time    = datetime.now()

    if stream:
        console.print("\n[dim]Streaming mode — watching agent events...[/dim]\n")
        final_state = None
        for event in pipeline.stream(initial_state.model_dump(), config=config):
            for node_name, state_update in event.items():
                if node_name == "__end__":
                    continue
                console.print(f"[dim]Event [{node_name}]: {list(state_update.keys())}[/dim]")
            final_state = event
    else:
        final_state = pipeline.invoke(initial_state.model_dump(), config=config)

    elapsed = (datetime.now() - start_time).seconds

    if isinstance(final_state, dict):
        output_path = final_state.get("output_path", "")
        published   = final_state.get("published", False)

        if published and output_path:
            console.print(f"\n[bold green]Complete in {elapsed}s[/bold green]")
            console.print(f"[cyan]Report: {output_path}[/cyan]")

            try:
                # ── KEY FIX: always read with explicit utf-8 ──────────────
                # Without encoding="utf-8", Python uses the Windows default
                # cp1252 which crashes on any char outside ASCII range.
                content = Path(output_path).read_text(encoding="utf-8")
                preview = "\n".join(content.split("\n")[:20])
                console.print(Panel(
                    preview + "\n...",
                    title="Report Preview",
                    border_style="dim",
                ))
            except Exception as e:
                safe_err = str(e).encode("ascii", errors="replace").decode("ascii")
                console.print(f"[yellow]Preview skipped: {safe_err}[/yellow]")
        else:
            console.print("[red]Pipeline finished but no output path found[/red]")

    return final_state


def main():
    parser = argparse.ArgumentParser(description="Multi-Agent Research Pipeline")
    parser.add_argument("topic",        nargs="?", help="Research topic")
    parser.add_argument("--stream",     action="store_true", help="Stream node events")
    parser.add_argument("--checkpoint", action="store_true", help="Enable checkpointing")
    parser.add_argument("--visualize",  action="store_true", help="Visualize graph and exit")
    parser.add_argument("--interactive",action="store_true", help="Interactive mode")

    args = parser.parse_args()

    if args.visualize:
        from graph import visualize_graph
        visualize_graph()
        return

    if args.interactive or not args.topic:
        console.print("[bold cyan]Multi-Agent Research Pipeline[/bold cyan]")
        console.print("[dim]Enter a topic to research. Type quit to exit.[/dim]\n")
        while True:
            topic = input("Research topic: ").strip()
            if topic.lower() in ("quit", "exit", "q"):
                break
            if topic:
                run_pipeline(topic, stream=args.stream, checkpoint=args.checkpoint)
                print("\n" + "-" * 60 + "\n")
    else:
        run_pipeline(args.topic, stream=args.stream, checkpoint=args.checkpoint)


if __name__ == "__main__":
    main()