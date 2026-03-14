"""
publisher.py — Publisher Agent

WINDOWS ENCODING FIX (root cause):
  rich's Console() captures the Windows cp1252 stream at import time.
  sys.stdout.reconfigure() after that point is too late.
  Solution: pass file=open(..., encoding='utf-8') directly to Console(),
  OR use Console(force_terminal=True) with explicit encoding.
  Simplest reliable fix: Console(stderr=False, force_terminal=True)
  and NEVER let exception strings near the requests stack.
"""

import os
import io
import sys
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

from utils.state import PipelineState
from utils.llm import get_llm

load_dotenv()

# ── UTF-8 safe console — created BEFORE any other output ──────────────────
# Writing to a StringIO buffer first then printing avoids Windows cp1252
# encoding entirely. For terminal output we use errors="replace" so no
# Unicode char can ever raise an exception.
_utf8_stdout = io.TextIOWrapper(
    sys.stdout.buffer,
    encoding="utf-8",
    errors="replace",
    line_buffering=True,
) if hasattr(sys.stdout, "buffer") else sys.stdout

console = Console(stderr=False, force_terminal=True, file=_utf8_stdout, highlight=False)


# ── Main node ──────────────────────────────────────────────────────────────

def publisher_node(state: PipelineState) -> dict:
    console.rule("[bold magenta]PUBLISHER AGENT")

    final_content = _build_final_document(state)
    output_path   = _save_to_file(state.topic, final_content)
    linkedin_post = _generate_linkedin_post(state)
    linkedin_url  = _post_to_linkedin(linkedin_post)

    total_sources = sum(len(r.sources) for r in state.research_results)
    final_score   = state.latest_feedback.score if state.latest_feedback else "N/A"

    status_line = (
        f"LinkedIn: {linkedin_url}" if linkedin_url
        else "LinkedIn: draft saved to outputs/"
    )

    console.print(Panel(
        f"[bold green]Pipeline Complete![/bold green]\n\n"
        f"Report : {output_path}\n"
        f"{status_line}\n\n"
        f"Sources: {total_sources}  |  "
        f"Revisions: {len(state.critic_feedback_history)}  |  "
        f"Score: {final_score}/10",
        title="Done",
        border_style="green",
    ))

    return {
        "final_content": final_content,
        "output_path":   str(output_path),
        "published":     True,
        "current_node":  "publisher",
    }


# ── LinkedIn post generator ────────────────────────────────────────────────

def _generate_linkedin_post(state: PipelineState) -> str:
    console.print("[dim]Generating LinkedIn post...[/dim]")

    llm = get_llm(temperature=0.8)

    prompt = f"""You are a LinkedIn content expert. Convert this research report into
a high-engagement LinkedIn post.

TOPIC: {state.topic}

FULL REPORT:
{state.draft[:3000]}

LINKEDIN POST RULES:
1. First line = HOOK (bold claim or surprising insight, max 12 words)
2. Blank line after hook
3. 2-3 sentence context paragraph
4. Blank line
5. "Here is what I found:" transition
6. Blank line
7. 4-5 numbered key insights (1-2 lines each)
8. Blank line
9. One-sentence takeaway
10. Blank line
11. Call to action: "What do you think? Drop a comment below"
12. Blank line
13. 4-6 relevant hashtags

STRICT RULES:
- Plain ASCII text only
- NO markdown symbols, NO bullet points, NO emojis, NO special chars
- NO Unicode characters of any kind
- 1200-1500 characters total
- Conversational first-person voice

Write the post now:"""

    response = llm.invoke(prompt)

    # Strip ALL non-ASCII bytes — guarantees no encoding crash downstream
    post = response.content.strip()
    post = post.encode("ascii", errors="ignore").decode("ascii")

    console.print(f"[green]Post generated ({len(post)} chars)[/green]")
    return post


# ── LinkedIn API ───────────────────────────────────────────────────────────

def _safe(text: str) -> str:
    """Strip non-ASCII from any string before printing or using in requests."""
    return str(text).encode("ascii", errors="replace").decode("ascii")


def _clean_token(raw: str) -> str:
    """Remove quotes, spaces, newlines that get copied in from .env."""
    return raw.strip().strip('"').strip("'").strip()


def _post_to_linkedin(post_text: str) -> str | None:
    access_token = _clean_token(os.getenv("LINKEDIN_ACCESS_TOKEN", ""))

    if not access_token:
        console.print("[yellow]LINKEDIN_ACCESS_TOKEN not set in .env[/yellow]")
        console.print("[dim]Run: python linkedin_auth.py[/dim]")
        _save_linkedin_post_draft(post_text)
        return None

    session = requests.Session()
    session.headers.update({
        "Authorization":             f"Bearer {access_token}",
        "Content-Type":              "application/json; charset=utf-8",
        "X-Restli-Protocol-Version": "2.0.0",
        "LinkedIn-Version":          "202304",
    })

    # ── Step 1: Get user URN ───────────────────────────────────────────────
    try:
        r = session.get("https://api.linkedin.com/v2/userinfo", timeout=10)
        r.encoding = "utf-8"
        r.raise_for_status()

        user_sub   = r.json().get("sub", "")
        author_urn = user_sub if user_sub.startswith("urn") else f"urn:li:person:{user_sub}"
        console.print(f"[green]LinkedIn identity confirmed[/green]")

    except requests.HTTPError as e:
        code = e.response.status_code if e.response is not None else "?"
        console.print(f"[red]Profile fetch failed HTTP {code}[/red]")
        if code == 401:
            console.print("[yellow]Token expired — re-run: python linkedin_auth.py[/yellow]")
        elif code == 403:
            console.print("[yellow]Missing permission — enable Share on LinkedIn in your app[/yellow]")
        _save_linkedin_post_draft(post_text)
        return None

    except Exception as e:
        # _safe() strips the Unicode box chars that cause the latin-1 crash
        console.print(f"[red]Profile fetch error: {_safe(e)}[/red]")
        _save_linkedin_post_draft(post_text)
        return None

    # ── Step 2: Post ───────────────────────────────────────────────────────
    payload = {
        "author": author_urn,
        "lifecycleState": "PUBLISHED",
        "specificContent": {
            "com.linkedin.ugc.ShareContent": {
                "shareCommentary":    {"text": post_text},
                "shareMediaCategory": "NONE",
            }
        },
        "visibility": {
            "com.linkedin.ugc.MemberNetworkVisibility": os.getenv(
                "LINKEDIN_VISIBILITY", "PUBLIC"
            )
        },
    }

    try:
        r = session.post(
            "https://api.linkedin.com/v2/ugcPosts",
            json=payload,
            timeout=15,
        )
        r.encoding = "utf-8"
        r.raise_for_status()

        post_id  = r.headers.get("x-restli-id", "")
        post_url = (
            f"https://www.linkedin.com/feed/update/{post_id}/"
            if post_id else "https://www.linkedin.com/feed/"
        )
        console.print("[bold green]Posted to LinkedIn successfully![/bold green]")
        console.print(f"[cyan]{post_url}[/cyan]")
        return post_url

    except requests.HTTPError as e:
        code = e.response.status_code if e.response is not None else "?"
        console.print(f"[red]Post failed HTTP {code}[/red]")
        try:
            body = _safe(r.text[:300])
            console.print(f"[dim]{body}[/dim]")
        except Exception:
            pass
        _save_linkedin_post_draft(post_text)
        return None

    except Exception as e:
        console.print(f"[red]Post error: {_safe(e)}[/red]")
        _save_linkedin_post_draft(post_text)
        return None


# ── Helpers ────────────────────────────────────────────────────────────────

def _save_linkedin_post_draft(post_text: str):
    output_dir = Path(os.getenv("OUTPUT_DIR", "./outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    draft_path = output_dir / f"linkedin_draft_{timestamp}.txt"
    draft_path.write_text(post_text, encoding="utf-8")
    console.print(f"[yellow]Draft saved: {draft_path}[/yellow]")
    console.print("[dim]Copy-paste to LinkedIn manually if needed[/dim]")


def _build_final_document(state: PipelineState) -> str:
    now         = datetime.now().strftime("%B %d, %Y at %H:%M")
    final_score = state.latest_feedback.score if state.latest_feedback else "N/A"

    seen, all_sources = set(), []
    for result in state.research_results:
        for source in result.sources:
            if source not in seen:
                seen.add(source)
                all_sources.append(source)

    sources_md = "\n## Sources\n\n" + "\n".join(f"- {url}" for url in all_sources[:15])
    meta_md    = (
        f"\n---\n\n## Pipeline Metadata\n\n"
        f"- **Generated:** {now}\n"
        f"- **Topic:** {state.topic}\n"
        f"- **Research questions:** {len(state.sub_questions)}\n"
        f"- **Revision loops:** {len(state.critic_feedback_history)}\n"
        f"- **Final quality score:** {final_score}/10\n"
    )
    return state.draft + "\n\n" + sources_md + meta_md


def _save_to_file(topic: str, content: str) -> Path:
    output_dir = Path(os.getenv("OUTPUT_DIR", "./outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_topic = "".join(c if c.isalnum() or c in " -_" else "" for c in topic)
    safe_topic = safe_topic.replace(" ", "_")[:50]
    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename   = output_dir / f"{safe_topic}_{timestamp}.md"
    filename.write_text(content, encoding="utf-8")  # Always explicit UTF-8
    console.print(f"[green]Report saved: {filename}[/green]")
    return filename