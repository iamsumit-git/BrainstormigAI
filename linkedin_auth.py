"""
linkedin_auth.py — One-time LinkedIn OAuth token generator

Run this ONCE to get your access token, then paste it in .env.
Token lasts 2 months. Re-run when it expires.

Usage:
    python linkedin_auth.py

Steps it automates:
  1. Opens LinkedIn OAuth URL in your browser
  2. You log in and approve access
  3. LinkedIn redirects to localhost with an auth code
  4. This script exchanges the code for an access token
  5. Prints the token — paste it into .env

BEFORE RUNNING:
  1. Go to https://www.linkedin.com/developers/apps/new
  2. Create an app (any name, e.g. "My Research Bot")
  3. Products tab → Request access for "Share on LinkedIn"
  4. Auth tab → Add redirect URL: http://localhost:8000/callback
  5. Copy Client ID + Client Secret into .env
  6. Run this script
"""

import os
import webbrowser
import requests
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs, urlencode
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()

# ── Config ─────────────────────────────────────────────────────────────────
CLIENT_ID     = os.getenv("LINKEDIN_CLIENT_ID")
CLIENT_SECRET = os.getenv("LINKEDIN_CLIENT_SECRET")
REDIRECT_URI  = "http://localhost:8000/callback"
SCOPES        = "openid profile w_member_social"  # Needed for posting

# Global to capture auth code from callback
auth_code_holder = {"code": None}


class CallbackHandler(BaseHTTPRequestHandler):
    """Tiny HTTP server that catches LinkedIn's OAuth redirect."""

    def do_GET(self):
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)

        if "code" in params:
            auth_code_holder["code"] = params["code"][0]
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"""
                <html><body style="font-family:sans-serif;text-align:center;padding:50px">
                <h2 style="color:green">&#10003; Authorization successful!</h2>
                <p>You can close this tab and return to the terminal.</p>
                </body></html>
            """)
        else:
            error = params.get("error_description", ["Unknown error"])[0]
            self.send_response(400)
            self.end_headers()
            self.wfile.write(f"<html><body>Error: {error}</body></html>".encode())

    def log_message(self, format, *args):
        pass  # Suppress server logs


def get_access_token():
    """Full OAuth 2.0 flow to get LinkedIn access token."""

    if not CLIENT_ID or not CLIENT_SECRET:
        console.print(Panel(
            "[red]Missing LinkedIn credentials in .env[/red]\n\n"
            "Add these to your .env file:\n"
            "  LINKEDIN_CLIENT_ID=your_client_id\n"
            "  LINKEDIN_CLIENT_SECRET=your_client_secret\n\n"
            "Get them from: [cyan]https://www.linkedin.com/developers/apps[/cyan]",
            title="Setup Required",
            border_style="red",
        ))
        return

    # Step 1: Build authorization URL
    auth_params = {
        "response_type": "code",
        "client_id": CLIENT_ID,
        "redirect_uri": REDIRECT_URI,
        "scope": SCOPES,
        "state": "random_csrf_state_123",
    }
    auth_url = f"https://www.linkedin.com/oauth/v2/authorization?{urlencode(auth_params)}"

    console.print(Panel(
        f"[bold cyan]LinkedIn OAuth Setup[/bold cyan]\n\n"
        f"Opening browser for authorization...\n"
        f"If browser doesn't open, visit:\n[cyan]{auth_url}[/cyan]",
        border_style="cyan",
    ))

    # Step 2: Open browser for user to authorize
    webbrowser.open(auth_url)

    # Step 3: Start local server to catch the redirect
    console.print("[dim]Waiting for LinkedIn callback on http://localhost:8000...[/dim]")
    server = HTTPServer(("localhost", 8000), CallbackHandler)
    server.handle_request()  # Handle exactly one request then stop

    if not auth_code_holder["code"]:
        console.print("[red]✗ No authorization code received[/red]")
        return

    console.print("[green]✓ Authorization code received![/green]")

    # Step 4: Exchange auth code for access token
    token_resp = requests.post(
        "https://www.linkedin.com/oauth/v2/accessToken",
        data={
            "grant_type": "authorization_code",
            "code": auth_code_holder["code"],
            "redirect_uri": REDIRECT_URI,
            "client_id": CLIENT_ID,
            "client_secret": CLIENT_SECRET,
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=15,
    )

    token_data = token_resp.json()

    if "access_token" not in token_data:
        console.print(f"[red]✗ Token exchange failed: {token_data}[/red]")
        return

    access_token = token_data["access_token"]
    expires_in = token_data.get("expires_in", 5184000)  # Default 60 days
    expires_days = expires_in // 86400

    console.print(Panel(
        f"[bold green]✅ Success! Access token generated.[/bold green]\n\n"
        f"[white]Expires in:[/white] [yellow]{expires_days} days[/yellow]\n\n"
        f"[white]Add this to your [cyan].env[/cyan] file:[/white]\n\n"
        f"[bold yellow]LINKEDIN_ACCESS_TOKEN={access_token}[/bold yellow]",
        title="Token Ready",
        border_style="green",
    ))

    # Optionally auto-write to .env
    _update_env_file(access_token)


def _update_env_file(token: str):
    """Auto-writes token to .env file."""
    env_path = ".env"

    try:
        if os.path.exists(env_path):
            content = open(env_path).read()

            if "LINKEDIN_ACCESS_TOKEN=" in content:
                # Replace existing token
                lines = content.splitlines()
                new_lines = [
                    f"LINKEDIN_ACCESS_TOKEN={token}" if l.startswith("LINKEDIN_ACCESS_TOKEN=") else l
                    for l in lines
                ]
                open(env_path, "w").write("\n".join(new_lines))
            else:
                # Append token
                with open(env_path, "a") as f:
                    f.write(f"\nLINKEDIN_ACCESS_TOKEN={token}\n")

            console.print(f"[green]✓ Token automatically saved to .env[/green]")
        else:
            console.print(f"[yellow]⚠ .env not found — manually add the token above[/yellow]")

    except Exception as e:
        console.print(f"[yellow]⚠ Could not auto-save token: {e}[/yellow]")
        console.print("[dim]Manually copy the token into your .env file[/dim]")


if __name__ == "__main__":
    get_access_token()
