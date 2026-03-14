"""MCP Notes Server - Exercise 2.

A simple MCP server that manages notes with tools, resources, and prompts.
Run with: python notes_server.py
Test with: npx @modelcontextprotocol/inspector python notes_server.py
"""
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("notes-server")

# In-memory storage
NOTES: dict[str, str] = {
    "welcome": "Welcome to the MCP Notes Server!",
    "mcp-overview": "MCP is an open standard for connecting AI to tools.",
}


# --- Tools (model-controlled actions) ---

@mcp.tool()
def add_note(title: str, content: str) -> str:
    """Save a new note with a title and content.

    Args:
        title: Short identifier for the note (used as key)
        content: The full text content of the note
    """
    NOTES[title] = content
    return f"Saved note: {title}"


@mcp.tool()
def search_notes(query: str) -> str:
    """Search notes by keyword. Returns matching note titles and snippets.

    Args:
        query: Search term to find in note titles or content
    """
    results = []
    for title, content in NOTES.items():
        if query.lower() in title.lower() or query.lower() in content.lower():
            snippet = content[:80] + "..." if len(content) > 80 else content
            results.append(f"[{title}] {snippet}")
    return "\n".join(results) if results else "No notes found matching query."


@mcp.tool()
def delete_note(title: str) -> str:
    """Delete a note by its title.

    Args:
        title: The title of the note to delete
    """
    if title in NOTES:
        del NOTES[title]
        return f"Deleted note: {title}"
    return f"Note not found: {title}"


# --- Resources (application-controlled data) ---

@mcp.resource("notes://list")
def list_notes() -> str:
    """Return a formatted list of all note titles."""
    if not NOTES:
        return "No notes stored."
    return "\n".join(f"- {title}" for title in sorted(NOTES))


@mcp.resource("notes://note/{title}")
def get_note(title: str) -> str:
    """Return the content of a specific note.

    Args:
        title: The title of the note to retrieve
    """
    return NOTES.get(title, f"Note not found: {title}")


# --- Prompts (user-controlled templates) ---

@mcp.prompt()
def summarize_notes(style: str = "brief") -> str:
    """Create a prompt to summarize all stored notes.

    Args:
        style: Summary style - 'brief' for bullet points, 'detailed' for paragraphs
    """
    notes_text = "\n\n".join(
        f"## {title}\n{content}" for title, content in NOTES.items()
    )
    return f"Summarize the following notes in a {style} format:\n\n{notes_text}"


if __name__ == "__main__":
    mcp.run()
