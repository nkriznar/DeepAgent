"""
Exercise 2: Build an MCP Server (Extended with Tags)
=====================================================
MCDA 5511 - MCP & Agent Skills

Objective: Create a fully functional MCP server using FastMCP, then test it
with the MCP Inspector.

This file contains the EXTENDED notes server that adds:
  - tag_note tool: adds tags to notes
  - search_by_tag tool: finds notes by tag
  - notes://tags resource: lists all unique tags

Run with:    python notes_server_extended.py
Test with:   npx @modelcontextprotocol/inspector python notes_server_extended.py
"""
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("notes-server-extended")

# In-memory storage
NOTES: dict[str, str] = {
    "welcome": "Welcome to the MCP Notes Server!",
    "mcp-overview": "MCP is an open standard for connecting AI to tools.",
}

# Tags storage – maps note title -> list of tags
TAGS: dict[str, list[str]] = {}


# ── Original Tools ──────────────────────────────────────────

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
        # Also clean up any tags associated with the deleted note
        TAGS.pop(title, None)
        return f"Deleted note: {title}"
    return f"Note not found: {title}"


# ── NEW: Tagging Tools (Exercise 2 – Your Turn) ────────────

@mcp.tool()
def tag_note(title: str, tags: str) -> str:
    """Add one or more tags to an existing note.

    Args:
        title: The title of the note to tag
        tags: Comma-separated list of tags (e.g., 'important,mcp,review')
    """
    if title not in NOTES:
        return f"Note not found: {title}"

    new_tags = [t.strip().lower() for t in tags.split(",") if t.strip()]
    if not new_tags:
        return "No valid tags provided."

    existing = TAGS.setdefault(title, [])
    added = []
    for tag in new_tags:
        if tag not in existing:
            existing.append(tag)
            added.append(tag)

    if added:
        return f"Added tags {added} to note '{title}'. All tags: {existing}"
    return f"Tags already exist on note '{title}'. Current tags: {existing}"


@mcp.tool()
def search_by_tag(tag: str) -> str:
    """Find all notes that have a specific tag.

    Args:
        tag: The tag to search for (case-insensitive)
    """
    tag_lower = tag.strip().lower()
    results = []
    for title, tag_list in TAGS.items():
        if tag_lower in tag_list:
            snippet = NOTES.get(title, "")[:80]
            results.append(f"[{title}] tags={tag_list} | {snippet}")
    if results:
        return "\n".join(results)
    return f"No notes found with tag '{tag}'."


# ── Original Resources ─────────────────────────────────────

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


# ── NEW: Tags Resource (Exercise 2 – Your Turn) ────────────

@mcp.resource("notes://tags")
def list_all_tags() -> str:
    """Return a list of all unique tags across all notes."""
    all_tags: set[str] = set()
    for tag_list in TAGS.values():
        all_tags.update(tag_list)
    if not all_tags:
        return "No tags exist yet."
    return "\n".join(f"- {tag}" for tag in sorted(all_tags))


# ── Prompts ─────────────────────────────────────────────────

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
