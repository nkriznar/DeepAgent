"""MCP Tasks Server - Exercise 5 (Your Turn).

A companion MCP server that manages tasks. Used alongside the notes server
to demonstrate multi-server MCP integration.

Run with: python tasks_server.py
Test with: npx @modelcontextprotocol/inspector python tasks_server.py
"""
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("tasks-server")

# In-memory storage
TASKS: dict[str, dict] = {
    "setup-env": {"description": "Set up development environment", "done": True},
    "read-docs": {"description": "Read MCP documentation", "done": False},
}


# --- Tools ---

@mcp.tool()
def add_task(task_id: str, description: str) -> str:
    """Create a new task.

    Args:
        task_id: Short identifier for the task (used as key)
        description: What the task involves
    """
    if task_id in TASKS:
        return f"Task '{task_id}' already exists."
    TASKS[task_id] = {"description": description, "done": False}
    return f"Created task: {task_id} — {description}"


@mcp.tool()
def list_tasks() -> str:
    """List all tasks with their status."""
    if not TASKS:
        return "No tasks."
    lines = []
    for tid, info in TASKS.items():
        status = "✅" if info["done"] else "⬜"
        lines.append(f"{status} [{tid}] {info['description']}")
    return "\n".join(lines)


@mcp.tool()
def complete_task(task_id: str) -> str:
    """Mark a task as complete.

    Args:
        task_id: The identifier of the task to complete
    """
    if task_id not in TASKS:
        return f"Task '{task_id}' not found."
    TASKS[task_id]["done"] = True
    return f"Task '{task_id}' marked as complete ✅"


# --- Resources ---

@mcp.resource("tasks://list")
def resource_list_tasks() -> str:
    """Return all tasks as a resource."""
    if not TASKS:
        return "No tasks."
    lines = []
    for tid, info in TASKS.items():
        status = "done" if info["done"] else "pending"
        lines.append(f"- {tid}: {info['description']} ({status})")
    return "\n".join(lines)


@mcp.resource("tasks://pending")
def resource_pending_tasks() -> str:
    """Return only pending (incomplete) tasks."""
    pending = {tid: info for tid, info in TASKS.items() if not info["done"]}
    if not pending:
        return "All tasks are complete!"
    lines = [f"- {tid}: {info['description']}" for tid, info in pending.items()]
    return "\n".join(lines)


if __name__ == "__main__":
    mcp.run()
