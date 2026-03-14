"""
Exercise 5 (Bonus): MCP + LangGraph Integration
=================================================
MCDA 5511 - MCP & Agent Skills

Objective: Connect an MCP server as a tool provider for a LangGraph agent.

This script covers:
  - Starting the notes MCP server from Exercise 2 as a subprocess
  - Connecting via langchain-mcp-adapters
  - Building a LangGraph ReAct agent that uses MCP tools
  - Multi-turn conversation with the agent
  - Exercise 5 Your Turn: Two MCP servers (notes + tasks) working together
"""

import os
import asyncio

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent

load_dotenv()

MODEL = os.getenv("MODEL", "google_genai:gemini-2.5-flash")


# ============================================================
# 5a. Connect to the Notes MCP Server
# ============================================================

async def run_mcp_agent() -> None:
    """Run a LangGraph agent connected to the MCP notes server."""
    # 1. Connect to the MCP server (starts it as a subprocess)
    async with MultiServerMCPClient({
        "notes": {
            "command": "python",
            "args": ["notes_server.py"],
            "transport": "stdio",
        }
    }) as client:
        # 2. Get tools provided by the MCP server
        tools = client.get_tools()
        print(f"Available MCP tools: {[t.name for t in tools]}")

        # 3. Create a LangGraph ReAct agent with MCP tools
        llm = init_chat_model(MODEL)
        agent = create_react_agent(llm, tools)

        # 4. Multi-turn conversation
        queries = [
            "Save a note titled 'meeting-notes' about our discussion on MCP integration",
            "Search for any notes about MCP",
            "Summarize all the notes we have",
        ]

        for query in queries:
            print(f"\n{'='*60}")
            print(f"User: {query}")
            result = await agent.ainvoke({
                "messages": [{"role": "user", "content": query}]
            })
            print(f"Agent: {result['messages'][-1].content}")


print("=" * 60)
print("Exercise 5: MCP + LangGraph Integration")
print("=" * 60)

asyncio.run(run_mcp_agent())


# ============================================================
# Exercise 5 - Your Turn (SOLUTION)
# ============================================================
# Task: Create a second MCP server ("tasks"), connect BOTH
# servers to a single agent via MultiServerMCPClient, and ask
# a question that uses tools from both servers.

print("\n" + "=" * 60)
print("Exercise 5 - Your Turn: Dual MCP Servers (Notes + Tasks)")
print("=" * 60)


async def run_dual_mcp_agent() -> None:
    """Run an agent connected to both the notes and tasks MCP servers."""
    async with MultiServerMCPClient({
        "notes": {
            "command": "python",
            "args": ["notes_server.py"],
            "transport": "stdio",
        },
        "tasks": {
            "command": "python",
            "args": ["tasks_server.py"],
            "transport": "stdio",
        },
    }) as client:
        tools = client.get_tools()
        print(f"Available tools from both servers: {[t.name for t in tools]}")

        llm = init_chat_model(MODEL)
        agent = create_react_agent(llm, tools)

        # Cross-server query
        query = (
            "Create a task to review the meeting notes, then search "
            "my notes for anything about meetings."
        )
        print(f"\nUser: {query}")
        result = await agent.ainvoke({
            "messages": [{"role": "user", "content": query}]
        })
        print(f"Agent: {result['messages'][-1].content}")


asyncio.run(run_dual_mcp_agent())
