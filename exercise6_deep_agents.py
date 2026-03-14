"""
Exercise 6 (Bonus): DeepAgents
================================
MCDA 5511 - MCP & Agent Skills

Objective: Explore how DeepAgents builds on LangGraph to handle complex,
multi-step tasks through planning, delegation, and context management.

DeepAgents wraps LangGraph's StateGraph with a middleware pipeline:
  - Planning:     write_todos breaks tasks into tracked steps
  - Filesystem:   Offloads content outside the context window
  - Subagents:    task tool spawns isolated child agents
  - Compression:  Auto-summarizes history when context grows

This script covers:
  - Creating a DeepAgent with product tools
  - Observing planning + tool-call behavior
  - Exercise 6 Your Turn: Connecting MCP notes server to DeepAgent
"""

import os
import asyncio

from dotenv import load_dotenv
from langchain_core.tools import tool
from deepagents import create_deep_agent

load_dotenv()

MODEL = os.getenv("MODEL", "google_genai:gemini-2.5-flash")


# ============================================================
# Tool Definitions (reused from Exercise 3)
# ============================================================

@tool
def get_product_info(product_id: str) -> str:
    """Look up product information by ID.

    Args:
        product_id: The product identifier (e.g., 'LAPTOP-001')
    """
    products = {
        "LAPTOP-001": {"name": "ProBook 15", "price": 999.99, "stock": 45},
        "LAPTOP-002": {"name": "UltraSlim 13", "price": 1299.99, "stock": 12},
        "MOUSE-001": {"name": "ErgoClick Pro", "price": 49.99, "stock": 200},
        "KB-001": {"name": "MechType 75", "price": 129.99, "stock": 78},
    }
    product = products.get(product_id)
    if product:
        return (
            f"Name: {product['name']}, Price: ${product['price']}, "
            f"Stock: {product['stock']} units"
        )
    return (
        f"Product {product_id} not found. "
        f"Available IDs: {', '.join(products)}"
    )


@tool
def calculate_discount(price: float, discount_percent: float) -> str:
    """Calculate the discounted price.

    Args:
        price: Original price in dollars
        discount_percent: Discount percentage (e.g., 15 for 15%)
    """
    discounted = price * (1 - discount_percent / 100)
    savings = price - discounted
    return (
        f"Original: ${price:.2f}, Discount: {discount_percent}%, "
        f"Final: ${discounted:.2f}, Savings: ${savings:.2f}"
    )


# ============================================================
# 6a. Create and Run a DeepAgent
# ============================================================

print("=" * 60)
print("Exercise 6: DeepAgents – Planning & Multi-step Execution")
print("=" * 60)

agent = create_deep_agent(
    model=MODEL,
    tools=[get_product_info, calculate_discount],
    system_prompt=(
        "You are a helpful shopping assistant. Use your tools to answer "
        "questions about products and pricing."
    ),
)

# Ask a complex multi-step question
result = agent.invoke({
    "messages": [{
        "role": "user",
        "content": (
            "Compare all available laptops. For each one, calculate the price "
            "with a 15% student discount. Then recommend the best value option "
            "and explain your reasoning."
        ),
    }]
})

# Print the agent's steps — look for write_todos and planning behavior
for msg in result["messages"]:
    role = msg.__class__.__name__
    if hasattr(msg, "tool_calls") and msg.tool_calls:
        for tc in msg.tool_calls:
            print(f"[{role}] Calling {tc['name']}({tc['args']})")
    elif hasattr(msg, "content") and msg.content:
        content = (
            msg.content if len(msg.content) < 300
            else msg.content[:300] + "..."
        )
        print(f"[{role}] {content}")


# ============================================================
# Exercise 6 - Your Turn (SOLUTION)
# ============================================================
# Task: Connect the MCP notes server to a DeepAgent and give it
# a complex task requiring both product tools and note-taking.

print("\n" + "=" * 60)
print("Exercise 6 - Your Turn: DeepAgent + MCP Notes Server")
print("=" * 60)


async def run_deep_agent_with_mcp() -> None:
    """Connect MCP notes server to DeepAgent for a multi-step task."""
    from langchain_mcp_adapters.client import MultiServerMCPClient

    async with MultiServerMCPClient({
        "notes": {
            "command": "python",
            "args": ["notes_server.py"],
            "transport": "stdio",
        }
    }) as client:
        mcp_tools = client.get_tools()
        print(f"MCP tools available: {[t.name for t in mcp_tools]}")

        # Combine product tools + MCP tools
        all_tools = [get_product_info, calculate_discount] + mcp_tools

        deep_agent = create_deep_agent(
            model=MODEL,
            tools=all_tools,
            system_prompt=(
                "You are a shopping assistant that can also take notes. "
                "Use product tools for pricing and the notes server for "
                "saving summaries."
            ),
        )

        result = await deep_agent.ainvoke({
            "messages": [{
                "role": "user",
                "content": (
                    "Create notes summarizing each product in our catalog "
                    "with their discounted prices (15% off), then write a "
                    "final recommendation note."
                ),
            }]
        })

        for msg in result["messages"]:
            role = msg.__class__.__name__
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    print(f"[{role}] Calling {tc['name']}({tc['args']})")
            elif hasattr(msg, "content") and msg.content:
                content = (
                    msg.content if len(msg.content) < 400
                    else msg.content[:400] + "..."
                )
                print(f"[{role}] {content}")


asyncio.run(run_deep_agent_with_mcp())
