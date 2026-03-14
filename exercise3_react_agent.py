"""
Exercise 3: LangChain ReAct Agent
===================================
MCDA 5511 - MCP & Agent Skills

Objective: Create a ReAct agent that uses custom tools to answer multi-step
questions.

This script covers:
  - Defining product/discount/shipping tools
  - Creating a ReAct agent with LangGraph
  - Observing multi-step reasoning
  - Exercise 3 Your Turn: check_inventory_across_stores tool
"""

import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

load_dotenv()

MODEL = os.getenv("MODEL", "google_genai:gemini-2.5-flash")


# ============================================================
# Tool Definitions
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


@tool
def check_shipping(destination: str, weight_kg: float) -> str:
    """Estimate shipping cost and delivery time.

    Args:
        destination: Destination city or country
        weight_kg: Package weight in kilograms
    """
    base_cost = 5.99
    per_kg = 2.50
    cost = base_cost + (weight_kg * per_kg)
    days = 5 if "canada" in destination.lower() else 10
    return (
        f"Shipping to {destination}: ${cost:.2f}, "
        f"Estimated delivery: {days} business days"
    )


# ============================================================
# 3a. Create and Run the Agent
# ============================================================

print("=" * 60)
print("Exercise 3: ReAct Agent – Multi-step Product Query")
print("=" * 60)

llm = init_chat_model(MODEL)
agent_tools = [get_product_info, calculate_discount, check_shipping]
agent = create_react_agent(llm, agent_tools)

# Test with a multi-step question
result = agent.invoke({
    "messages": [{
        "role": "user",
        "content": (
            "I want to buy LAPTOP-001 with a 20% student discount. "
            "How much would it cost including shipping to Halifax, Canada? "
            "The laptop weighs 2.1 kg."
        )
    }]
})

# Print the agent's reasoning steps
for msg in result["messages"]:
    role = msg.__class__.__name__
    if hasattr(msg, "tool_calls") and msg.tool_calls:
        for tc in msg.tool_calls:
            print(f"[{role}] Calling {tc['name']}({tc['args']})")
    elif hasattr(msg, "content") and msg.content:
        content = (
            msg.content if len(msg.content) < 200
            else msg.content[:200] + "..."
        )
        print(f"[{role}] {content}")


# ============================================================
# Exercise 3 - Your Turn (SOLUTION)
# ============================================================
# Task: Add a check_inventory_across_stores tool, then ask the
# agent a complex multi-step question involving inventory,
# pricing, discount, and shipping.

print("\n" + "=" * 60)
print("Exercise 3 - Your Turn: Inventory Across Stores")
print("=" * 60)


@tool
def check_inventory_across_stores(product_id: str) -> str:
    """Check stock levels of a product across three store locations.

    Args:
        product_id: The product identifier (e.g., 'MOUSE-001')
    """
    inventory = {
        "LAPTOP-001": {"Downtown": 15, "Airport Mall": 8, "Suburb Plaza": 22},
        "LAPTOP-002": {"Downtown": 3, "Airport Mall": 5, "Suburb Plaza": 4},
        "MOUSE-001": {"Downtown": 75, "Airport Mall": 45, "Suburb Plaza": 80},
        "KB-001": {"Downtown": 30, "Airport Mall": 20, "Suburb Plaza": 28},
    }
    stores = inventory.get(product_id)
    if stores:
        lines = [f"  {store}: {qty} units" for store, qty in stores.items()]
        return f"Inventory for {product_id}:\n" + "\n".join(lines)
    return f"Product {product_id} not in inventory system."


# Rebuild agent with the new tool
all_tools = [
    get_product_info,
    calculate_discount,
    check_shipping,
    check_inventory_across_stores,
]
agent = create_react_agent(llm, all_tools)

# Complex query requiring multiple tools
result = agent.invoke({
    "messages": [{
        "role": "user",
        "content": (
            "Which store has the most MOUSE-001 in stock, and what would "
            "50 units cost with a 10% bulk discount including shipping to "
            "Toronto (total weight 5 kg)?"
        )
    }]
})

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
