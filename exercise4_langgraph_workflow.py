"""
Exercise 4: LangGraph Workflow
================================
MCDA 5511 - MCP & Agent Skills

Objective: Build a stateful agent using LangGraph with conditional routing
and checkpointing.

This script covers:
  - Defining state schemas with reducers
  - Creating nodes and conditional edges
  - Adding memory with checkpointing
  - Multi-turn conversations
  - Exercise 4 Your Turn: recommend_city tool + recommendation node
"""

import os
import operator
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode

load_dotenv()

MODEL = os.getenv("MODEL", "google_genai:gemini-2.5-flash")


# ============================================================
# 1. Define State
# ============================================================
# Messages accumulate via operator.add reducer — each node
# returns {"messages": [new_msg]} and LangGraph appends them.

class AgentState(TypedDict):
    messages: Annotated[list, operator.add]


# ============================================================
# 2. Define Tools
# ============================================================

@tool
def get_weather(city: str) -> str:
    """Get current weather for a city.

    Args:
        city: City name to get weather for
    """
    weather_data = {
        "halifax": "12C, Foggy",
        "toronto": "18C, Sunny",
        "vancouver": "15C, Rainy",
        "montreal": "14C, Cloudy",
    }
    return weather_data.get(city.lower(), f"No data for {city}")


@tool
def get_population(city: str) -> str:
    """Get the population of a Canadian city.

    Args:
        city: City name to look up
    """
    populations = {
        "halifax": "450,000",
        "toronto": "2,930,000",
        "vancouver": "662,000",
        "montreal": "1,780,000",
    }
    return populations.get(city.lower(), f"No data for {city}")


agent_tools = [get_weather, get_population]


# ============================================================
# 3. Set Up LLM with Tools
# ============================================================

llm = init_chat_model(MODEL)
llm_with_tools = llm.bind_tools(agent_tools)


# ============================================================
# 4. Define Nodes
# ============================================================

def agent_node(state: AgentState) -> dict:
    """Call the LLM with the current message history."""
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


# ============================================================
# 5. Define Routing
# ============================================================

def should_continue(state: AgentState) -> str:
    """Route to tools if the LLM made tool calls, otherwise end."""
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return "end"


# ============================================================
# 6. Build the Graph
# ============================================================

workflow = StateGraph(AgentState)
workflow.add_node("agent", agent_node)
workflow.add_node("tools", ToolNode(agent_tools))
workflow.set_entry_point("agent")
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {"tools": "tools", "end": END},
)
workflow.add_edge("tools", "agent")

# ============================================================
# 7. Compile with Checkpointing
# ============================================================

memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

print("=" * 60)
print("Exercise 4: LangGraph Workflow – Multi-turn with Memory")
print("=" * 60)

# Test multi-turn conversation with memory
config = {"configurable": {"thread_id": "demo-session"}}

# Turn 1
result = app.invoke(
    {"messages": [HumanMessage(content="What's the weather in Halifax?")]},
    config,
)
print("Turn 1:", result["messages"][-1].content)
print()

# Turn 2 – The agent remembers the previous conversation
result = app.invoke(
    {"messages": [HumanMessage(
        content="What about Toronto? And compare the populations of both cities."
    )]},
    config,
)
print("Turn 2:", result["messages"][-1].content)


# ============================================================
# Exercise 4 - Your Turn (SOLUTION)
# ============================================================
# Task: Add a recommend_city tool and a recommendation node
# that automatically suggests the best city after comparing.

print("\n" + "=" * 60)
print("Exercise 4 - Your Turn: City Recommendation Workflow")
print("=" * 60)


# ── New tool ────────────────────────────────────────────────

@tool
def recommend_city(preference: str) -> str:
    """Recommend the best Canadian city based on a weather preference.

    Args:
        preference: What the user prefers — 'warm', 'cool', or 'sunny'
    """
    city_traits = {
        "halifax": {"temp": 12, "condition": "Foggy"},
        "toronto": {"temp": 18, "condition": "Sunny"},
        "vancouver": {"temp": 15, "condition": "Rainy"},
        "montreal": {"temp": 14, "condition": "Cloudy"},
    }

    pref = preference.lower()
    if pref == "warm":
        best = max(city_traits, key=lambda c: city_traits[c]["temp"])
    elif pref == "cool":
        best = min(city_traits, key=lambda c: city_traits[c]["temp"])
    elif pref == "sunny":
        best = next(
            (c for c, t in city_traits.items() if t["condition"] == "Sunny"),
            "toronto",
        )
    else:
        return f"Unknown preference '{preference}'. Try 'warm', 'cool', or 'sunny'."

    info = city_traits[best]
    return (
        f"Recommended city for '{preference}': {best.title()} "
        f"({info['temp']}°C, {info['condition']})"
    )


# ── Extended tool list ──────────────────────────────────────

extended_tools = [get_weather, get_population, recommend_city]
llm_with_ext = llm.bind_tools(extended_tools)


# ── Nodes ───────────────────────────────────────────────────

def ext_agent_node(state: AgentState) -> dict:
    """Call the LLM with extended tools."""
    response = llm_with_ext.invoke(state["messages"])
    return {"messages": [response]}


def recommendation_node(state: AgentState) -> dict:
    """Check if the conversation involved comparing cities and
    automatically suggest the best one."""
    # Gather conversation text  
    full_text = " ".join(
        m.content for m in state["messages"]
        if hasattr(m, "content") and isinstance(m.content, str)
    ).lower()

    # Heuristic: if the conversation mentions 2+ cities, suggest a recommendation
    cities_mentioned = [
        c for c in ["halifax", "toronto", "vancouver", "montreal"]
        if c in full_text
    ]

    if len(cities_mentioned) >= 2:
        suggestion = (
            f"💡 You compared {len(cities_mentioned)} cities "
            f"({', '.join(c.title() for c in cities_mentioned)}). "
            f"Based on the data, Toronto is the warmest and sunniest — "
            f"great if you prefer warm, sunny weather!"
        )
    else:
        suggestion = ""

    if suggestion:
        return {"messages": [SystemMessage(content=suggestion)]}
    return {"messages": []}


# ── Routing ─────────────────────────────────────────────────

def ext_should_continue(state: AgentState) -> str:
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "recommend"


def after_recommend(state: AgentState) -> str:
    """Always end after the recommendation node."""
    return "end"


# ── Build Extended Graph ────────────────────────────────────

ext_workflow = StateGraph(AgentState)
ext_workflow.add_node("agent", ext_agent_node)
ext_workflow.add_node("tools", ToolNode(extended_tools))
ext_workflow.add_node("recommend", recommendation_node)
ext_workflow.set_entry_point("agent")

ext_workflow.add_conditional_edges(
    "agent",
    ext_should_continue,
    {"tools": "tools", "recommend": "recommend"},
)
ext_workflow.add_edge("tools", "agent")
ext_workflow.add_edge("recommend", END)

memory2 = MemorySaver()
ext_app = ext_workflow.compile(checkpointer=memory2)

print("Extended graph compiled!\n")

# ── Test ────────────────────────────────────────────────────

config2 = {"configurable": {"thread_id": "recommend-session"}}

result = ext_app.invoke(
    {"messages": [HumanMessage(
        content=(
            "Compare the weather and populations of Halifax and Toronto. "
            "Which city do you recommend for someone who likes warm weather?"
        )
    )]},
    config2,
)

for msg in result["messages"]:
    role = msg.__class__.__name__
    if hasattr(msg, "content") and msg.content:
        content = (
            msg.content if len(msg.content) < 400
            else msg.content[:400] + "..."
        )
        print(f"[{role}] {content}")
