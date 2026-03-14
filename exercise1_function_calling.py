"""
Exercise 1: Function Calling Basics
====================================
MCDA 5511 - MCP & Agent Skills

Objective: Understand how LLMs use tool schemas to decide when and how to call functions.

This script covers:
  1a. Defining tools with @tool decorator
  1b. Binding tools to an LLM
  1c. Executing tool calls and completing the loop
  1-YourTurn: Custom lookup_country tool + multi-tool query
"""

import os
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from langchain.chat_models import init_chat_model

load_dotenv()

# ── Configure your model (change to match your provider) ──
MODEL = os.getenv("MODEL", "google_genai:gemini-2.5-flash")


# ============================================================
# 1a. Define Tools
# ============================================================
# The @tool decorator reads the function signature (type hints)
# and the docstring to auto-generate the JSON schema that the
# LLM uses to decide WHEN and HOW to call the function.

@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression and return the result.

    Args:
        expression: A valid Python math expression (e.g., '2 + 3 * 4')
    """
    # WARNING: eval() is unsafe with untrusted input.
    # This is for educational purposes only.
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Error: {e}"


@tool
def convert_temperature(value: float, from_unit: str, to_unit: str) -> str:
    """Convert a temperature between Celsius and Fahrenheit.

    Args:
        value: The temperature value to convert
        from_unit: Source unit ('celsius' or 'fahrenheit')
        to_unit: Target unit ('celsius' or 'fahrenheit')
    """
    if from_unit == "celsius" and to_unit == "fahrenheit":
        result = value * 9 / 5 + 32
    elif from_unit == "fahrenheit" and to_unit == "celsius":
        result = (value - 32) * 5 / 9
    else:
        return f"Cannot convert from {from_unit} to {to_unit}"
    return f"{value}{from_unit[0].upper()} = {result:.1f}{to_unit[0].upper()}"


tools = [calculate, convert_temperature]

# Inspect the auto-generated schema
print("=" * 60)
print("1a. Tool Schema Inspection")
print("=" * 60)
for t in tools:
    print(f"Tool: {t.name}")
    print(f"  Description: {t.description}")
    print(f"  Schema: {t.args_schema.model_json_schema()}")
    print()


# ============================================================
# 1b. Bind Tools to LLM
# ============================================================
# When you bind tools to an LLM, the model can decide to call
# them based on the user's request. The LLM returns a
# `tool_calls` list instead of (or along with) text content.

print("=" * 60)
print("1b. Binding Tools and Getting a Tool Call")
print("=" * 60)

llm = init_chat_model(MODEL)
llm_with_tools = llm.bind_tools(tools)

# Ask something that requires a tool
response = llm_with_tools.invoke([
    HumanMessage(content="What is 15% of 280?")
])

print("Content:", response.content)
print("Tool calls:", response.tool_calls)


# ============================================================
# 1c. Execute Tool Calls and Return Results
# ============================================================
# This demonstrates the complete function calling loop:
#   User → LLM → Tool Call → Execute → Result → LLM → Answer

print("\n" + "=" * 60)
print("1c. Complete Function Calling Loop")
print("=" * 60)

# Build the full conversation
messages = [HumanMessage(content="Convert 100 Fahrenheit to Celsius, then square the result")]

# Step 1: LLM decides which tool to call first
response = llm_with_tools.invoke(messages)
messages.append(response)
print(f"Step 1 - LLM wants to call: {[tc['name'] for tc in response.tool_calls]}")

# Step 2: Execute each tool call and append results
tool_map = {t.name: t for t in tools}

for tc in response.tool_calls:
    tool_result = tool_map[tc["name"]].invoke(tc["args"])
    print(f"  Tool '{tc['name']}' returned: {tool_result}")
    messages.append(ToolMessage(content=tool_result, tool_call_id=tc["id"]))

# Step 3: LLM processes results (may call more tools or give final answer)
response = llm_with_tools.invoke(messages)
messages.append(response)

# Continue loop if more tool calls
while response.tool_calls:
    for tc in response.tool_calls:
        tool_result = tool_map[tc["name"]].invoke(tc["args"])
        print(f"  Tool '{tc['name']}' returned: {tool_result}")
        messages.append(ToolMessage(content=tool_result, tool_call_id=tc["id"]))
    response = llm_with_tools.invoke(messages)
    messages.append(response)

print(f"\nFinal answer: {response.content}")


# ============================================================
# Exercise 1 - Your Turn (SOLUTION)
# ============================================================
# Task: Create a `lookup_country` tool with hardcoded data for
# 5-10 countries. Then ask the LLM a question that requires
# BOTH `lookup_country` and `calculate` (e.g., population density).

print("\n" + "=" * 60)
print("Exercise 1 - Your Turn: lookup_country + calculate")
print("=" * 60)


@tool
def lookup_country(country: str) -> str:
    """Look up basic facts about a country including population and area.

    Args:
        country: The name of the country to look up (case-insensitive)
    """
    countries = {
        "canada": {
            "name": "Canada",
            "population": 38_000_000,
            "area_km2": 9_984_670,
            "capital": "Ottawa",
            "continent": "North America",
        },
        "brazil": {
            "name": "Brazil",
            "population": 214_000_000,
            "area_km2": 8_515_767,
            "capital": "Brasília",
            "continent": "South America",
        },
        "japan": {
            "name": "Japan",
            "population": 125_000_000,
            "area_km2": 377_975,
            "capital": "Tokyo",
            "continent": "Asia",
        },
        "germany": {
            "name": "Germany",
            "population": 83_000_000,
            "area_km2": 357_022,
            "capital": "Berlin",
            "continent": "Europe",
        },
        "australia": {
            "name": "Australia",
            "population": 26_000_000,
            "area_km2": 7_692_024,
            "capital": "Canberra",
            "continent": "Oceania",
        },
        "india": {
            "name": "India",
            "population": 1_420_000_000,
            "area_km2": 3_287_263,
            "capital": "New Delhi",
            "continent": "Asia",
        },
        "france": {
            "name": "France",
            "population": 68_000_000,
            "area_km2": 643_801,
            "capital": "Paris",
            "continent": "Europe",
        },
        "nigeria": {
            "name": "Nigeria",
            "population": 220_000_000,
            "area_km2": 923_768,
            "capital": "Abuja",
            "continent": "Africa",
        },
    }
    data = countries.get(country.lower())
    if data:
        return (
            f"Country: {data['name']}, "
            f"Population: {data['population']:,}, "
            f"Area: {data['area_km2']:,} km², "
            f"Capital: {data['capital']}, "
            f"Continent: {data['continent']}"
        )
    available = ", ".join(c.title() for c in countries)
    return f"Country '{country}' not found. Available: {available}"


# Rebuild tool list with the new tool
all_tools = [calculate, convert_temperature, lookup_country]
tool_map = {t.name: t for t in all_tools}
llm_with_all_tools = llm.bind_tools(all_tools)

# Ask a question requiring BOTH lookup_country AND calculate
query = "What is the population density of Canada (people per km²)?"
print(f"Query: {query}\n")

messages = [HumanMessage(content=query)]

# Run the tool-calling loop until the LLM gives a final text answer
response = llm_with_all_tools.invoke(messages)
messages.append(response)

while response.tool_calls:
    for tc in response.tool_calls:
        result = tool_map[tc["name"]].invoke(tc["args"])
        print(f"  → Tool '{tc['name']}' called with {tc['args']}")
        print(f"    Returned: {result}")
        messages.append(ToolMessage(content=result, tool_call_id=tc["id"]))
    response = llm_with_all_tools.invoke(messages)
    messages.append(response)

print(f"\nFinal answer: {response.content}")
