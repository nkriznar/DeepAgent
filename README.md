# 🤖 DeepAgent — MCP & Agent Skills Exercises

**MCDA 5511** | Current Practices in Computing and Data Science

Complete solutions to all 6 exercises from the MCP & Agent Skills hands-on lab. Each exercise progressively builds on the previous one, going from raw function calling to production-grade agent workflows with MCP integration.

---

## 📁 Repository Structure

```
DeepAgent/
├── README.md                       ← You are here
├── requirements.txt                ← Python dependencies
├── .env.example                    ← API key configuration template
├── exercise1_function_calling.py   ← Exercise 1: Function Calling Basics
├── notes_server.py                 ← Exercise 2: Base MCP Notes Server
├── notes_server_extended.py        ← Exercise 2 (Your Turn): Extended with tags
├── exercise3_react_agent.py        ← Exercise 3: LangChain ReAct Agent
├── exercise4_langgraph_workflow.py ← Exercise 4: LangGraph Stateful Workflow
├── exercise5_mcp_langgraph.py      ← Exercise 5: MCP + LangGraph Integration
├── tasks_server.py                 ← Exercise 5 (Your Turn): Tasks MCP Server
└── exercise6_deep_agents.py        ← Exercise 6: DeepAgents
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/nkriznar/DeepAgent.git
cd DeepAgent
pip install -r requirements.txt
```

### 2. Configure API Key

```bash
cp .env.example .env
# Edit .env and add your API key (Google Gemini is free and recommended)
```

### 3. Run an Exercise

```bash
python exercise1_function_calling.py
python exercise3_react_agent.py
# etc.
```

---

## 📝 Exercise Explanations

### Exercise 1: Function Calling Basics

**File:** `exercise1_function_calling.py`

**Concept:** LLMs don't execute tools — they output structured JSON that *your code* runs. The `@tool` decorator reads type hints and docstrings to auto-generate JSON schemas that the LLM uses to decide **when** and **how** to call functions.

**What the code does:**

| Section | Description |
|---------|-------------|
| **1a – Define Tools** | Creates `calculate` and `convert_temperature` tools with `@tool`. Inspects the auto-generated JSON schema to show how the LLM "sees" the tools. |
| **1b – Bind Tools** | Attaches tools to the LLM with `llm.bind_tools()`. When the user asks "What is 15% of 280?", the LLM returns a `tool_calls` list instead of a text answer. |
| **1c – Execute Loop** | Completes the full cycle: User → LLM → Tool Call → Execute → Result → LLM → Final Answer. Includes a `while` loop for chained calls (convert, then square). |
| **Your Turn** | Creates `lookup_country` with hardcoded data for 8 countries (population, area, capital, continent). Asks "What is the population density of Canada?" — forcing the LLM to call `lookup_country` for the data, then `calculate` to divide population by area. |

**Key takeaway:** The function calling loop is always the same three steps — *invoke → execute → return results*. The LLM decides which tools to call and with what arguments, but your code is responsible for actually running them.

---

### Exercise 2: Build an MCP Server

**Files:** `notes_server.py` (base), `notes_server_extended.py` (your turn)

**Concept:** MCP (Model Context Protocol) defines a universal interface with three primitives — **tools** (model-controlled actions), **resources** (application-controlled data), and **prompts** (user-controlled templates). One protocol lets any LLM talk to any service.

**What the code does:**

| Component | Type | Description |
|-----------|------|-------------|
| `add_note` | Tool | Stores a note in the in-memory `NOTES` dictionary |
| `search_notes` | Tool | Keyword search across titles and content |
| `delete_note` | Tool | Removes a note by title |
| `notes://list` | Resource | Returns all note titles (application-controlled) |
| `notes://note/{title}` | Resource | Returns content of a specific note |
| `summarize_notes` | Prompt | Generates a prompt template to summarize all notes |

**Your Turn additions (`notes_server_extended.py`):**

| Component | Type | Description |
|-----------|------|-------------|
| `tag_note` | Tool | Adds comma-separated tags to an existing note, stored in a separate `TAGS` dict |
| `search_by_tag` | Tool | Finds all notes with a specific tag |
| `notes://tags` | Resource | Lists all unique tags across all notes |

**How to test:**
```bash
npx @modelcontextprotocol/inspector python notes_server_extended.py
```
This opens a web-based inspector to interactively call tools, browse resources, and test prompts.

**Key takeaway:** MCP servers are simple — decorate functions with `@mcp.tool()`, `@mcp.resource()`, or `@mcp.prompt()`, and `FastMCP` handles the protocol. Any MCP-compatible client can now use your server.

---

### Exercise 3: LangChain ReAct Agent

**File:** `exercise3_react_agent.py`

**Concept:** A **ReAct agent** follows the loop: **Think → Act → Observe → Repeat**. Given a set of tools and a question, the agent reasons about which tool to call, executes it, observes the result, and decides whether to call more tools or give a final answer. `create_react_agent()` wraps this loop automatically.

**What the code does:**

| Section | Description |
|---------|-------------|
| **Tools** | Three tools: `get_product_info` (product lookup), `calculate_discount` (price math), `check_shipping` (shipping estimation) |
| **Agent Demo** | Asks: "Buy LAPTOP-001 with 20% discount, ship to Halifax (2.1 kg)?" The agent chains: product lookup → discount calc → shipping estimate → final summary. |
| **Your Turn** | Adds `check_inventory_across_stores` with stock levels across 3 store locations. Asks: "Which store has the most MOUSE-001? What would 50 units cost with 10% bulk discount + shipping to Toronto (5 kg)?" |

**Agent reasoning flow for the "Your Turn" query:**
1. `check_inventory_across_stores("MOUSE-001")` → Suburb Plaza has 80 units (most)
2. `get_product_info("MOUSE-001")` → $49.99 each
3. `calculate_discount(2499.50, 10)` → $2,249.55 after bulk discount
4. `check_shipping("Toronto", 5)` → $18.49 shipping
5. Final answer combining all results

**Key takeaway:** `create_react_agent()` handles the Think-Act-Observe loop for you. You just define tools and ask questions — the agent figures out the execution order.

---

### Exercise 4: LangGraph Stateful Workflow

**File:** `exercise4_langgraph_workflow.py`

**Concept:** LangGraph gives you **explicit control over the agent's flow** using a state machine (`StateGraph`). Unlike a simple ReAct loop, you define nodes, edges, and conditional routing. **Checkpointing** adds memory across turns.

**What the code does:**

| Component | Description |
|-----------|-------------|
| **`AgentState`** | TypedDict with `messages` using `operator.add` reducer — new messages get appended automatically |
| **`agent_node`** | Calls the LLM with the full message history |
| **`ToolNode`** | Built-in node that executes tool calls from the LLM response |
| **`should_continue`** | Conditional edge: if the LLM made tool calls → go to `tools` node, otherwise → `END` |
| **`MemorySaver`** | In-memory checkpointer that persists state across turns via `thread_id` |

**Graph structure:**
```
[agent] --tool_calls?--> [tools] --> [agent]
   |
   no tool calls
   |
   v
  [END]
```

**Multi-turn demo:**
- Turn 1: "What's the weather in Halifax?" → Agent calls `get_weather("halifax")` → "12°C, Foggy"
- Turn 2: "What about Toronto? Compare populations." → Agent remembers Halifax from turn 1 and calls both `get_weather("toronto")` and `get_population` for both cities.

**Your Turn additions:**

| Component | Description |
|-----------|-------------|
| `recommend_city` tool | Takes a preference (`warm`/`cool`/`sunny`) and returns the best-matching city |
| `recommendation_node` | A post-processing node that checks if 2+ cities were compared and automatically adds a suggestion |
| Extended routing | `agent → tools` (if tool calls) OR `agent → recommend → END` (if no tool calls) |

**Key takeaway:** LangGraph gives you a graph-based workflow where you control the flow explicitly. Checkpointing adds conversational memory, and conditional edges let you build complex routing logic.

---

### Exercise 5: MCP + LangGraph Integration

**Files:** `exercise5_mcp_langgraph.py`, `tasks_server.py`

**Concept:** MCP tools plug directly into LangGraph agents — no glue code needed. `MultiServerMCPClient` connects to one or more MCP servers and exposes their tools as standard LangChain tools.

**What the code does:**

| Section | Description |
|---------|-------------|
| **5a – Single Server** | Connects to `notes_server.py` via stdio transport, gets its tools, and creates a ReAct agent. Runs 3 queries: save a note, search, summarize. |
| **Your Turn** | Connects to BOTH `notes_server.py` and `tasks_server.py` simultaneously. Asks a cross-server query: "Create a task to review meeting notes, then search notes for meetings." |

**`tasks_server.py`** — The companion MCP server:

| Component | Type | Description |
|-----------|------|-------------|
| `add_task` | Tool | Creates a new task with an ID and description |
| `list_tasks` | Tool | Shows all tasks with ✅/⬜ status |
| `complete_task` | Tool | Marks a task as done |
| `tasks://list` | Resource | All tasks |
| `tasks://pending` | Resource | Only incomplete tasks |

**Key takeaway:** `MultiServerMCPClient` lets you mix and match any number of MCP servers. The agent doesn't know or care which server provides which tool — it just sees a flat list of available tools.

---

### Exercise 6: DeepAgents

**File:** `exercise6_deep_agents.py`

**Concept:** DeepAgents wraps LangGraph's `StateGraph` with a **middleware pipeline** that adds planning, filesystem access, subagent delegation, and context compression.

| Middleware | Purpose |
|------------|---------|
| **Planning** | `write_todos` breaks complex tasks into tracked steps |
| **Filesystem** | Offloads large content outside the context window |
| **Subagents** | `task` tool spawns isolated child agents for subtasks |
| **Compression** | Auto-summarizes message history when context grows |

**What the code does:**

| Section | Description |
|---------|-------------|
| **6a – DeepAgent Demo** | Creates a deep agent with product tools. Asks it to compare all laptops, calculate 15% discount on each, and recommend the best value. The agent creates a plan first (via `write_todos`), then executes step-by-step. |
| **Your Turn** | Connects the MCP notes server to a DeepAgent. Asks: "Create notes summarizing each product with discounted prices, then write a recommendation note." Combines product tools + MCP note-taking tools. |

**DeepAgent vs ReAct Agent (Exercise 3):**
- ReAct agent: Jumps straight into tool calls, one at a time
- DeepAgent: Creates a plan first, may spawn subagents for parallel work, and manages context window automatically

**Key takeaway:** DeepAgents add a "meta-layer" on top of LangGraph — planning turns shallow tool loops into structured, multi-step workflows. The output is still a standard `CompiledStateGraph`, so streaming, checkpointing, and human-in-the-loop all work unchanged.

---

## 📊 Summary Table

| Exercise | Key Concept | Key Takeaway |
|----------|-------------|--------------|
| **1. Function Calling** | `@tool` + `bind_tools()` + invoke loop | LLMs don't execute tools — they produce JSON that your code runs |
| **2. MCP Server** | Tools + Resources + Prompts | One protocol lets any model talk to any service |
| **3. ReAct Agent** | `create_react_agent()` | Think → Act → Observe → Repeat — with just an LLM and tools |
| **4. LangGraph** | `StateGraph` + conditional edges + checkpointing | Graphs give you explicit control flow, state, and memory |
| **5. MCP + LangGraph** | `MultiServerMCPClient` | MCP tools plug into any LangGraph agent — zero glue code |
| **6. DeepAgents** | `create_deep_agent()` | Planning + subagents + compression = deep workflows |

---

## 📚 Further Reading

- [MCP Specification](https://modelcontextprotocol.io/specification) — Protocol spec, quickstart guides, and server registry
- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/) — StateGraph, checkpointing, human-in-the-loop, deployment
- [DeepAgents](https://github.com/langchain-ai/deepagents) — Middleware pipeline for planning, delegation, and context management
- [Anthropic Agent Docs](https://docs.anthropic.com/en/docs/agents) — Agent design patterns and best practices
- [Anthropic Courses](https://github.com/anthropics/courses) — Free courses on MCP, tool use, and agents
- [MCP Server Registry](https://github.com/modelcontextprotocol/servers) — Community-maintained collection of MCP servers
