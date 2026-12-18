# LangChain Crash Course in Python: My Server Manager

This is the Python version of the video *"LangChain Crash Course: Build a Generative UI AI Agent with MCP"* (Learn with Sumit). It follows the same story and the same 7 topics. All Hostinger parts are removed and replaced with things you can run for free on your own computer.

**What you build:** an empty page with a chat box. You type *"What needs my attention?"* and the AI reads real data about your machine (CPU, memory, disks, processes, network), then builds a dashboard of cards and charts. You can say *"move the chart to the top"* or *"remove the processes table"*, and the dashboard is still there after a restart.

**The 7 topics** (the video's roadmap): ① LangChain & model → ② Tool calling → ③ Agent → ④ Streaming → ⑤ MCP → ⑥ Guardrails → ⑦ Generative UI (+ editing & saving the canvas)

> If you get stuck, compare with the finished, tested code in `solution/`.

---

## What changed from the video (JS → Python, Hostinger → free)

| In the video (JS) | Here (Python) |
|---|---|
| Hostinger **AI Router** (one key, many models) | Your own provider key (Anthropic, OpenAI…) via `init_chat_model`, or **OpenRouter** for one-key-many-models, or **Ollama** for free local models |
| `new ChatOpenAI({...})` | `init_chat_model("provider:model")` |
| `tool(fn, { name, description, schema: z.object(...) })` + **zod** | `@tool` decorator + type hints / **pydantic** |
| `createAgent` | `create_agent` (from `langchain.agents`) |
| `for await (const [chunk] of agent.stream(...))` | `async for chunk, meta in agent.astream(..., stream_mode="messages")` |
| **Hostinger MCP** server (`hostinger-api-mcp`) | **Our own tiny MCP server** (`sysinfo_server.py`) that reports real data about *your* computer, and also has some "dangerous" tools so the guardrails lesson still makes sense |
| Express server + prebuilt React client | **Streamlit** app (pure Python, no JS) |
| Hostinger Web App deploy + password lock | Skipped. We run locally and bind to `127.0.0.1` (see the end) |

---

## 0. Project setup

```bash
mkdir my-server-manager && cd my-server-manager
uv venv && source .venv/bin/activate          # or: python -m venv .venv
uv pip install langchain langchain-anthropic langchain-openai \
    langchain-mcp-adapters mcp psutil streamlit python-dotenv
mkdir src && touch src/__init__.py
```

Versions this guide was tested with: `langchain 1.7`, `langchain-mcp-adapters 0.3`, `mcp 1.30`, `streamlit 1.68`.

**Secrets go in `.env`, never in code** (same rule as the video):

```bash
# .env
ANTHROPIC_API_KEY=sk-ant-...
MODEL_NAME=anthropic:claude-haiku-5-5
```

```bash
# .gitignore   ← create this BEFORE your first commit
.venv/
__pycache__/
.env
canvas.json
```

Final layout (you will create these files one lesson at a time):

```
my-server-manager/
├── .env  .gitignore
├── playground.py          # terminal experiments (like playground.js)
├── app.py                 # Streamlit UI (replaces the React client + Express routes)
└── src/
    ├── model.py           # lesson 1
    ├── tools.py           # lesson 2, rewritten in lesson 6
    ├── agent.py           # lesson 3
    ├── sysinfo_server.py  # lesson 5: our MCP server
    ├── mcp_client.py      # lesson 5
    ├── views.py           # lesson 6
    └── canvas.py          # lesson 7–8
```

---

## Lesson 1: LangChain & the model (the "brain")

**Idea:** LangChain is not an AI. It is a toolbox that lets a model (the brain) *do* things. The model is a brain with no hands.

`src/model.py`, kept in its own file because the whole app uses the same model:

```python
import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME", "anthropic:claude-haiku-5-5")
model = init_chat_model(MODEL_NAME, temperature=0)
```

`playground.py`:

```python
from src.model import model

reply = model.invoke("What is a VPS? In one short sentence.")
print(reply.text)
```

```bash
python playground.py
```

- `invoke` = send a message and **wait for the full answer**. (In JS you needed `await`. Python's `invoke` is synchronous; `ainvoke` is the async version.)
- What you sent is a **message**, and the reply (`AIMessage`) is also a message. A conversation is just **a list of messages**.

**Switch the brain without changing code:** change `MODEL_NAME` in `.env` to another provider, e.g. `openai:<model-name>` (and add `OPENAI_API_KEY`). The rest of the code stays the same. That is LangChain's first superpower.

<details><summary>Want "one key, many models" like the Hostinger AI Router? Use OpenRouter</summary>

OpenRouter speaks the OpenAI API, the same reason the video used the OpenAI package with the Hostinger router:

```python
model = init_chat_model(
    "openai:anthropic/claude-haiku-5-5",           # check openrouter.ai/models for exact names
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)
```
In Python, `base_url` is a plain keyword argument. In JS it had to go inside `configuration: {}`, the "Incorrect API key" trap mentioned in the video.

Free and local: `uv pip install langchain-ollama`, run `ollama pull qwen3`, then use `MODEL_NAME=ollama:qwen3`. Pick a model that supports **tool calling**.
</details>

Now ask the real question:

```python
reply = model.invoke("Is my server running?")
print(reply.text)
```

It says it can't see your server, or worse, it guesses. It's not the model's fault: we never gave it a way to see the outside world. ✅ **Topic 1 done.**

---

## Lesson 2: Tool calling (giving the brain a hand)

**Idea:** a "hand" is just a normal Python function. LangChain wraps it as a **tool** with a **name**, a **description** and an **input schema**, so the model knows the tool exists and when to use it.

`src/tools.py` (fake data for now, real data comes in lesson 5):

```python
from typing import Annotated
from pydantic import Field
from langchain.tools import tool

@tool
def get_server_status(
    name: Annotated[str, Field(description="Server name")],
) -> dict:
    """Get the current status and CPU usage of a server by its name."""
    return {"name": name, "status": "running", "cpu": "12%"}
```

In Python the `@tool` decorator does the work of `tool(fn, {...})` + zod:
- **name** ← the function name
- **description** ← the docstring
- **schema** ← the type hints (`Annotated[..., Field(description=...)]` is the same as zod's `.describe()`)

Tell the model about the tool and look at what it wants to do:

```python
# playground.py
from src.model import model
from src.tools import get_server_status

model_with_tools = model.bind_tools([get_server_status])
reply = model_with_tools.invoke("Is my server running?")
print("text:", reply.text)
print("tool_calls:", reply.tool_calls)
```

Run it. `tool_calls` is probably **empty** and the model asks *"what's your server's name?"*. It knows the tool needs a `name` and won't guess one. So tell it what to do:

```python
    name: Annotated[str, Field(description="Server name. Use 'my-server' if the user doesn't give one")],
```

Run again. Now `text` is empty and `tool_calls` is
`[{'name': 'get_server_status', 'args': {'name': 'my-server'}, 'id': '...'}]`.

> **Key insight:** the model **never runs the function**, and it can't. It only says *"run this tool with these inputs"*. **Our code** runs it. Descriptions are instructions for the model: the clearer they are, the better it behaves.

Now run the tool yourself and send the result back. To do that, keep the whole chat history:

```python
import json
from langchain_core.messages import ToolMessage

messages = [{"role": "user", "content": "Is my server running?"}]

reply = model_with_tools.invoke(messages)
messages.append(reply)                                   # the AI's "please run a tool" message

tool_call = reply.tool_calls[0]
result = get_server_status.invoke(tool_call["args"])     # WE run it
messages.append(ToolMessage(
    content=json.dumps(result),                          # content must be a string
    tool_call_id=tool_call["id"],                        # links the result to the request
))

answer = model_with_tools.invoke(messages)
print(answer.text)   # → "my-server is running, CPU 12%."
```

> Python shortcut: `get_server_status.invoke(tool_call)` (pass the whole tool call) returns a ready-made `ToolMessage`.

**Summary:** a tool is a function + name + description + schema. The model picks the tool and our code runs it. ✅ **Topic 2 done.**

---

## Lesson 3: The AI agent (`create_agent`)

What did we just do by hand? *Model thinks → we run a tool → we send the result back → model thinks again.* If it needs 5 tools in a row, do we repeat this 5 times by hand? No. It's a **loop**, and LangChain already wrote it.

`playground.py`, replacing everything from lesson 2:

```python
from langchain.agents import create_agent
from src.model import model
from src.tools import get_server_status

agent = create_agent(
    model=model,
    tools=[get_server_status],
    system_prompt="You are a server assistant. Use tools to answer questions and keep your answers short.",
)

result = agent.invoke({"messages": [{"role": "user", "content": "Is my server running?"}]})
print(result["messages"][-1].text)        # [-1] = the last message = the final answer
```

Look inside the loop:

```python
for m in result["messages"]:
    print(m.type, "|", m.text)
```

```
human | Is my server running?
ai    |                      ← empty text: this is where it asked for the tool
tool  | {"name": "my-server", "status": "running", "cpu": "12%"}
ai    | Your server my-server is running at 12% CPU.
```

These are exactly the steps we did by hand. **An agent = a model + some tools + a loop.** Big companies' agents work the same way, just with more tools and rules. ✅ **Topic 3 done.**

---

## Lesson 4: Streaming

When you ran the agent, the screen was silent for a few seconds and then the whole answer appeared at once. A user would think the app froze.

`playground.py`: compare `invoke` and `stream` on a longer answer:

```python
from src.model import model

question = "What is a VPS? Explain it in one paragraph."

print("--- invoke ---")
print(model.invoke(question).text)

print("--- stream ---")
for chunk in model.stream(question):
    print(chunk.text, end="", flush=True)
print()
```

The total time is about the same, but streaming *feels* alive. For agents, streaming matters even more, because the stream also tells you **which tool is running right now**.

### Move the agent into the app

Create `src/agent.py` (move the `create_agent` code out of the playground):

```python
from langchain.agents import create_agent
from .model import model
from .tools import get_server_status

agent = create_agent(
    model=model,
    tools=[get_server_status],
    system_prompt=(
        "You are a server assistant. Use tools to answer questions and keep your answers short. "
        "Answer in plain text without markdown."
    ),
)
```

Now the UI. The video had a ready-made React app with an Express `/api/chat` route. We use **Streamlit**, so everything stays in Python. A first version of `app.py` with only the chat:

```python
import asyncio
import streamlit as st
from langchain_core.messages import AIMessage
from src.agent import agent

TOOL_LABELS = {"get_server_status": "Checking server status..."}

async def run_agent(messages, status, text_box) -> str:
    answer = ""
    async for chunk, _meta in agent.astream({"messages": messages}, stream_mode="messages"):
        # 1) a tool is starting → the first tool_call_chunk carries the tool's name
        tool_chunks = getattr(chunk, "tool_call_chunks", None) or []
        tool_name = tool_chunks[0].get("name") if tool_chunks else None
        if tool_name:
            status.info(TOOL_LABELS.get(tool_name, f"Running {tool_name}..."))
        # 2) AI text → show it as it arrives (skip ToolMessages: users don't need raw tool output)
        if isinstance(chunk, AIMessage) and chunk.text:
            answer += chunk.text
            text_box.markdown(answer)
    status.empty()
    return answer

st.title("My Server Manager")
if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    st.chat_message(m["role"]).write(m["content"])

if prompt := st.chat_input("Ask about your server..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)
    with st.chat_message("assistant"):
        status, text_box = st.empty(), st.empty()
        answer = asyncio.run(run_agent(st.session_state.messages, status, text_box))
    st.session_state.messages.append({"role": "assistant", "content": answer})
```

```bash
streamlit run app.py --server.address 127.0.0.1
```

Ask *"Is my server running?"*. You see **"Checking server status..."**, then the answer streams in.

- `stream_mode="messages"` = give me messages token by token while they are being made. Each item is `(chunk, metadata)`, and we only need the chunk.
- We use `astream` (async) now because the MCP tools in the next lesson are **async-only**, so we set it up once here.

> **The video's streaming bug:** with Claude Haiku through the Hostinger router, nothing showed up, because the router didn't send the message *role* in stream chunks. Some OpenAI-compatible proxies do this. If your streaming shows nothing while `invoke` works, try another model or provider.

✅ **Topic 4 done.**

---

## Lesson 5: MCP (real data)

Confession time: "running, CPU 12%" is **fake**, we typed it in ourselves. To get real data, do we write one tool per thing (status, disks, processes…) and read an API doc for each? No. This is what **MCP** is for: a common standard for sharing tools, like a USB port. If something has an MCP server, any AI app can use all of its tools the same way.

The video connected to Hostinger's MCP server. We **build our own small MCP server** that reports real data about your computer. (If you've never written one: it's just functions with a decorator.)

`src/sysinfo_server.py`: copy it from `solution/src/sysinfo_server.py`. Its shape:

```python
import psutil
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

mcp = FastMCP("sysinfo")
READ_ONLY = ToolAnnotations(readOnlyHint=True)
DANGEROUS = ToolAnnotations(readOnlyHint=False, destructiveHint=True)

@mcp.tool(annotations=READ_ONLY)
def system_overview() -> dict:
    """Hostname-level overview: CPU count, RAM, uptime, load."""
    ...

# also read-only: cpu_memory_samples, disk_usage, list_processes, network_stats, read_env_file
# DANGEROUS on purpose (dry-run only, for lesson 6): kill_process, delete_file

if __name__ == "__main__":
    mcp.run()          # stdio transport
```

> Tools that return lists return `{"rows": [...]}`, so the MCP result comes back as one JSON block.

`src/mcp_client.py`: connect LangChain to it (same as `MultiServerMCPClient` in JS):

```python
import sys
from pathlib import Path
from langchain_mcp_adapters.client import MultiServerMCPClient

SERVER_FILE = Path(__file__).with_name("sysinfo_server.py")

mcp_client = MultiServerMCPClient({
    "sysinfo": {
        "transport": "stdio",          # run as a separate program; talk via stdin/stdout
        "command": sys.executable,     # (the video used: command "npx", args ["hostinger-api-mcp"])
        "args": [str(SERVER_FILE)],
        # "env": {"API_TOKEN": os.environ["..."]}   ← this is how the video passed its token
    },
})
```

Give the agent the MCP tools instead of the fake one. `get_tools()` is async, so build the agent inside an async function. Try it in `playground.py`:

```python
import asyncio
from langchain.agents import create_agent
from src.model import model
from src.mcp_client import mcp_client

async def main():
    mcp_tools = await mcp_client.get_tools()      # every MCP tool → a normal LangChain tool
    print("tools:", [t.name for t in mcp_tools])

    agent = create_agent(model=model, tools=mcp_tools,
                         system_prompt="You are a server assistant. Use tools. Keep answers short.")
    result = await agent.ainvoke({"messages": [{"role": "user", "content": "Is my server running?"}]})

    for m in result["messages"]:
        for call in getattr(m, "tool_calls", None) or []:
            print("TOOL CALL:", call["name"], call["args"])
    print(result["messages"][-1].text)

asyncio.run(main())
```

You'll see the server's logs (`Processing request of type ListToolsRequest`), the agent **choosing** `system_overview` on its own, and an answer with your **real** CPU count, RAM and uptime. Nobody told it which tool to use.

(You can delete the fake `get_server_status` now. In the app it gets replaced in the next lesson.)

**Summary:** MCP = a common standard for sharing tools. Connecting it to LangChain = load the MCP tools and hand them to the agent. ✅ **Topic 5 done.**

---

## Lesson 6: Guardrails (permissions in code, not in the prompt)

Everything works, but what power did we just hand over? Look:

```python
# playground.py
import asyncio
from src.mcp_client import mcp_client

async def main():
    for t in await mcp_client.get_tools():
        print(f"{t.name:20} read_only={t.metadata['readOnlyHint']}")

asyncio.run(main())
```

```
system_overview      read_only=True
...
read_env_file        read_only=True     ← "read-only", but it reads your SECRETS
kill_process         read_only=False    ← can kill processes
delete_file          read_only=False    ← can delete files
```

We gave our new assistant **the master key on its first day**. AI can misunderstand, and a cleverly worded question or an instruction hidden inside some data (prompt injection) could make it do something you never wanted. And "only allow read-only tools" isn't enough either: `read_env_file` is read-only *and* leaks secrets.

Can we write *"please don't delete anything"* in the system prompt? That's a **request, not a rule**. People forget requests, and so can AI.

**Real fix:** take the master key back and give it keys to **only a few specific rooms**, **in code**.

`src/views.py` shrinks raw data to small simple rows (like `view.js`):

```python
from datetime import datetime

def _proc_row(p: dict) -> dict:
    return {
        "pid": p["pid"], "name": p["name"], "user": p.get("username"),
        "memory_percent": round(p.get("memory_percent") or 0, 1),
        "status": p.get("status"),
        "started": datetime.fromtimestamp(p["create_time"]).strftime("%Y-%m-%d %H:%M")
                   if p.get("create_time") else None,
    }

def to_view(source: str, raw: dict) -> list[dict]:
    if source == "overview":
        return [raw]
    if source == "processes":
        return [_proc_row(p) for p in raw["rows"]]
    return raw["rows"]
```

`src/tools.py`: **rewrite it**. The agent gets ONE tool, and it can only ask for a fixed list of sources:

```python
import json
from typing import Literal, get_args
from langchain.tools import tool
from pydantic import BaseModel, Field
from .mcp_client import mcp_client
from .views import to_view

Source = Literal["overview", "metrics", "disks", "processes", "network"]   # = z.enum(SOURCES)
SOURCES = get_args(Source)

# WE decide which MCP tool runs for each source. Nothing else can ever run.
OPERATIONS = {
    "overview":  ("system_overview", {}),
    "metrics":   ("cpu_memory_samples", {"samples": 6}),
    "disks":     ("disk_usage", {}),
    "processes": ("list_processes", {"limit": 10}),
    "network":   ("network_stats", {}),
}

async def run_operation(name: str, args: dict | None = None) -> dict:
    tools = await mcp_client.get_tools()
    mcp_tool = next(t for t in tools if t.name == name)
    result = await mcp_tool.ainvoke(args or {})
    return json.loads(result[0]["text"])          # MCP returns content blocks; ours is one JSON text

async def read_data(source: str) -> list[dict]:
    if source not in OPERATIONS:
        raise ValueError(f"Unknown source: {source}")
    name, args = OPERATIONS[source]
    return to_view(source, await run_operation(name, args))

class ReadInput(BaseModel):
    source: Source = Field(description="Which data to read")

@tool("read_server_data", args_schema=ReadInput)
async def read_server_data_tool(source: str) -> str:
    """Read one kind of data about the user's computer/server."""
    return json.dumps(await read_data(source))
```

In `src/agent.py`, give the agent **only** this tool:

```python
from .tools import read_server_data_tool
...
    tools=[read_server_data_tool],
```

In `app.py`, update the label: `TOOL_LABELS = {"read_server_data": "Reading your server data..."}`.

Ask *"Which process uses the most memory?"*. It still works, and now **the agent can't ask for anything else, because that path no longer exists.** That's a **guardrail**: a permission list that lives **in code**, not in the prompt.

> ⚠️ Our code limits the **agent**. It doesn't limit the **credentials** behind it. In the video the Hostinger token still unlocked the whole account. Here the MCP server runs **as your user**. Keep secrets in `.env`, keep `.env` out of git, and never expose this app publicly.

✅ **Topic 6 done.**

---

## Lesson 7: Generative UI

The answers are long paragraphs now, which are tiring to read. Where are the cards and charts from the start of the video?

**Big secret:** the AI does **not** write UI code. Not one line. Think **Lego**: the blocks are prebuilt and the AI only decides **which block goes where and which data it shows**.

### 7a. The "form" the AI fills in: `src/canvas.py`

```python
import json
from typing import Literal
from langchain.tools import tool
from pydantic import BaseModel, Field
from .tools import Source

WidgetType = Literal["metric", "status", "table", "line_chart", "gauge", "timeline"]

class Widget(BaseModel):
    id: str = Field(description="Short unique id, like 'server-status'")
    type: WidgetType = Field(description=(
        "metric: one big number. status: is something healthy/up. table: rows and columns. "
        "line_chart: values over time. "       # ← deliberately vague, we fix it in 7d
        "gauge: percent bars, e.g. disk usage. timeline: things in time order, e.g. when processes started."
    ))
    title: str
    source: Source = Field(description="Which data the widget shows")
    size: Literal["small", "medium", "large"] = "medium"

canvas: dict = {"widgets": []}     # the whole screen = a list of widgets

@tool("add_widget", args_schema=Widget)
def add_widget_tool(**widget) -> str:
    """Add a widget to the user's canvas. The widget loads its own data."""
    widget = Widget(**widget).model_dump()
    print("add_widget:", json.dumps(widget))      # see what the AI actually sends
    canvas["widgets"].append(widget)
    return "Widget added"
```

The schema is a **form**: no free writing, only fixed fields, and each field has a fixed set of allowed values. Note: *"The widget loads its own data"* tells the model it does **not** need to put data inside the widget.

### 7b. Give it to the agent: `src/agent.py`

```python
from .canvas import add_widget_tool
...
    tools=[read_server_data_tool, add_widget_tool],
    system_prompt=(
        "You are a server assistant. Answer in plain text without markdown. "
        "Show what the user asks about on the canvas: read the data you need, then add a "
        "widget with add_widget for each important part. Reply in one short sentence."
    ),
```

### 7c. The Lego blocks + the canvas in `app.py`

Add to `app.py` (see `solution/app.py` for the complete file):

```python
from src.canvas import canvas
from src.tools import SOURCES, read_data

# widgets load their OWN data straight from our guarded read_data, with no AI in between.
# so the AI can never invent a number or a date, and a page refresh doesn't need the AI.
@st.cache_data(ttl=15, show_spinner=False)
def load(source: str) -> list[dict]:
    if source not in SOURCES:          # guardrail here too (this was the /api/data/:source route)
        raise ValueError(f"Unknown source: {source}")
    return asyncio.run(read_data(source))

def table_widget(w, rows):      st.dataframe(rows, width="stretch", hide_index=True)
def line_chart_widget(w, rows): st.line_chart(load("metrics"), x="time", y=["cpu", "memory"])
def gauge_widget(w, rows):
    for r in rows:
        if "percent" in r:
            st.progress(min(r["percent"], 100) / 100, text=f"{r.get('mount', '')}  {r['percent']}%")
# ... metric_widget, status_widget, timeline_widget: see solution/app.py

WIDGETS = {"metric": metric_widget, "status": status_widget, "table": table_widget,   # the widget catalog
           "line_chart": line_chart_widget, "gauge": gauge_widget, "timeline": timeline_widget}

def render_widget(w: dict) -> None:
    with st.container(border=True):
        st.subheader(w["title"])
        rows = load(w["source"])
        WIDGETS[w["type"]](w, rows)    # pick the component by type name, like Widget.jsx
```

Layout: put the canvas on the left and the chat on the right (`canvas_col, chat_col = st.columns([2, 1])`), render `for w in canvas["widgets"]: render_widget(w)`, and call **`st.rerun()`** after each agent answer so the new widgets appear. Add the labels `"add_widget": "Adding a widget..."`.

Run it and ask *"Show my processes"*. The terminal prints something tiny like:

```json
{"id": "top-processes", "type": "table", "title": "Top processes", "source": "processes", "size": "medium"}
```

That small piece of JSON is everything the AI sent. The real table comes from **our** component and **our** data.

> Restart the app and the canvas is empty again: it only lives in memory. We fix that in lesson 8.

### 7d. The video's description bug (reproduce it!)

Ask *"What needs my attention?"*. Sooner or later the model adds a `line_chart` titled something like **"Disk usage trend"**, but our line chart *always* draws CPU and memory. The cause is our vague description, *"values over time"*. Fix it:

```python
        "line_chart: the server CPU and memory usage over time, nothing else. "
    ...
    title: str = Field(description="A short title that matches what the widget shows")
```

Same lesson as tool calling: **descriptions are instructions for the model.**

**Summary:** Generative UI = the AI says which block goes where; our UI code draws it. ✅ **Topic 7 done.**

---

## Lesson 8: Edit, move, remove and save the canvas

In the demo you could say *"move the chart to the top, remove the billing stuff"*. Right now the agent can only **add** widgets. Give it more tools in `src/canvas.py`:

```python
def _find(widget_id: str) -> int:
    return next((i for i, w in enumerate(canvas["widgets"]) if w["id"] == widget_id), -1)

@tool("get_canvas")
def get_canvas_tool() -> str:
    """Read the widgets now on the canvas, in order."""
    return json.dumps(canvas)

class Filter(BaseModel):
    field: str
    equals: str | int | float | bool        # = z.union([string, number, boolean])

class Changes(BaseModel):
    title: str | None = None
    size: Literal["small", "medium", "large"] | None = None
    filter: Filter | None = Field(None, description=(
        "Show only rows where field == value. Use exact field names from read_server_data."))

@tool("update_widget")
def update_widget_tool(id: str, changes: Changes) -> str:
    """Change a widget that is already on the canvas: title, size or filter."""
    index = _find(id)
    if index == -1:
        return f"No widget with id {id}"         # tell the model what went wrong
    if isinstance(changes, dict):
        changes = Changes(**changes)
    canvas["widgets"][index] = {**canvas["widgets"][index], **changes.model_dump(exclude_none=True)}
    return "Widget updated"

@tool("move_widget")
def move_widget_tool(id: str, position: int = Field(ge=0, description="New position. 0 = top")) -> str:
    """Move a widget to a new position. 0 = top."""
    index = _find(id)
    if index == -1:
        return f"No widget with id {id}"
    widgets = list(canvas["widgets"])
    widgets.insert(position, widgets.pop(index))
    canvas["widgets"] = widgets
    return "Widget moved"

@tool("remove_widget")
def remove_widget_tool(id: str) -> str:
    """Remove a widget from the canvas."""
    if _find(id) == -1:
        return f"No widget with id {id}"
    canvas["widgets"] = [w for w in canvas["widgets"] if w["id"] != id]
    return "Widget removed"
```

Two more changes:

1. **No duplicates.** In `add_widget_tool`, replace the widget if the id already exists:
   ```python
   index = _find(widget["id"])
   if index == -1: canvas["widgets"].append(widget)
   else:           canvas["widgets"][index] = widget
   ```
2. **The filter has to be applied.** In `app.py`:
   ```python
   def apply_filter(rows, flt):
       return rows if not flt else [r for r in rows if r.get(flt["field"]) == flt["equals"]]
   # in render_widget: rows = apply_filter(load(w["source"]), w.get("filter"))
   ```

Add all 4 tools to the agent, and add this before *"Reply in one short sentence"* in the system prompt:

> *"Before you change the canvas, call get_canvas to see what is on it, and change widgets that are already there instead of adding new ones."*

Without this line, the agent often adds a *new* filtered widget instead of editing the old one. Humans do the same: look around the room before you tidy it.

Labels: `"get_canvas": "Looking at your canvas..."`, `"update_widget": "Updating a widget..."`, `"move_widget": "Moving a widget..."`, `"remove_widget": "Removing a widget..."`.

Are these new tools dangerous? No. They only change **our canvas JSON** and can't touch your system.

Try: *"What needs my attention?"* → *"Show my CPU usage as a chart"* → *"Only show sleeping processes"* → *"Move the chart to the top"*. Watch the status line: *Looking at your canvas → Reading your server data → Updating a widget.*

### Persistence: survive a restart

Stop the app (Ctrl+C), start it again, and the canvas is empty. It only lives in memory. Save it to a JSON file after every change and load it at startup:

```python
from pathlib import Path

CANVAS_FILE = Path("canvas.json")

def _load() -> dict:
    if CANVAS_FILE.exists():
        return json.loads(CANVAS_FILE.read_text())
    return {"widgets": []}

canvas: dict = _load()

def save_canvas() -> None:
    CANVAS_FILE.write_text(json.dumps(canvas, indent=2))   # indent=2 = pretty, like (null, 2) in JS
```

Call `save_canvas()` right before `return` in **add, update, move and remove** (not in `get_canvas`, which only reads). `canvas.json` is your personal layout and is already in `.gitignore`.

Arrange the canvas, restart, and refresh: everything is exactly where you left it. **Editing = changing that JSON. Saving = storing that JSON.** ✅ **All 7 topics done.**

---

## Recap: the 7 "heavy" names, now light

1. **LangChain**: a toolbox for building apps with AI models.
2. **Tool calling**: the model says which function to run, and our code runs it.
3. **Agent**: a model + some tools + a loop.
4. **Streaming**: send the answer bit by bit instead of waiting for all of it.
5. **MCP**: a common standard for sharing tools.
6. **Guardrails**: the agent's permission list, written in code.
7. **Generative UI**: the AI says which block goes where, and the UI places it.

## Security: keep it local

This app has **no login**, and it reads (and through the MCP server could act on) **your machine**. Run it only on your own computer, bound to localhost:

```bash
streamlit run app.py --server.address 127.0.0.1
```

On shared Wi-Fi (a café or office), `0.0.0.0` would let others on the network use your agent and spend your API credits. If you ever deploy it, put real authentication in front of it first (the video's "lock on the door").

## What's next (from the end of the video), in Python terms

- **LangGraph**: control every step of the agent yourself (`create_agent` is built on it).
- **Memory**: the agent remembers past conversations. Pass `checkpointer=InMemorySaver()` (or a database saver) to `create_agent` and send a `thread_id` in the config.
- **Human approval**: the agent asks before a big action. Use `HumanInTheLoopMiddleware` from `langchain.agents.middleware`.
- **Your turn:** add your own widget, e.g. a "battery" or "temperature" widget backed by a new MCP tool, a new `Source`, and a new block in the catalog.
