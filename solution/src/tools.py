"""Guardrail: the agent gets ONE tool that can only read a fixed list of sources."""
import json
from typing import Literal, get_args

from langchain.tools import tool
from pydantic import BaseModel, Field

from .mcp_client import mcp_client
from .views import to_view

Source = Literal["overview", "metrics", "disks", "processes", "network"]
SOURCES: tuple[str, ...] = get_args(Source)

# source name -> (MCP tool name, arguments). WE decide what runs, not the model.
OPERATIONS: dict[str, tuple[str, dict]] = {
    "overview": ("system_overview", {}),
    "metrics": ("cpu_memory_samples", {"samples": 6}),
    "disks": ("disk_usage", {}),
    "processes": ("list_processes", {"limit": 10}),
    "network": ("network_stats", {}),
}


async def run_operation(name: str, args: dict | None = None) -> dict:
    tools = await mcp_client.get_tools()
    mcp_tool = next(t for t in tools if t.name == name)
    result = await mcp_tool.ainvoke(args or {})
    return json.loads(result[0]["text"])


async def read_data(source: str) -> list[dict]:
    if source not in OPERATIONS:
        raise ValueError(f"Unknown source: {source}")
    name, args = OPERATIONS[source]
    raw = await run_operation(name, args)
    return to_view(source, raw)


class ReadInput(BaseModel):
    source: Source = Field(description="Which data to read")


@tool("read_server_data", args_schema=ReadInput)
async def read_server_data_tool(source: str) -> str:
    """Read one kind of data about the user's computer/server."""
    return json.dumps(await read_data(source))
