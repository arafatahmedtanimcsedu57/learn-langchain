"""Generative UI: the AI fills in a small 'form' (WidgetSchema); our UI renders it."""
import json
from pathlib import Path
from typing import Literal

from langchain.tools import tool
from pydantic import BaseModel, Field

from .tools import Source

CANVAS_FILE = Path("canvas.json")

WidgetType = Literal["metric", "status", "table", "line_chart", "gauge", "timeline"]


class Widget(BaseModel):
    id: str = Field(description="Short unique id, like 'server-status'")
    type: WidgetType = Field(description=(
        "metric: one big number. status: is something healthy/up. table: rows and columns. "
        "line_chart: the server CPU and memory usage over time, nothing else. "
        "gauge: percent bars, e.g. disk usage. timeline: things in time order, e.g. when processes started."
    ))
    title: str = Field(description="A short title that matches what the widget shows")
    source: Source = Field(description="Which data the widget shows")
    size: Literal["small", "medium", "large"] = "medium"


def _load() -> dict:
    if CANVAS_FILE.exists():
        return json.loads(CANVAS_FILE.read_text())
    return {"widgets": []}


canvas: dict = _load()


def save_canvas() -> None:
    CANVAS_FILE.write_text(json.dumps(canvas, indent=2))


def _find(widget_id: str) -> int:
    return next((i for i, w in enumerate(canvas["widgets"]) if w["id"] == widget_id), -1)


@tool("add_widget", args_schema=Widget)
def add_widget_tool(**widget) -> str:
    """Add a widget to the user's canvas. The widget loads its own data."""
    widget = Widget(**widget).model_dump()
    print("add_widget:", json.dumps(widget))
    index = _find(widget["id"])
    if index == -1:
        canvas["widgets"].append(widget)
    else:
        canvas["widgets"][index] = widget
    save_canvas()
    return "Widget added"


@tool("get_canvas")
def get_canvas_tool() -> str:
    """Read the widgets now on the canvas, in order."""
    return json.dumps(canvas)


class Filter(BaseModel):
    field: str
    equals: str | int | float | bool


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
        return f"No widget with id {id}"
    if isinstance(changes, dict):
        changes = Changes(**changes)
    new_values = changes.model_dump(exclude_none=True)
    canvas["widgets"][index] = {**canvas["widgets"][index], **new_values}
    save_canvas()
    return "Widget updated"


@tool("move_widget")
def move_widget_tool(id: str, position: int = Field(ge=0, description="New position. 0 = top")) -> str:
    """Move a widget to a new position. 0 = top."""
    index = _find(id)
    if index == -1:
        return f"No widget with id {id}"
    widgets = list(canvas["widgets"])
    widget = widgets.pop(index)
    widgets.insert(position, widget)
    canvas["widgets"] = widgets
    save_canvas()
    return "Widget moved"


@tool("remove_widget")
def remove_widget_tool(id: str) -> str:
    """Remove a widget from the canvas."""
    if _find(id) == -1:
        return f"No widget with id {id}"
    canvas["widgets"] = [w for w in canvas["widgets"] if w["id"] != id]
    save_canvas()
    return "Widget removed"
