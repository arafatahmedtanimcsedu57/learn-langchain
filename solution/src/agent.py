from langchain.agents import create_agent

from .canvas import (add_widget_tool, get_canvas_tool, move_widget_tool,
                     remove_widget_tool, update_widget_tool)
from .model import model
from .tools import read_server_data_tool

SYSTEM_PROMPT = (
    "You are a server assistant. Answer in plain text without markdown. "
    "Show what the user asks about on the canvas: read the data you need, then add a "
    "widget with add_widget for each important part. "
    "Before you change the canvas, call get_canvas to see what is on it, and change "
    "widgets that are already there instead of adding new ones. "
    "Reply in one short sentence."
)

agent = create_agent(
    model=model,
    tools=[read_server_data_tool, add_widget_tool, get_canvas_tool,
           update_widget_tool, move_widget_tool, remove_widget_tool],
    system_prompt=SYSTEM_PROMPT,
)
