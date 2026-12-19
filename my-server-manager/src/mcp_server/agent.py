import json
from langchain.agents import create_agent

from model import chat_model
from tools import get_server_status

message = [{
    "role": "user",
    "content": "Is my server running?"
}]

agent = create_agent(
    model=chat_model,
    tools=[get_server_status], 
    system_prompt=(
        "You are a server assistant. Use tools to answer questions and keep your answers short. "
        "Answer in plain text without markdown."
    ),
)
