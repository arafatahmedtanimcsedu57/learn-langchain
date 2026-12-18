import json
from langchain.agents import create_agent

from src.model import chat_model
from src.mcp_server.tools import get_server_status

# reply = chat_model.invoke("Is my server running?")
# print(reply.text)

message = [{
    "role": "user",
    "content": "Is my server running?"
}]

# model_with_tools = chat_model.bind_tools([get_server_status])
# reply = model_with_tools.invoke(message)
# print("text:",reply)
# message.append(reply)

# tool_call = reply.tool_calls[0]
# print("tool_calls:", tool_call)

# result = get_server_status.invoke(tool_call["args"])
# print("tool result:", result)

agent = create_agent(
    model=chat_model,
    tools=[get_server_status], 
    system_prompt="You are a helpful assistant.Use tools to answer questions and keep your answers short."
)

result = agent.invoke({"messages":message})
print("Agent result:", result["messages"][-1].text)