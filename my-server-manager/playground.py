from src.model import chat_model

reply = chat_model.invoke("What is a VPS? In one short sentence.")
print(reply.text)