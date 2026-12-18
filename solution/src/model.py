import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

# "provider:model-name". Change this ONE string to switch brains.
MODEL_NAME = os.getenv("MODEL_NAME", "anthropic:claude-haiku-5-5")

model = init_chat_model(MODEL_NAME, temperature=0)
