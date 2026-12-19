import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME", "google_genai:gemini-flash-latest")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1000"))

chat_model = init_chat_model(MODEL_NAME, temperature=TEMPERATURE, max_tokens=MAX_TOKENS)