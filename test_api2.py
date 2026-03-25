from google import genai
import os
from dotenv import load_dotenv

load_dotenv()
try:
    client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
    print("Available GenAI Models:")
    for model in client.models.list():
        if "gemini" in model.name.lower():
            print(f" - {model.name}")
except Exception as e:
    print(f"Error: {e}")
