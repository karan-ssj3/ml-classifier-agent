from dotenv import load_dotenv
import os

load_dotenv()  # This must come BEFORE os.getenv

print("OpenAI Key:", os.getenv("OPENAI_API_KEY"))
print("LangSmith Key:", os.getenv("LANGSMITH_API_KEY"))


