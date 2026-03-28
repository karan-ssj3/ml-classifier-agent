from langchain_openai import ChatOpenAI

def get_llm():
    """Returns a pre-configured, traceable LLM for consistent use across the project."""
    return ChatOpenAI(
        model="gpt-4",            # You can change this to gpt-3.5-turbo, gpt-4-mini, etc.
        temperature=0,
        streaming=True,
        verbose=True,             # Enables verbose output for LangSmith tracing
        top_p=0.9                 # Moved from model_kwargs to direct parameter
    )