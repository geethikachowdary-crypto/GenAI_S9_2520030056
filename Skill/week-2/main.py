
import os
from dotenv import load_dotenv

from llm_client import (
    GeminiProvider,
    OllamaProvider,
    LLMClient
)

# Load environment variables
load_dotenv(override=True)

# Choose LLM provider
provider_name = input("Choose provider (gemini/ollama): ").strip().lower()

# Select provider
if provider_name == "gemini":
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in .env")

    provider = GeminiProvider(api_key)

elif provider_name == "ollama":
    provider = OllamaProvider("llama3.2")

else:
    raise ValueError("Invalid provider. Choose gemini or ollama.")

# Create LLM client
client = LLMClient(provider)

# Get user question
question = input("Enter your question: ")

# Generate response
response = client.generate(question)

# Display response
print("\nLLM Response:")
print(response)
