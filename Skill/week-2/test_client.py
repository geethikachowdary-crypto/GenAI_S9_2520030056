
from llm_client import LLMClient


# Create a fake provider for testing
class FakeProvider:

    def generate(self, prompt):
        return "AI stands for Artificial Intelligence."


# Test LLMClient
def test_llm_client_generate():

    provider = FakeProvider()
    client = LLMClient(provider)

    response = client.generate("What is AI?")

    assert response == "AI stands for Artificial Intelligence."
