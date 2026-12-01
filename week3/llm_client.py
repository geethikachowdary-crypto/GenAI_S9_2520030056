
import os
import time
import requests

from dataclasses import dataclass
from google import genai
from google.genai import types


@dataclass
class LLMResult:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLMProvider:

    def generate(self, prompt):
        raise NotImplementedError


class GeminiProvider(LLMProvider):

    def __init__(self, api_key, model="gemini-3.8-flash"):
        self.model = model
        self.provider_name = "gemini"

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=180000
            )
        )

    def generate(self, prompt):

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt
        )

        usage = response.usage_metadata

        input_tokens = (
            getattr(usage, "prompt_token_count", 0) or 0
        ) if usage else 0

        output_tokens = (
            getattr(usage, "candidates_token_count", 0) or 0
        ) if usage else 0

        return LLMResult(
            text=response.text or "",
            input_tokens=input_tokens,
            output_tokens=output_tokens
        )


class OllamaProvider(LLMProvider):

    def __init__(self, model="llama3.2"):
        self.model = model
        self.provider_name = "ollama"
        self.url = "http://localhost:11434/api/generate"

    def generate(self, prompt):

        response = requests.post(
            self.url,
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False
            },
            timeout=(5, 180)
        )

        response.raise_for_status()
        data = response.json()

        return LLMResult(
            text=data.get("response", ""),
            input_tokens=data.get("prompt_eval_count", 0) or 0,
            output_tokens=data.get("eval_count", 0) or 0
        )


class LLMClient:

    def __init__(self, provider, usage_logger):
        self.provider = provider
        self.usage_logger = usage_logger

    def generate(self, prompt):

        provider_name = self.provider.provider_name
        model_name = self.provider.model

        input_price = float(
            os.getenv("GEMINI_INPUT_PRICE_PER_MILLION", "0")
        )

        output_price = float(
            os.getenv("GEMINI_OUTPUT_PRICE_PER_MILLION", "0")
        )

        for attempt in range(3):

            start_time = time.perf_counter()

            try:
                result = self.provider.generate(prompt)

                latency = time.perf_counter() - start_time

                if provider_name == "gemini":
                    estimated_cost = (
                        result.input_tokens * input_price
                        + result.output_tokens * output_price
                    ) / 1_000_000
                else:
                    estimated_cost = 0.0

                record = {
                    "provider": provider_name,
                    "model": model_name,
                    "status": "success",
                    "latency_seconds": round(latency, 3),
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "estimated_cost": estimated_cost
                }

                if provider_name == "ollama":
                    record["cost_note"] = (
                        "Local inference cost not included"
                    )

                self.usage_logger.log_call(record)

                return result.text

            except Exception as error:

                latency = time.perf_counter() - start_time

                status = (
                    getattr(error, "status_code", None)
                    or getattr(error, "code", None)
                )

                retryable = (
                    isinstance(
                        error,
                        (
                            requests.exceptions.Timeout,
                            requests.exceptions.ConnectionError
                        )
                    )
                    or status in (408, 429, 500, 502, 503, 504)
                    or "DEADLINE_EXCEEDED" in str(error)
                )

                if retryable and attempt < 2:
                    wait_time = 2 ** attempt

                    print(
                        f"Temporary error. Retrying in "
                        f"{wait_time} seconds..."
                    )

                    time.sleep(wait_time)
                    continue

                record = {
                    "provider": provider_name,
                    "model": model_name,
                    "status": "failed",
                    "latency_seconds": round(latency, 3),
                    "input_tokens": None,
                    "output_tokens": None,
                    "estimated_cost": None,
                    "error": str(error)
                }

                self.usage_logger.log_call(record)

                raise
