from typing import AsyncGenerator
from ollama import AsyncClient


class LLMStreamer:
    def __init__(
        self,
        model: str = "llama3.2",
        host: str = "http://localhost:11434",
    ):
        self.model = model
        self.client = AsyncClient(host=host)
        self.clause_delimiters = (".", "?", "!", "\n")

    async def stream_clauses(self, user_text: str) -> AsyncGenerator[str, None]:
        """Streams tokens from Ollama asynchronously and yields punctuation-bounded clauses."""
        messages = [
            {
                "role": "system",
                "content": "You are a concise voice assistant. Reply in 1 to 2 brief sentences.",
            },
            {"role": "user", "content": user_text},
        ]

        buffer = ""
        stream = await self.client.chat(
            model=self.model,
            messages=messages,
            stream=True,
        )
        async for chunk in stream:
            token = chunk.message.content
            if not token:
                continue

            buffer += token
            if any(buffer.endswith(delim) for delim in self.clause_delimiters):
                clause = buffer.strip()
                if clause:
                    yield clause
                buffer = ""

        if buffer.strip():
            yield buffer.strip()