import logging
from groq import AsyncGroq
from sentence_transformers import SentenceTransformer
from config import GROQ_API_KEY, GROQ_MODEL

log = logging.getLogger(__name__)

_embedder = SentenceTransformer("all-MiniLM-L6-v2")  # lightweight, runs locally


class GroqClient:
    def __init__(self):
        self.client = AsyncGroq(api_key=GROQ_API_KEY)
        self.model = GROQ_MODEL

    async def generate_text(self, prompt: str, system: str = "") -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=1024,
        )
        return response.choices[0].message.content

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return _embedder.encode(texts, convert_to_numpy=True).tolist()

    async def embed_query(self, query: str) -> list[float]:
        return _embedder.encode([query], convert_to_numpy=True)[0].tolist()