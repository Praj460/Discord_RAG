import base64
import logging
from groq import AsyncGroq
from config import GROQ_API_KEY

log = logging.getLogger(__name__)


class GroqVisionClient:
    def __init__(self, model: str = "meta-llama/llama-4-scout-17b-16e-instruct"):
        self.client = AsyncGroq(api_key=GROQ_API_KEY)
        self.model = model

    async def describe_image(self, image_bytes: bytes, mime_type: str = "image/jpeg") -> str:
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        data_url = f"data:{mime_type};base64,{b64}"

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": data_url},
                        },
                        {
                            "type": "text",
                            "text": "Describe this image in detail.",
                        },
                    ],
                }
            ],
            max_tokens=1024,
        )

        return response.choices[0].message.content