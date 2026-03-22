import logging
from llm.groq_vision_client import GroqVisionClient

log = logging.getLogger(__name__)


class VisionPipeline:
    def __init__(self):
        self.groq = GroqVisionClient()

    async def describe_bytes(self, image_bytes: bytes, mime_type: str = "image/jpeg") -> str:
        return await self.groq.describe_image(image_bytes, mime_type=mime_type)