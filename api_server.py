"""FastAPI server — serves the web frontend and exposes RAG + Vision endpoints."""

import logging
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from llm.groq_client import GroqClient
from llm.groq_vision_client import GroqVisionClient
from rag.pipeline import RAGPipeline
from vision.pipeline import VisionPipeline

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("api")

# Global pipeline instances
rag: RAGPipeline | None = None
vision: VisionPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag, vision
    groq = GroqClient()
    rag = RAGPipeline(groq)
    vision = VisionPipeline()
    await rag.index_if_needed()
    log.info("Pipelines ready.")
    yield


app = FastAPI(title="Hybrid Bot API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Models ----------

class AskRequest(BaseModel):
    query: str


class AskResponse(BaseModel):
    answer: str
    sources: list[dict]


class ImageResponse(BaseModel):
    caption: str


# ---------- Endpoints ----------

@app.post("/ask", response_model=AskResponse)
async def ask_endpoint(req: AskRequest):
    result = await rag.answer(req.query)
    return AskResponse(answer=result["answer"], sources=result["sources"])


@app.post("/image", response_model=ImageResponse)
async def image_endpoint(file: UploadFile = File(...)):
    img_bytes = await file.read()
    mime = file.content_type or "image/png"
    caption = await vision.describe_bytes(img_bytes, mime_type=mime)
    return ImageResponse(caption=caption)


@app.get("/health")
async def health():
    return {"status": "ok"}


# ---------- Serve frontend ----------

FRONTEND_DIR = Path(__file__).parent / "frontend"

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    async def serve_frontend():
        return FileResponse(str(FRONTEND_DIR / "index.html"))