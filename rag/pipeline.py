import logging
from rag.vector_store import VectorStore
from rag.chunker import load_all_documents
from llm.groq_client import GroqClient
from config import KNOWLEDGE_DIR

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question using the "
    "provided context. If the context contains relevant information even if not "
    "an exact match, use it to answer. Only say you don't know if the context is "
    "truly unrelated. Keep your answer concise (2-4 sentences). Cite which source "
    "document you used."
)


class RAGPipeline:
    def __init__(self, groq: GroqClient):
        self.store = VectorStore()
        self.groq = groq
        self._embed_cache: dict[str, list[float]] = {}  # query → vector cache

    async def index_if_needed(self):
        if not self.store.is_empty():
            log.info("Vector store already populated, skipping indexing.")
            return
        log.info("Indexing knowledge base documents...")
        chunks = load_all_documents(KNOWLEDGE_DIR)
        if not chunks:
            log.warning("No documents found in %s", KNOWLEDGE_DIR)
            return
        texts = [c["text"] for c in chunks]
        embeddings = await self.groq.embed_texts(texts)
        self.store.add(chunks, embeddings)
        log.info("Indexed %d chunks from %d documents.", len(chunks),
                 len({c["source"] for c in chunks}))

    async def answer(self, query: str, history: list[str] | None = None) -> dict:
        query_vec = await self.groq.embed_query(query)
        results = self.store.search(query_vec)

        if not results:
            return {"answer": "I couldn't find any relevant information in my knowledge base.",
                    "sources": []}

        context = "\n\n".join(
            f"[Source: {r['source']}]\n{r['text']}" for r in results
        )

        history_block = ""
        if history:
            history_block = "Recent conversation:\n" + "\n".join(history) + "\n\n"

        prompt = (
            f"{history_block}"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Answer:"
        )

        answer = await self.groq.generate_text(prompt, system=SYSTEM_PROMPT)
        sources = [{"source": r["source"], "snippet": r["text"][:120] + "..."} for r in results]
        return {"answer": answer.strip(), "sources": sources}