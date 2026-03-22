# Avivo_Bot

A lightweight GenAI bot that answers questions from a knowledge base (RAG) and describes uploaded images (Vision), accessible via Discord slash commands.

---

## Features

- `/ask <query>` — Retrieves relevant answers from a knowledge base using RAG
- `/image <upload>` — Describes an uploaded image using a vision model
- `/summarize` — Summarizes your recent interactions with the bot
- `/help` — Shows usage instructions

---

## Architecture

```
Discord User
     │
     ▼
 bot.py (Discord Bot)
     │
     ├── /ask  ──► RAGPipeline
     │                 ├── SentenceTransformer (embeddings)
     │                 ├── VectorStore (SQLite)
     │                 └── GroqClient (LLaMA 3.3 70B — text generation)
     │
     └── /image ──► VisionPipeline
                       └── GroqVisionClient (LLaMA 4 Scout — image description)
```

---

## Tech Stack

| Component | Tool |
|---|---|
| Discord Interface | discord.py |
| Text Generation | Groq API — `llama-3.3-70b-versatile` |
| Vision / Image Description | Groq API — `meta-llama/llama-4-scout-17b-16e-instruct` |
| Embeddings | sentence-transformers — `all-MiniLM-L6-v2` (local) |
| Vector Store | SQLite (custom implementation) |
| Web API (optional) | FastAPI + Uvicorn |
| Config Management | python-dotenv |

---

## Project Structure

```
Avivo_RAG/
├── bot.py                  # Discord bot entry point
├── api_server.py           # FastAPI server (optional web frontend)
├── config.py               # Environment variable loader
├── requirements.txt        # Python dependencies
├── vector_store.db         # SQLite vector store (auto-generated)
│
├── llm/
│   ├── groq_client.py          # Text generation + embeddings
│   └── groq_vision_client.py   # Image description via Groq Vision
│
├── rag/
│   ├── pipeline.py         # RAG orchestration
│   ├── chunker.py          # Document loading and chunking
│   └── vector_store.py     # SQLite vector store
│
├── vision/
│   └── pipeline.py         # Vision pipeline
│
├── knowledge/
│   ├── company_policy.md
│   ├── cooking_tips.md
│   └── python_faq.md
│
└── frontend/
    └── index.html          # Web UI (used with api_server.py)
```

---

## Setup

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd Avivo_Bot
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the root directory:

```env
GROQ_API_KEY=your_groq_api_key
DISCORD_TOKEN=your_discord_bot_token
```

- Get your Groq API key at [console.groq.com](https://console.groq.com)
- Get your Discord bot token at [discord.com/developers/applications](https://discord.com/developers/applications)

### 5. Run the bot

```bash
python bot.py
```

---

## Discord Bot Setup

1. Go to [discord.com/developers/applications](https://discord.com/developers/applications)
2. Create a new application and add a Bot
3. Under **Bot** → enable **Message Content Intent**
4. Under **OAuth2 → URL Generator** → check `bot` and `applications.commands`
5. Under **Bot Permissions** → check `Send Messages` and `Use Slash Commands`
6. Copy the generated URL, open it in your browser, and invite the bot to your server
7. Run `python bot.py` and use `/ask`, `/image`, `/summarize` in your server

---

## Dependencies

```
fastapi
uvicorn
groq
discord.py
sentence-transformers
huggingface_hub
python-dotenv
pydantic
```

---

## Knowledge Base

Add or edit `.md` or `.txt` files in the `knowledge/` folder. Delete `vector_store.db` and restart the bot to re-index with new content.

---

## Optional: Web Frontend

To run the FastAPI web interface separately:

```bash
uvicorn api_server:app --reload
```

Then open `http://localhost:8000` in your browser.


Screenshots from the discord server
<img width="1470" height="956" alt="Screenshot 2026-03-22 at 17 08 26" src="https://github.com/user-attachments/assets/edd2798b-00e3-4712-ad98-8e9b982a3813" />

<img width="1470" height="956" alt="Screenshot 2026-03-22 at 17 09 25" src="https://github.com/user-attachments/assets/463910b2-4bb7-47b6-b252-e9b66f929bed" />


Screenshots from the local frontend dashboard

<img width="1470" height="956" alt="Screenshot 2026-03-22 at 16 35 24" src="https://github.com/user-attachments/assets/2714c303-7a22-4baa-8777-62a513741aa0" />

<img width="1470" height="956" alt="Screenshot 2026-03-22 at 16 35 11" src="https://github.com/user-attachments/assets/602809a4-d1d4-420d-a193-5280336c44ba" />



