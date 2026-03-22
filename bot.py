"""Hybrid Discord Bot — RAG + Vision powered by Groq."""

import logging
from collections import defaultdict, deque

import discord
from discord import app_commands

from config import DISCORD_TOKEN, MAX_HISTORY
from llm.groq_client import GroqClient
from rag.pipeline import RAGPipeline
from vision.pipeline import VisionPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("bot")

intents = discord.Intents.default()
intents.message_content = True

bot = discord.Client(intents=intents)
tree = app_commands.CommandTree(bot)

user_history: dict[int, deque] = defaultdict(lambda: deque(maxlen=MAX_HISTORY))

groq: GroqClient | None = None
rag: RAGPipeline | None = None
vision: VisionPipeline | None = None


@bot.event
async def on_ready():
    global groq, rag, vision
    groq = GroqClient()
    rag = RAGPipeline(groq)
    vision = VisionPipeline()
    await rag.index_if_needed()
    await tree.sync()
    log.info("Bot ready as %s — synced %d commands", bot.user, len(tree.get_commands()))


# ---------------------------------------------------------------------------
# /ask — RAG query
# ---------------------------------------------------------------------------
@tree.command(name="ask", description="Ask a question answered from the knowledge base")
@app_commands.describe(query="Your question")
async def ask_command(interaction: discord.Interaction, query: str):
    await interaction.response.defer(thinking=True)
    try:
        history = list(user_history[interaction.user.id])
        result = await rag.answer(query, history=history)

        user_history[interaction.user.id].append(f"Q: {query}")
        user_history[interaction.user.id].append(f"A: {result['answer'][:200]}")

        embed = discord.Embed(title="RAG Answer", color=0x2ECC71)
        embed.add_field(name="Question", value=query, inline=False)
        embed.add_field(name="Answer", value=result["answer"][:1024], inline=False)

        if result["sources"]:
            src_text = "\n".join(f"• `{s['source']}`: {s['snippet'][:80]}..." for s in result["sources"])
            embed.add_field(name="Sources", value=src_text[:1024], inline=False)

        await interaction.followup.send(embed=embed)
    except Exception as e:
        log.error("Error in /ask: %s", e, exc_info=True)
        await interaction.followup.send(f"Something went wrong: {e}")


# ---------------------------------------------------------------------------
# /image — Vision description
# ---------------------------------------------------------------------------
@tree.command(name="image", description="Upload an image to get a description")
@app_commands.describe(image="The image to describe")
async def image_command(interaction: discord.Interaction, image: discord.Attachment):
    if not image.content_type or not image.content_type.startswith("image/"):
        await interaction.response.send_message("Please upload a valid image file.", ephemeral=True)
        return

    await interaction.response.defer(thinking=True)
    try:
        img_bytes = await image.read()
        mime = image.content_type or "image/png"
        caption = await vision.describe_bytes(img_bytes, mime_type=mime)

        embed = discord.Embed(title="Image Description", color=0x3498DB)
        embed.set_thumbnail(url=image.url)
        embed.add_field(name="Caption", value=caption[:1024], inline=False)

        user_history[interaction.user.id].append(f"[Image] Caption: {caption[:100]}")

        await interaction.followup.send(embed=embed)
    except Exception as e:
        log.error("Error in /image: %s", e, exc_info=True)
        await interaction.followup.send(f"Something went wrong: {e}")


# ---------------------------------------------------------------------------
# /summarize — Summarize recent interactions
# ---------------------------------------------------------------------------
@tree.command(name="summarize", description="Summarize your recent interactions with the bot")
async def summarize_command(interaction: discord.Interaction):
    history = list(user_history[interaction.user.id])
    if not history:
        await interaction.response.send_message("No recent interactions to summarize.", ephemeral=True)
        return

    await interaction.response.defer(thinking=True)
    try:
        prompt = (
            "Summarize the following conversation history in 2-3 sentences:\n\n"
            + "\n".join(history)
        )
        summary = await groq.generate_text(prompt)

        embed = discord.Embed(title="Conversation Summary", description=summary.strip(), color=0x9B59B6)
        await interaction.followup.send(embed=embed)
    except Exception as e:
        log.error("Error in /summarize: %s", e, exc_info=True)
        await interaction.followup.send(f"Something went wrong: {e}")


# ---------------------------------------------------------------------------
# /help — Usage instructions
# ---------------------------------------------------------------------------
@tree.command(name="help", description="Show usage instructions")
async def help_command(interaction: discord.Interaction):
    embed = discord.Embed(title="Hybrid Bot — Help", color=0xF39C12)
    embed.description = (
        "I'm a hybrid AI bot powered by Groq.\n\n"
        "**Commands:**\n"
        "`/ask <query>` — Ask a question from the knowledge base.\n"
        "`/image <upload>` — Upload an image and I'll describe it.\n"
        "`/summarize` — Get a summary of your recent interactions.\n"
        "`/help` — Show this message.\n\n"
        "**Powered by:**\n"
        "• Groq LLaMA 3.3 70B (text generation)\n"
        "• LLaMA 4 Scout (vision)\n"
        "• sentence-transformers (embeddings)\n"
        "• SQLite vector store"
    )
    await interaction.response.send_message(embed=embed)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if not DISCORD_TOKEN:
        raise RuntimeError("Set DISCORD_TOKEN in your .env file.")
    bot.run(DISCORD_TOKEN)