import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from summarizer.model import summarize

HERE = Path(__file__).resolve().parent
PAGE = (HERE / "pages" / "index.html").read_text(encoding="utf-8")

app = FastAPI(title="ChatBrief", description="Short summaries from a T5 model fine-tuned on chat conversations.", version="2.0")


class DialogueInput(BaseModel):
    dialogue: str = Field(min_length=1, max_length=12_000, description="A conversation or any text in English")
    length: Literal["short", "normal"] = "normal"


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return PAGE


@app.post("/summarize/")
def make_summary(body: DialogueInput):
    """Nothing is saved. Long text is read in parts."""
    return summarize(body.dialogue, body.length)


# On Vercel the files in public/ are served by its CDN.
if not os.environ.get("VERCEL"):
    app.mount("/", StaticFiles(directory=HERE / "public"), name="public")
