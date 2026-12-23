"""FastAPI service.

Run:  uvicorn medrag.api:app --reload
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .components import Components, load_real_models
from .config import get_settings
from .generation import GeminiGenerator
from .tracing import langfuse_callbacks

STATE: dict = {}


class AskRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=1000,
        examples=["What is the blood pressure threshold to start drug treatment?"],
    )
    pipeline: str = Field(default="improved", pattern="^(naive|improved)$")


class CitationModel(BaseModel):
    doc_id: str
    title: str
    page: int
    quote: str
    verified: bool


class AskResponse(BaseModel):
    answer: str
    found: bool
    citations: list[CitationModel]
    retriever: str
    latency_s: float


def init_state(components: Components, generator) -> None:
    """Used by the app at start-up, and by tests to inject fakes."""
    settings = components.settings
    callbacks = langfuse_callbacks(settings)
    STATE["pipelines"] = {
        k: components.pipeline(k, generator, callbacks) for k in ("naive", "improved")
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    if "pipelines" not in STATE:
        settings = get_settings()
        embedder, reranker = load_real_models(settings)
        components = Components.load(settings, embedder, reranker)
        generator = GeminiGenerator(
            settings.gemini_api_key, settings.gemini_model, settings.llm_temperature
        )
        init_state(components, generator)
    yield
    STATE.clear()


app = FastAPI(title="WHO guidelines assistant", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "ready": "pipelines" in STATE}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    pipelines = STATE.get("pipelines")
    if not pipelines:
        raise HTTPException(503, "The service is still starting.")
    res = pipelines[req.pipeline].answer(req.question)
    return AskResponse(
        answer=res.answer,
        found=res.found,
        citations=[CitationModel(**c.__dict__) for c in res.citations],
        retriever=res.retriever,
        latency_s=round(res.latency_s, 3),
    )
