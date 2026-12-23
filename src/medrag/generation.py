"""Answer generation with Gemini, forced into a fixed JSON shape (structured output)."""

from __future__ import annotations

from typing import Protocol

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

NOT_FOUND_EN = "I could not find the answer in the provided WHO documents."
NOT_FOUND_FR = "Je n'ai pas trouvé la réponse dans les documents de l'OMS fournis."


class Citation(BaseModel):
    source: int = Field(
        description="Number of the passage that supports the claim, e.g. 2 for [2]."
    )
    quote: str = Field(description="A short exact quote (max ~25 words) copied from that passage.")


class LLMAnswer(BaseModel):
    """The JSON object the model must return."""

    found_in_documents: bool = Field(
        description="true only if the passages contain the information needed to answer."
    )
    answer: str = Field(
        description="The answer, in the same language as the question. Each sentence that states "
        "a fact ends with the passage number(s) in brackets, like [1] or [1][3]."
    )
    citations: list[Citation] = Field(default_factory=list)


SYSTEM_PROMPT = """You are a careful assistant that answers questions about WHO medical guidelines.
Rules:
1. Use ONLY the numbered passages below. Do not use outside knowledge.
2. If the passages do not contain the answer, set found_in_documents to false and answer exactly:
   "{not_found_en}" (or in French: "{not_found_fr}").
3. Answer in the same language as the question (English or French), in 1 to 5 sentences.
4. After each factual sentence put the number of the passage it comes from, like [2].
5. For every passage you use, add a citation with a short quote copied word for word from it.
6. Report numbers, doses and thresholds exactly as written. This is not medical advice for a patient.
"""

USER_PROMPT = """Passages:
{context}

Question: {question}"""


def format_context(passages: list[tuple[int, str, str, int]]) -> str:
    """passages: list of (number, text, doc_title, page)."""
    return "\n\n".join(f"[{n}] ({title}, page {page})\n{text}" for n, text, title, page in passages)


def build_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", USER_PROMPT)]
    ).partial(not_found_en=NOT_FOUND_EN, not_found_fr=NOT_FOUND_FR)


class AnswerGenerator(Protocol):
    def generate(self, question: str, context: str, callbacks: list | None = None) -> LLMAnswer: ...


class GeminiGenerator:
    """Gemini through LangChain. `with_structured_output` makes Gemini return valid JSON
    matching `LLMAnswer`, which LangChain parses into the Pydantic object for us."""

    def __init__(self, api_key: str, model: str = "gemini-flash-latest", temperature: float = 0.0):
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Put it in a .env file (see .env.example)."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(
            model=model, google_api_key=api_key, temperature=temperature, max_retries=6
        )
        self.chain = build_prompt() | llm.with_structured_output(LLMAnswer)

    def generate(self, question: str, context: str, callbacks: list | None = None) -> LLMAnswer:
        config = {"callbacks": callbacks} if callbacks else {}
        result = self.chain.invoke({"question": question, "context": context}, config=config)
        if result is None:  # the model returned something that did not parse
            return LLMAnswer(found_in_documents=False, answer=NOT_FOUND_EN, citations=[])
        return result
