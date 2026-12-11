"""LangChain chat models used as RAGAS judges.

The judge is separate from the answer generator: it scores the answer, so it
runs at temperature 0.  Groq judges disable reasoning to avoid empty structured
outputs and use a small token cap so one or two concurrent judge calls stay
inside the free-tier output-tokens-per-minute limit.
"""

from __future__ import annotations

from src.rag import config
from src.rag.generate import gemini_available, groq_available

GROQ_JUDGE_MAX_TOKENS = min(200, config.GROQ_MAX_COMPLETION_TOKENS)


def _plain_text_content(content) -> str:
    """Flatten Gemini content blocks into the plain string RAGAS expects."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if text:
                    parts.append(str(text))
            else:
                text = getattr(block, "text", None)
                if text:
                    parts.append(str(text))
        return "".join(parts)
    return str(content)


def _plain_text_wrapper(inner):
    """Wrap a chat model whose message content may be a list of blocks."""
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.outputs import ChatGeneration, ChatResult

    class _PlainTextChat(BaseChatModel):
        inner: BaseChatModel

        @property
        def _llm_type(self) -> str:
            return "plain-text-chat"

        @staticmethod
        def _flatten(result) -> ChatResult:
            generations = []
            for batch in result.generations:
                for generation in batch:
                    message = getattr(generation, "message", None)
                    if message is None:
                        generations.append(generation)
                        continue
                    generations.append(
                        ChatGeneration(
                            message=message.model_copy(
                                update={
                                    "content": _plain_text_content(message.content)
                                }
                            ),
                            generation_info=generation.generation_info,
                        )
                    )
            return ChatResult(generations=generations)

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            return self._flatten(
                self.inner.generate([messages], stop=stop, **kwargs)
            )

        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            return self._flatten(
                await self.inner.agenerate([messages], stop=stop, **kwargs)
            )

    return _PlainTextChat(inner=inner)


def _groq_judge():
    from langchain_groq import ChatGroq

    return ChatGroq(
        model=config.GROQ_MODEL,
        api_key=config.GROQ_API_KEY,
        temperature=0,
        max_tokens=GROQ_JUDGE_MAX_TOKENS,
        reasoning_effort="none",
    )


def make_judge(provider: str | None = None):
    """Return a LangChain chat model for the requested provider."""
    provider = (provider or "gemini").strip().lower()

    if provider == "groq" and groq_available():
        return _groq_judge()

    if gemini_available():
        from langchain_google_genai import ChatGoogleGenerativeAI

        return _plain_text_wrapper(
            ChatGoogleGenerativeAI(
                model=config.GEMINI_MODEL,
                api_key=config.GEMINI_API_KEY,
                temperature=0,
                max_tokens=2048,
            )
        )

    if groq_available():
        return _groq_judge()

    raise RuntimeError("no LLM provider is configured for the RAGAS judge")