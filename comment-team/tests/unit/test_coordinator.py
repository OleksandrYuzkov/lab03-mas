"""Координатор: делегування, яке обирає модель (тут сценарій)."""

import asyncio
from collections.abc import AsyncGenerator

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from app.coordinator import build_coordinator
from run_cli import run_once
from tests.fixtures import REQUEST


class CallingLlm(BaseLlm):
    """Координатор викликає moderation_expert, експерт відповідає, координатор підсумовує."""

    turn: int = 0

    async def generate_content_async(
        self, llm_request, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        instruction = str(llm_request.config.system_instruction or "")
        if "content moderator" in instruction:
            part = types.Part(text="- №5: рекламне посилання")
        elif self.turn == 0:
            self.turn += 1
            part = types.Part(
                function_call=types.FunctionCall(
                    name="moderation_expert",
                    args={"request": "Які коментарі порушують правила?"},
                )
            )
        else:
            part = types.Part(text="Підсумок: прибрати рекламу з коментаря 5.")
        yield LlmResponse(content=types.Content(role="model", parts=[part]))


def test_coordinator_delegates_to_one_expert():
    result = asyncio.run(
        run_once(build_coordinator(CallingLlm(model="scripted")), REQUEST)
    )
    authors = [s["author"] for s in result["trace"]]
    assert "moderation_expert" in authors
    assert "topic_expert" not in authors and "classification_expert" not in authors
    assert result["trace"][-1]["text"].startswith("Підсумок")
