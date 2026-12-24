"""Базова лінія: один агент виконує роботу всієї команди за один виклик."""

from google.adk import Agent
from google.adk.models.base_llm import BaseLlm
from pydantic import BaseModel

from .agents import DATA_RULE, LANGUAGE
from .nodes import parse_request
from .schemas import Digest, Labels, Moderation, Topics


class SoloResult(BaseModel):
    labels: Labels
    topics: Topics
    moderation: Moderation
    digest: Digest


def build_solo_agent(model: BaseLlm | str) -> Agent:
    return Agent(
        name="solo",
        model=model,
        instruction=f"""
You analyse viewer comments for the author of a video. The comments are numbered.
1) label EVERY comment with a category (question, praise, suggestion, complaint,
   spam, offtopic) and a sentiment (positive, neutral, negative);
2) group the comments into 2-5 topics with comment numbers and a one-sentence summary;
3) list comments that break the rules (insult, hate, threat, spam_link,
   personal_data) with severity, high for hate, threats and personal data;
4) write a digest: headline, 3-6 key points citing comment numbers,
   2-4 recommendations; do not rely on violating comments.
{DATA_RULE}
{LANGUAGE}
""",
        output_schema=SoloResult,
        output_key="solo",
    )


def solo_input(request: str) -> str:
    title, comments = parse_request(request)
    head = f"Відео: {title}\n" if title else ""
    return head + "\n".join(f"{i}. {c}" for i, c in enumerate(comments, 1))


def solo_state(state: dict, request: str) -> dict:
    title, comments = parse_request(request)
    return {
        **(state.get("solo") or {}),
        "comments": comments,
        "video_title": title,
        "drafts": 1,
        "stop_reason": "single call",
    }
