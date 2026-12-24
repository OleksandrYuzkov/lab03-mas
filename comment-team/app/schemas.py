"""Контракти даних між агентами: кожен агент повертає JSON за схемою."""

from typing import Literal

from pydantic import BaseModel, Field

CATEGORIES = ("question", "praise", "suggestion", "complaint", "spam", "offtopic")
SENTIMENTS = ("positive", "neutral", "negative")
VIOLATIONS = ("insult", "hate", "threat", "spam_link", "personal_data")


class Label(BaseModel):
    id: int = Field(description="Number of the comment from the numbered list")
    category: Literal[
        "question", "praise", "suggestion", "complaint", "spam", "offtopic"
    ]
    sentiment: Literal["positive", "neutral", "negative"]


class Labels(BaseModel):
    items: list[Label] = Field(
        description="Exactly one label for every comment, in order"
    )


class Topic(BaseModel):
    name: str = Field(description="Short topic name, 2-5 words")
    comment_ids: list[int] = Field(
        description="Numbers of comments that discuss this topic"
    )
    summary: str = Field(description="One sentence: what viewers say about the topic")


class Topics(BaseModel):
    topics: list[Topic] = Field(description="2-5 discussion topics")


class Violation(BaseModel):
    id: int = Field(description="Number of the violating comment")
    kind: Literal["insult", "hate", "threat", "spam_link", "personal_data"]
    severity: Literal["low", "high"] = Field(
        description="high = must be hidden before a human looks at it"
    )
    reason: str = Field(description="Why this comment violates the rules, one sentence")


class Moderation(BaseModel):
    violations: list[Violation] = Field(
        description="Only comments that break the rules"
    )


class KeyPoint(BaseModel):
    text: str = Field(description="One finding for the video author")
    comment_ids: list[int] = Field(description="Comments that support this finding")


class Digest(BaseModel):
    headline: str = Field(description="One sentence: overall reaction of the audience")
    key_points: list[KeyPoint] = Field(
        description="3-6 findings, each backed by comments"
    )
    recommendations: list[str] = Field(
        description="2-4 concrete actions for the author"
    )


class Verdict(BaseModel):
    decision: Literal["APPROVE", "REVISE"]
    comments: list[str] = Field(description="Specific changes the writer must make")
