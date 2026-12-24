"""Альтернативна архітектура: координатор сам вирішує, кого з експертів залучити."""

from google.adk import Agent
from google.adk.models.base_llm import BaseLlm

from .agents import DATA_RULE, LANGUAGE


def build_coordinator(model: BaseLlm | str) -> Agent:
    def expert(name: str, description: str, focus: str) -> Agent:
        return Agent(
            name=name,
            model=model,
            description=description,
            mode="single_turn",
            instruction=f"You are a {focus}. Answer the delegated request briefly and "
            f"concretely, max 8 bullet points, cite comment numbers. {DATA_RULE} {LANGUAGE}",
        )

    experts = [
        expert(
            "classification_expert",
            "Labels comments with categories and sentiment.",
            "comment classifier",
        ),
        expert(
            "topic_expert", "Groups comments into discussion topics.", "topic analyst"
        ),
        expert(
            "moderation_expert",
            "Finds insults, hate, threats, spam and personal data.",
            "content moderator",
        ),
    ]
    return Agent(
        name="coordinator",
        model=model,
        instruction=f"""
You coordinate a team of experts: classification_expert, topic_expert, moderation_expert.
The user gives numbered viewer comments of one video. Call only the experts whose
competence is needed for a useful digest for the video author, pass each of them
the comments and a focused request, then merge their answers into one digest with
a headline, key points citing comment numbers and 2-4 recommendations.
Do not do the experts' work yourself. Call each expert at most once.
{DATA_RULE}
{LANGUAGE}
""",
        sub_agents=experts,
    )
