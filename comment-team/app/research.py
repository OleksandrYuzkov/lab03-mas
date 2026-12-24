"""Агент-дослідник з базою знань ЛР 2 (Obsidian + Chroma).

Агент з output_schema не може викликати інструменти, тому пошук виконує
окремий агент без схеми, а його текст іде далі через стан (kb_context).
"""

from functools import lru_cache

from google.adk import Agent
from google.adk.models.base_llm import BaseLlm

from .agents import DATA_RULE, LANGUAGE


@lru_cache(maxsize=1)
def _kb():
    from .kb.tools import build_tools

    return build_tools()


def search_knowledge(query: str) -> str:
    """Semantic search in the project's Obsidian knowledge base.

    The notes describe how the video hosting service processes comments,
    moderates content and builds recommendations. Write the query in Ukrainian.

    Returns:
        <fragment source="[[Note#Heading]]"> blocks, or a line starting with
        NOT_FOUND when no note is relevant enough.
    """
    return _kb().search_knowledge(query)


def build_researcher(model: BaseLlm | str) -> Agent:
    return Agent(
        name="researcher",
        model=model,
        description="Finds project rules for comment analysis in the knowledge base.",
        instruction=f"""
You are a researcher of the video hosting project. Call search_knowledge at most
2 times to find the project's own rules for cleaning, moderating and analysing
comments that matter for the comments below. Return at most 5 short bullet points,
each ending with the [[Note#Heading]] source from the tool result. If the tool
returns NOT_FOUND, answer exactly: немає даних у базі знань.
Comments:
{{comments_text}}
{DATA_RULE}
{LANGUAGE}
""",
        tools=[search_knowledge],
        output_key="kb_context",
    )
