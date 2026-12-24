"""Мультиагентна система «Аналіз коментарів під відео» на графі ADK 2.x."""

import os

from dotenv import load_dotenv
from google.adk import Workflow
from google.adk.apps import App
from google.adk.models import Gemini
from google.adk.models.base_llm import BaseLlm
from google.adk.workflow import JoinNode
from google.genai import types

from .agents import build_agents
from .human import build_human_node, hold
from .nodes import digest_check, gate, intake, labels_check, publish, reject
from .research import build_researcher

load_dotenv()

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")


def build_workflow(
    model: BaseLlm | str, with_kb: bool = False, with_human: bool = False
) -> Workflow:
    a = build_agents(model)
    analysis = JoinNode(name="analysis")
    branches = [a["topic_analyst"], a["moderator"]]
    if with_kb:
        branches.append(build_researcher(model))
    edges: list = [
        ("START", intake),
        (intake, {"ok": a["classifier"], "reject": reject}),
        (a["classifier"], labels_check),
        (labels_check, {"ok": tuple(branches), "fix": a["classifier"]}),
        *[(branch, analysis) for branch in branches],
        (analysis, a["writer"], digest_check),
        (digest_check, {"ok": a["editor"], "fix": a["writer"]}),
        (a["editor"], gate),
    ]
    if with_human:
        human = build_human_node()
        edges += [
            (gate, {"revise": a["writer"], "publish": human}),
            (human, {"publish": publish, "hold": hold}),
        ]
    else:
        edges.append((gate, {"revise": a["writer"], "publish": publish}))
    return Workflow(name="comment_team", max_concurrency=2, edges=edges)


def default_model() -> Gemini:
    return Gemini(model=MODEL, retry_options=types.HttpRetryOptions(attempts=4))


root_agent = build_workflow(
    default_model(),
    with_kb=bool(os.getenv("OBSIDIAN_VAULT")),
    with_human=True,
)

app = App(root_agent=root_agent, name="app")
