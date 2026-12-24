"""Людина в циклі: звіт із серйозними порушеннями публікується лише після підтвердження."""

from google.adk import Context, Event
from google.adk.events import RequestInput
from google.adk.workflow import FunctionNode
from pydantic import BaseModel, Field

from .nodes import hidden_ids, render_report

APPROVAL_ID = "publish_approval"


class HumanDecision(BaseModel):
    approve: bool = Field(description="true = publish the report, false = hold it")
    note: str = Field(default="", description="Optional comment of the moderator")


def read_answer(answer) -> dict:
    if isinstance(answer, dict) and "approve" not in answer and len(answer) == 1:
        answer = next(iter(answer.values()))
    return answer if isinstance(answer, dict) else {"approve": False}


def human_review(ctx: Context, node_input):
    high = sorted(hidden_ids(ctx.state.to_dict()))
    if not high:
        ctx.state["human_decision"] = "not needed"
        return Event(route="publish", output=node_input)
    answer = ctx.resume_inputs.get(APPROVAL_ID)
    if answer is None:
        return RequestInput(
            interrupt_id=APPROVAL_ID,
            message=f"Коментарі {high} мають порушення високої тяжкості. "
            "Опублікувати звіт для автора відео?",
            response_schema=HumanDecision,
        )
    decision = read_answer(answer)
    approved = bool(decision.get("approve"))
    ctx.state["human_decision"] = "approved" if approved else "rejected"
    ctx.state["human_note"] = decision.get("note", "")
    return Event(route="publish" if approved else "hold", output=decision)


def hold(ctx: Context, node_input) -> Event:
    ctx.state["stop_reason"] = "held_by_human"
    report = render_report(ctx.state.to_dict())
    note = ctx.state.get("human_note") or "без коментаря"
    ctx.state["report"] = report
    text = f"Звіт не опубліковано: модератор відхилив ({note}).\n\n{report}"
    return Event(message=text, output=text)


def build_human_node() -> FunctionNode:
    return FunctionNode(func=human_review, rerun_on_resume=True)
