"""Тести просунутих кроків: дослідник з базою знань і людина в циклі."""

import asyncio

from app.agent import build_workflow
from app.human import APPROVAL_ID
from run_cli import run_once
from tests.fixtures import MODERATOR, REQUEST, team_script
from tests.scripted import ScriptedLlm

RESEARCHER = "researcher of the video hosting project"
THREAT = {
    "violations": [
        {"id": 3, "kind": "threat", "severity": "high", "reason": "погроза"},
    ]
}


def run(script, answer=None, **flags):
    model = ScriptedLlm(model="scripted", script=script, calls=[])
    workflow = build_workflow(model, **flags)
    return asyncio.run(run_once(workflow, REQUEST, answer=answer)), model


def test_researcher_runs_in_parallel_and_feeds_writer():
    script = team_script(
        **{
            RESEARCHER: [
                "- коментарі очищуються від посилань [[Очищення коментарів#Що видаляється]]"
            ]
        }
    )
    result, model = run(script, with_kb=True)
    assert model.calls.count(RESEARCHER) == 1
    assert "Очищення коментарів" in result["state"]["kb_context"]
    assert result["state"]["stop_reason"] == "approved"


def test_no_human_question_without_high_violations():
    asked = []
    result, _ = run(
        team_script(), answer=lambda req: asked.append(req), with_human=True
    )
    assert asked == []
    assert result["state"]["human_decision"] == "not needed"


def test_human_approves_risky_report():
    asked = []

    def answer(request):
        asked.append(request)
        return {"approve": True, "note": "перевірено"}

    result, _ = run(
        team_script(**{MODERATOR: [THREAT]}), answer=answer, with_human=True
    )
    assert asked and asked[0]["id"] == APPROVAL_ID
    assert result["state"]["human_decision"] == "approved"
    assert result["state"]["stop_reason"] == "approved"


def test_human_rejects_risky_report():
    result, _ = run(
        team_script(**{MODERATOR: [THREAT]}),
        answer=lambda req: {"approve": False, "note": "погрози"},
        with_human=True,
    )
    assert result["state"]["stop_reason"] == "held_by_human"
    assert any("Звіт не опубліковано" in r["text"] for r in result["trace"])
