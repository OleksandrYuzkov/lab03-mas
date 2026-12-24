"""Тести оркестрації графа на підмінній моделі."""

import asyncio

from app.agent import build_workflow
from app.nodes import MAX_DRAFTS, MAX_LABEL_TRIES
from run_cli import run_once
from tests.fixtures import (
    CLASSIFIER,
    DIGEST,
    EDITOR,
    LABELS,
    MODERATOR,
    REQUEST,
    REVISE,
    TOPICS,
    WRITER,
    team_script,
)
from tests.scripted import ScriptedLlm


def run(script, request=REQUEST):
    model = ScriptedLlm(model="scripted", script=script, calls=[])
    return asyncio.run(run_once(build_workflow(model), request)), model


def test_approved_on_first_round():
    result, model = run(team_script())
    state = result["state"]
    assert state["stop_reason"] == "approved" and state["drafts"] == 1
    assert "схвалення 1" in state["report"] and "спам 1" in state["report"]
    assert sorted(model.calls) == sorted(
        [CLASSIFIER, TOPICS, MODERATOR, WRITER, EDITOR]
    )


def test_revise_loop_then_approve():
    result, model = run(
        team_script(
            **{
                EDITOR: [REVISE, {"decision": "APPROVE", "comments": []}],
                WRITER: [DIGEST, DIGEST],
            }
        )
    )
    assert result["state"]["drafts"] == 2
    assert model.calls.count(WRITER) == 2
    assert model.calls.count(CLASSIFIER) == 1


def test_loop_is_bounded():
    result, model = run(team_script(**{EDITOR: [REVISE]}))
    assert result["state"]["stop_reason"] == "max_drafts"
    assert model.calls.count(EDITOR) == MAX_DRAFTS
    assert "Невиконані зауваження" in result["state"]["report"]


def test_bad_digest_goes_back_without_editor():
    bad = {**DIGEST, "key_points": [{"text": "щось", "comment_ids": [42]}]}
    result, model = run(team_script(**{WRITER: [bad, DIGEST]}))
    assert model.calls.count(WRITER) == 2
    assert model.calls.count(EDITOR) == 1
    assert result["state"]["stop_reason"] == "approved"


def test_missing_labels_go_back_to_classifier():
    partial = {"items": LABELS["items"][:3]}
    result, model = run(team_script(**{CLASSIFIER: [partial, LABELS]}))
    assert model.calls.count(CLASSIFIER) == 2
    assert "4, 5" in result["state"]["label_feedback"]
    assert result["state"]["label_tries"] == 2


def test_labels_retry_is_bounded():
    partial = {"items": LABELS["items"][:3]}
    result, model = run(team_script(**{CLASSIFIER: [partial]}))
    assert model.calls.count(CLASSIFIER) == MAX_LABEL_TRIES
    assert "Порушення формату" in result["state"]["report"]


def test_short_request_is_rejected_without_llm():
    result, model = run({}, request="Відео: тест\nкласне відео")
    assert model.calls == []
    assert any("Запит відхилено" in r["text"] for r in result["trace"])


def test_parallel_branches_join_before_writer():
    result, _ = run(team_script())
    nodes = [r["node"] for r in result["trace"]]
    writer_at = next(i for i, n in enumerate(nodes) if n.startswith("writer"))
    assert any(n.startswith("topic_analyst") for n in nodes[:writer_at])
    assert any(n.startswith("moderator") for n in nodes[:writer_at])
    assert any(n.startswith("analysis") for n in nodes[:writer_at])
