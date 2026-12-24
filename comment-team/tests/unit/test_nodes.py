"""Модульні тести детермінованих функцій."""

from app.nodes import (
    MAX_COMMENTS,
    digest_issues,
    hidden_ids,
    label_issues,
    parse_request,
    render_report,
    request_issues,
)
from tests.fixtures import DIGEST, LABELS, MODERATION, REQUEST, TOPIC_LIST


def test_parse_request_reads_title_and_comments():
    title, comments = parse_request(REQUEST)
    assert title == "Як я зібрав сервер для дому"
    assert len(comments) == 5 and comments[0].startswith("Дуже корисне")


def test_request_limits():
    assert request_issues(["a", "b"])
    assert request_issues(["x"] * (MAX_COMMENTS + 1))
    assert request_issues(["ok", "ok", "x" * 501])
    assert request_issues(["a", "b", "c"]) == []


def test_label_issues_find_missing_extra_and_invalid():
    labels = {
        "items": [
            {"id": 1, "category": "praise", "sentiment": "positive"},
            {"id": 1, "category": "praise", "sentiment": "positive"},
            {"id": 9, "category": "joke", "sentiment": "neutral"},
        ]
    }
    text = " ".join(label_issues(labels, 3))
    assert "[2, 3]" in text and "[9]" in text and "[1]" in text
    assert "Недопустима" in text
    assert label_issues(LABELS, 5) == []


def test_digest_issues():
    assert digest_issues(DIGEST, 5, set()) == []
    bad = {"key_points": [{"text": "x", "comment_ids": []}], "recommendations": []}
    text = " ".join(digest_issues(bad, 5, set()))
    assert "3-6" in text and "не посилається" in text and "2-4" in text
    assert "приховані" in " ".join(digest_issues(DIGEST, 5, {3}))


def test_hidden_ids_only_high_severity():
    state = {
        "moderation": {
            "violations": [
                {"id": 2, "kind": "threat", "severity": "high", "reason": "r"},
                {"id": 5, "kind": "spam_link", "severity": "low", "reason": "r"},
            ]
        }
    }
    assert hidden_ids(state) == {2}


def test_render_report_counts_match_comments():
    state = {
        "comments": ["c"] * 5,
        "labels": LABELS,
        "topics": TOPIC_LIST,
        "moderation": MODERATION,
        "digest": DIGEST,
        "verdict": {"decision": "APPROVE", "comments": []},
        "drafts": 1,
        "stop_reason": "approved",
        "video_title": "Сервер",
    }
    report = render_report(state)
    assert "## Статистика (5 коментарів)" in report
    assert "позитивна 2, нейтральна 2, негативна 1" in report
    assert "APPROVE після 1 чернеток" in report
