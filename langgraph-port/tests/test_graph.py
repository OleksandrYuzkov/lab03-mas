"""Тести графа LangGraph з підмінною функцією моделі."""

from lg_team.graph import MAX_DRAFTS, build_graph

REQUEST = "Відео: сервер\nДуже корисне відео\nЯкий блок живлення?\nЗвук тихий\nКупуйте тут http://x"
LABELS = {"items": [
    {"id": 1, "category": "praise", "sentiment": "positive"},
    {"id": 2, "category": "question", "sentiment": "neutral"},
    {"id": 3, "category": "complaint", "sentiment": "negative"},
    {"id": 4, "category": "spam", "sentiment": "neutral"},
]}
TOPICS = {"topics": [{"name": "Залізо", "comment_ids": [2], "summary": "питання"}]}
MODERATION = {"violations": []}
DIGEST = {"headline": "Корисно", "recommendations": ["гучніше", "про RAID"],
          "key_points": [{"text": "корисно", "comment_ids": [1]},
                         {"text": "питання", "comment_ids": [2]},
                         {"text": "звук", "comment_ids": [3]}]}
APPROVE = {"decision": "APPROVE", "comments": []}
REVISE = {"decision": "REVISE", "comments": ["ще"]}


def scripted(**override):
    script = {"classifier": [LABELS], "topic_analyst": [TOPICS], "moderator": [MODERATION],
              "writer": [DIGEST], "editor": [APPROVE], **override}
    calls = []

    def llm(role, prompt, schema):
        calls.append(role)
        replies = script[role]
        return replies.pop(0) if len(replies) > 1 else replies[0]

    return llm, calls


def test_happy_path():
    llm, calls = scripted()
    state = build_graph(llm).invoke({"request": REQUEST})
    assert state["stop_reason"] == "approved"
    assert sorted(calls) == ["classifier", "editor", "moderator", "topic_analyst", "writer"]


def test_loop_is_bounded():
    llm, calls = scripted(editor=[REVISE])
    state = build_graph(llm).invoke({"request": REQUEST})
    assert state["stop_reason"] == "max_drafts"
    assert calls.count("editor") == MAX_DRAFTS


def test_bad_labels_go_back():
    llm, calls = scripted(classifier=[{"items": LABELS["items"][:2]}, LABELS])
    state = build_graph(llm).invoke({"request": REQUEST})
    assert calls.count("classifier") == 2 and state["label_tries"] == 2


def test_bad_digest_skips_editor():
    bad = {**DIGEST, "key_points": [{"text": "x", "comment_ids": [9]}]}
    llm, calls = scripted(writer=[bad, DIGEST])
    build_graph(llm).invoke({"request": REQUEST})
    assert calls.count("writer") == 2 and calls.count("editor") == 1


def test_short_request_rejected_without_llm():
    llm, calls = scripted()
    state = build_graph(llm).invoke({"request": "Відео: x\nодин"})
    assert calls == [] and "report" not in state
