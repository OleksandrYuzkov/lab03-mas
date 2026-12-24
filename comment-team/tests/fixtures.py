"""Готові відповіді агентів для тестів."""

REQUEST = """Відео: Як я зібрав сервер для дому
Дуже корисне відео, дякую!
А який блок живлення ви взяли?
Звук тихий, ледь чути
Зробіть відео про налаштування RAID
Купуйте дешеві сервери тут http://spam.example
"""

CLASSIFIER = "comment classifier"
TOPICS = "topic analyst"
MODERATOR = "content moderator"
WRITER = "short digest"
EDITOR = "chief editor"

LABELS = {
    "items": [
        {"id": 1, "category": "praise", "sentiment": "positive"},
        {"id": 2, "category": "question", "sentiment": "neutral"},
        {"id": 3, "category": "complaint", "sentiment": "negative"},
        {"id": 4, "category": "suggestion", "sentiment": "positive"},
        {"id": 5, "category": "spam", "sentiment": "neutral"},
    ]
}
TOPIC_LIST = {
    "topics": [
        {
            "name": "Залізо сервера",
            "comment_ids": [2, 4],
            "summary": "Питання про компоненти",
        },
        {"name": "Якість звуку", "comment_ids": [3], "summary": "Скарга на тихий звук"},
    ]
}
MODERATION = {
    "violations": [
        {
            "id": 5,
            "kind": "spam_link",
            "severity": "low",
            "reason": "рекламне посилання",
        },
    ]
}
DIGEST = {
    "headline": "Глядачам відео корисне, але заважає тихий звук.",
    "key_points": [
        {"text": "Відео вважають корисним", "comment_ids": [1]},
        {"text": "Цікавлять компоненти сервера", "comment_ids": [2]},
        {"text": "Звук занадто тихий", "comment_ids": [3]},
    ],
    "recommendations": ["Підняти гучність", "Зняти відео про RAID"],
}
APPROVE = {"decision": "APPROVE", "comments": []}
REVISE = {"decision": "REVISE", "comments": ["додай висновок про RAID"]}


def team_script(**override):
    script = {
        CLASSIFIER: [LABELS],
        TOPICS: [TOPIC_LIST],
        MODERATOR: [MODERATION],
        WRITER: [DIGEST],
        EDITOR: [APPROVE],
    }
    script.update(override)
    return script
