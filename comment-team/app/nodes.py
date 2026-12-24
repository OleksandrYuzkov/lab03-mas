"""Детерміновані вузли графа: перевірки, маршрутизація і звіт без LLM."""

from collections import Counter

from google.adk import Context, Event

from .schemas import CATEGORIES, SENTIMENTS

MAX_DRAFTS = 3
MAX_LABEL_TRIES = 2
MIN_COMMENTS = 3
MAX_COMMENTS = 40
MAX_COMMENT_CHARS = 500

CATEGORY_UA = {
    "question": "питання",
    "praise": "схвалення",
    "suggestion": "пропозиція",
    "complaint": "скарга",
    "spam": "спам",
    "offtopic": "не за темою",
}
SENTIMENT_UA = {
    "positive": "позитивна",
    "neutral": "нейтральна",
    "negative": "негативна",
}


def as_text(node_input) -> str:
    if hasattr(node_input, "parts"):
        return "".join(p.text or "" for p in node_input.parts or [])
    return str(node_input or "")


def parse_request(text: str) -> tuple[str, list[str]]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    title = ""
    if lines and lines[0].lower().startswith("відео:"):
        title = lines.pop(0).split(":", 1)[1].strip()
    comments = [line.lstrip("-*• ").strip() for line in lines]
    return title, [c for c in comments if c]


def request_issues(comments: list[str]) -> list[str]:
    issues = []
    if len(comments) < MIN_COMMENTS:
        issues.append(
            f"Потрібно щонайменше {MIN_COMMENTS} коментарі, по одному в рядку."
        )
    if len(comments) > MAX_COMMENTS:
        issues.append(f"Не більше {MAX_COMMENTS} коментарів за один запуск.")
    for i, c in enumerate(comments, 1):
        if len(c) > MAX_COMMENT_CHARS:
            issues.append(f"Коментар {i} довший за {MAX_COMMENT_CHARS} символів.")
    return issues


def intake(ctx: Context, node_input) -> Event:
    title, comments = parse_request(as_text(node_input))
    ctx.state["drafts"] = 0
    ctx.state["label_tries"] = 0
    ctx.state["feedback"] = ""
    ctx.state["label_feedback"] = ""
    ctx.state["format_issues"] = []
    issues = request_issues(comments)
    if issues:
        return Event(route="reject", output=" ".join(issues))
    numbered = "\n".join(f"{i}. {c}" for i, c in enumerate(comments, 1))
    ctx.state["video_title"] = title
    ctx.state["comments"] = comments
    ctx.state["comments_text"] = numbered
    return Event(route="ok", output=numbered)


def label_issues(labels: dict, total: int) -> list[str]:
    issues = []
    ids = [item.get("id") for item in labels.get("items") or []]
    missing = sorted(set(range(1, total + 1)) - set(ids))
    extra = sorted({i for i in ids if not isinstance(i, int) or not 1 <= i <= total})
    repeated = sorted(i for i, n in Counter(ids).items() if n > 1)
    if missing:
        issues.append(f"Немає міток для коментарів {missing}.")
    if extra:
        issues.append(f"Мітки для неіснуючих коментарів {extra}.")
    if repeated:
        issues.append(f"Коментарі {repeated} позначено кілька разів.")
    for item in labels.get("items") or []:
        if (
            item.get("category") not in CATEGORIES
            or item.get("sentiment") not in SENTIMENTS
        ):
            issues.append(
                f"Недопустима категорія або тональність у коментаря {item.get('id')}."
            )
    return issues


def labels_check(ctx: Context, node_input) -> Event:
    ctx.state["label_tries"] = ctx.state.get("label_tries", 0) + 1
    issues = label_issues(node_input or {}, len(ctx.state.get("comments", [])))
    if issues and ctx.state["label_tries"] < MAX_LABEL_TRIES:
        ctx.state["label_feedback"] = " ".join(issues)
        return Event(route="fix", output=issues)
    ctx.state["format_issues"] = issues
    return Event(route="ok", output=node_input)


def digest_issues(digest: dict, total: int, hidden: set[int]) -> list[str]:
    issues = []
    points = digest.get("key_points") or []
    if not 3 <= len(points) <= 6:
        issues.append(f"Потрібно 3-6 ключових висновків, отримано {len(points)}.")
    for i, point in enumerate(points, 1):
        ids = point.get("comment_ids") or []
        if not ids:
            issues.append(f"Висновок {i} не посилається на жоден коментар.")
        wrong = [c for c in ids if not 1 <= c <= total]
        if wrong:
            issues.append(f"Висновок {i} посилається на неіснуючі коментарі {wrong}.")
        quoted = sorted(set(ids) & hidden)
        if quoted:
            issues.append(f"Висновок {i} спирається на приховані коментарі {quoted}.")
    if not 2 <= len(digest.get("recommendations") or []) <= 4:
        issues.append("Потрібно 2-4 рекомендації.")
    return issues


def hidden_ids(state: dict) -> set[int]:
    moderation = state.get("moderation") or {}
    return {
        v["id"] for v in moderation.get("violations", []) if v.get("severity") == "high"
    }


def digest_check(ctx: Context, node_input) -> Event:
    ctx.state["drafts"] = ctx.state.get("drafts", 0) + 1
    state = ctx.state.to_dict()
    issues = digest_issues(
        node_input or {}, len(state.get("comments", [])), hidden_ids(state)
    )
    if issues and ctx.state["drafts"] < MAX_DRAFTS:
        ctx.state["feedback"] = "Виправ формат: " + " ".join(issues)
        return Event(route="fix", output=issues)
    ctx.state["format_issues"] = ctx.state.get("format_issues", []) + issues
    return Event(route="ok", output=node_input)


def gate(ctx: Context, node_input) -> Event:
    verdict = node_input or {}
    if verdict.get("decision") == "APPROVE":
        ctx.state["stop_reason"] = "approved"
        return Event(route="publish", output=verdict)
    if ctx.state.get("drafts", 0) >= MAX_DRAFTS:
        ctx.state["stop_reason"] = "max_drafts"
        return Event(route="publish", output=verdict)
    ctx.state["feedback"] = "; ".join(verdict.get("comments", []))
    return Event(route="revise", output=verdict)


def statistics(state: dict) -> tuple[Counter, Counter]:
    items = (state.get("labels") or {}).get("items", [])
    return Counter(i["category"] for i in items), Counter(i["sentiment"] for i in items)


def render_report(state: dict) -> str:
    digest = state.get("digest") or {}
    topics = (state.get("topics") or {}).get("topics", [])
    violations = (state.get("moderation") or {}).get("violations", [])
    verdict = state.get("verdict") or {}
    total = len(state.get("comments", []))
    categories, sentiments = statistics(state)
    title = state.get("video_title") or "відео"
    lines = [
        f"# Аналіз коментарів: {title}",
        "",
        digest.get("headline", ""),
        "",
        f"## Статистика ({total} коментарів)",
        "Категорії: "
        + ", ".join(
            f"{CATEGORY_UA[c]} {categories[c]}" for c in CATEGORY_UA if categories[c]
        ),
        "Тональність: "
        + ", ".join(
            f"{SENTIMENT_UA[s]} {sentiments[s]}" for s in SENTIMENT_UA if sentiments[s]
        ),
        "",
        "## Теми обговорення",
        *[
            f"- **{t['name']}** ({len(t['comment_ids'])}): {t['summary']}"
            for t in topics
        ],
        "",
        "## Ключові висновки",
        *[
            f"- {p['text']} (коментарі {', '.join(map(str, p['comment_ids']))})"
            for p in digest.get("key_points", [])
        ],
        "",
        "## Рекомендації автору",
        *[f"- {r}" for r in digest.get("recommendations", [])],
        "",
        f"## Модерація ({len(violations)} порушень)",
        *[
            f"- №{v['id']}: {v['kind']}, {v['severity']}. {v['reason']}"
            for v in violations
        ],
        "",
        "## Рішення",
        f"{verdict.get('decision', '?')} після {state.get('drafts', 0)} чернеток "
        f"(причина зупинки: {state.get('stop_reason', '?')}).",
    ]
    if verdict.get("decision") != "APPROVE" and verdict.get("comments"):
        lines += [
            "",
            "Невиконані зауваження:",
            *[f"- {c}" for c in verdict["comments"]],
        ]
    if state.get("format_issues"):
        lines += ["", "Порушення формату:", *[f"- {i}" for i in state["format_issues"]]]
    return "\n".join(lines)


def publish(ctx: Context, node_input) -> Event:
    report = render_report(ctx.state.to_dict())
    ctx.state["report"] = report
    return Event(message=report, output=report)


def reject(ctx: Context, node_input) -> Event:
    return Event(message=f"Запит відхилено: {node_input}", output=None)
