"""Формує запити експерименту зі справжніх коментарів YouTube з кваліфікаційної роботи.

uv run python -m eval.make_requests <comments_A.csv> <comments_B.csv>

Автори і @згадки видаляються, коментарі з номерами телефонів і e-mail не беруться.
"""

import csv
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
MENTION = re.compile(r"@\S+")
PRIVATE = re.compile(r"\d[\d\s()-]{8,}\d|\S+@\S+\.\w+")
VIDEOS = {
    "A": "Сонячний привіт із Таджикістана (канал Vox Veritatis, dUkFaKQZY0I)",
    "B": "LqB2pZXEfO4 (назву не збережено; за коментарями, про Стародавній Рим)",
}


def votes(value: str) -> int:
    value = (value or "0").replace("\xa0", " ").strip()
    number = float(value.split()[0].replace(",", "."))
    return int(number * 1000) if "tys" in value or "тис" in value else int(number)


def load(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            text = row["text"].strip()
            if text.startswith("@") or PRIVATE.search(text):
                continue
            text = " ".join(MENTION.sub("", text.replace("\u200b", "")).split())
            if 15 <= len(text) <= 300:
                rows.append({"text": text, "votes": votes(row.get("votes"))})
    return rows


def pick(rows: list[dict], n: int, seed: int | None) -> list[str]:
    if seed is None:
        chosen = sorted(rows, key=lambda r: r["votes"], reverse=True)[:n]
    else:
        chosen = random.Random(seed).sample(rows, n)
    return [r["text"] for r in chosen]


def main() -> None:
    a, b = load(sys.argv[1]), load(sys.argv[2])
    plan = [
        ("R1", "A", a, 12, 11),
        ("R2", "A", a, 12, None),
        ("R3", "B", b, 12, 13),
        ("R4", "B", b, 12, None),
        ("R5", "A", a, 15, 15),
    ]
    requests = []
    for rid, video, rows, n, seed in plan:
        comments = pick(rows, n, seed)
        how = "найпопулярніші" if seed is None else f"випадкові, seed {seed}"
        requests.append(
            {
                "id": rid,
                "source": f"відео {video}, {n} коментарів, {how}",
                "request": f"Відео: {VIDEOS[video]}\n" + "\n".join(comments),
            }
        )
    (HERE / "requests.json").write_text(
        json.dumps(requests, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for r in requests:
        print(r["id"], r["source"])


if __name__ == "__main__":
    main()
