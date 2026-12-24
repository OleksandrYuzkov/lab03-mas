"""Експеримент: команда агентів проти одного агента на тих самих запитах.

uv run python -m eval.run_experiment          -> eval/results.csv, eval/blind/
"""

import asyncio
import csv
import json
import random
from pathlib import Path

from app.baseline import solo_input, solo_state
from app.nodes import digest_issues, hidden_ids, label_issues, render_report
from run_cli import run_once

HERE = Path(__file__).parent


def metrics(state: dict, result: dict) -> dict:
    total = len(state.get("comments", []))
    labels = state.get("labels") or {}
    digest = state.get("digest") or {}
    violations = (state.get("moderation") or {}).get("violations", [])
    return {
        "comments": total,
        "label_issues": len(label_issues(labels, total)),
        "topics": len((state.get("topics") or {}).get("topics", [])),
        "violations": len(violations),
        "high": sum(1 for v in violations if v.get("severity") == "high"),
        "key_points": len(digest.get("key_points", [])),
        "digest_issues": len(digest_issues(digest, total, hidden_ids(state))),
        "drafts": state.get("drafts", 1),
        "stop_reason": state.get("stop_reason", "single call"),
        "llm_calls": sum(result["llm_calls"].values()),
        "tokens": sum(result["tokens"].values()),
        "seconds": result["seconds"],
    }


def blind_report(state: dict) -> str:
    report = render_report(state)
    return report.split("\n## Рішення")[0]


async def experiment(team, solo, requests: list[dict], pause: float = 8.0):
    """Кожен результат одразу дописується в runs.jsonl; повторний запуск пропускає готові."""
    log = HERE / "runs.jsonl"
    done = {}
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            done[(item["row"]["id"], item["row"]["system"])] = item
    for item in requests:
        for system, agent in (("team", team), ("solo", solo)):
            if (item["id"], system) in done:
                continue
            sent = solo_input(item["request"]) if system == "solo" else item["request"]
            result = await run_once(agent, sent)
            state = result["state"]
            if system == "solo":
                state = solo_state(state, item["request"])
            row = {"id": item["id"], "system": system, **metrics(state, result)}
            record = {
                "row": row,
                "report": blind_report(state),
                "calls": result["llm_calls"],
                "trace": result["trace"],
                "state": state,
            }
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            done[(item["id"], system)] = record
            print(row, flush=True)
            await asyncio.sleep(pause)
    records = [done[(i["id"], s)] for i in requests for s in ("team", "solo")]
    return [r["row"] for r in records], [
        (r["row"]["id"], r["row"]["system"], r["report"]) for r in records
    ]


def save_blind(reports: list[tuple[str, str, str]], seed: int = 3) -> None:
    out = HERE / "blind"
    out.mkdir(exist_ok=True)
    order = list(range(len(reports)))
    random.Random(seed).shuffle(order)
    key = {}
    for n, i in enumerate(order, 1):
        rid, system, text = reports[i]
        (out / f"report_{n:02d}.md").write_text(
            f"Запит {rid}\n\n{text}\n", encoding="utf-8"
        )
        key[f"report_{n:02d}"] = system
    (HERE / "blind_key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")


def main() -> None:
    from app.agent import build_workflow, default_model
    from app.baseline import build_solo_agent

    model = default_model()
    requests = json.loads((HERE / "requests.json").read_text(encoding="utf-8"))
    rows, reports = asyncio.run(
        experiment(build_workflow(model), build_solo_agent(model), requests)
    )
    with open(HERE / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    save_blind(reports)


if __name__ == "__main__":
    main()
