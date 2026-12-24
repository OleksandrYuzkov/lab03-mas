"""Граф проти координатора: 3 запити, по 3 повтори.

uv run python -m eval.compare_coordinator   -> eval/coordinator.csv
"""

import asyncio
import csv
import json
from pathlib import Path

from run_cli import run_once

HERE = Path(__file__).parent


async def compare(team, coordinator, requests, repeats: int = 3, pause: float = 5.0):
    rows = []
    for item in requests:
        for system, agent in (("graph", team), ("coordinator", coordinator)):
            for n in range(1, repeats + 1):
                result = await run_once(agent, item["request"])
                row = {
                    "id": item["id"],
                    "system": system,
                    "repeat": n,
                    "agents": "+".join(sorted(result["llm_calls"])),
                    "llm_calls": sum(result["llm_calls"].values()),
                    "tokens": sum(result["tokens"].values()),
                    "seconds": result["seconds"],
                }
                rows.append(row)
                print(row, flush=True)
                await asyncio.sleep(pause)
    return rows


def main() -> None:
    from app.agent import build_workflow, default_model
    from app.coordinator import build_coordinator

    model = default_model()
    requests = json.loads((HERE / "requests.json").read_text(encoding="utf-8"))[:3]
    rows = asyncio.run(
        compare(build_workflow(model), build_coordinator(model), requests)
    )
    with open(HERE / "coordinator.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
