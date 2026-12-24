"""Запуск системи з термінала зі збереженням звіту і трасування.

uv run python run_cli.py comments.txt [--mode team|solo|coordinator]
"""

import argparse
import asyncio
import json
import time
from collections import defaultdict
from pathlib import Path

from google.adk import Workflow
from google.adk.runners import InMemoryRunner
from google.genai import types

APP_NAME = "comment_team"
REQUEST_INPUT = "adk_request_input"


async def run_once(agent, request: str, answer=None) -> dict:
    """Виконує граф або агента; answer(запит) відповідає на запити людського вводу."""
    runner = InMemoryRunner(agent=agent, app_name=APP_NAME)
    session = await runner.session_service.create_session(
        app_name=APP_NAME, user_id="student"
    )
    trace, calls, tokens = [], defaultdict(int), defaultdict(int)
    started = time.perf_counter()
    message = types.Content(role="user", parts=[types.Part(text=request)])
    while message is not None:
        pending = []
        async for event in runner.run_async(
            user_id="student", session_id=session.id, new_message=message
        ):
            text = ""
            if event.content and event.content.parts:
                text = "".join(p.text or "" for p in event.content.parts)
            for call in event.get_function_calls():
                if call.name == REQUEST_INPUT:
                    pending.append({"id": call.id, **(call.args or {})})
                    text = f"[людина] {(call.args or {}).get('message', '')}"
            route = event.actions.route if event.actions else None
            from_model = (
                text
                and event.author != "user"
                and not (isinstance(agent, Workflow) and event.author == agent.name)
            )
            if event.usage_metadata or from_model:
                calls[event.author] += 1
            if event.usage_metadata:
                tokens[event.author] += event.usage_metadata.total_token_count or 0
            node = (event.node_info.path or "") if event.node_info else ""
            trace.append(
                {
                    "t": round(time.perf_counter() - started, 2),
                    "author": event.author,
                    "node": node.split("/")[-1],
                    "route": route,
                    "text": text[:300],
                }
            )
        message = None
        if pending and answer:
            parts = [
                types.Part(
                    function_response=types.FunctionResponse(
                        id=item["id"], name=REQUEST_INPUT, response=answer(item)
                    )
                )
                for item in pending
            ]
            message = types.Content(role="user", parts=parts)
    session = await runner.session_service.get_session(
        app_name=APP_NAME, user_id="student", session_id=session.id
    )
    return {
        "state": dict(session.state) if session else {},
        "trace": trace,
        "llm_calls": dict(calls),
        "tokens": dict(tokens),
        "seconds": round(time.perf_counter() - started, 2),
    }


def ask_human(item: dict) -> dict:
    print(f"\n{item.get('message', '')}")
    reply = input("Опублікувати? [так/ні]: ").strip().lower()
    note = input("Коментар (необов'язково): ").strip()
    return {"approve": reply in {"так", "т", "y", "yes"}, "note": note}


def read_request(value: str) -> str:
    path = Path(value)
    return path.read_text(encoding="utf-8") if path.is_file() else value


def main() -> None:
    from app.agent import build_workflow, default_model
    from app.baseline import build_solo_agent, solo_input, solo_state
    from app.coordinator import build_coordinator
    from app.nodes import render_report

    parser = argparse.ArgumentParser()
    parser.add_argument("request", help="файл з коментарями або сам текст")
    parser.add_argument(
        "--mode", choices=["team", "solo", "coordinator"], default="team"
    )
    parser.add_argument(
        "--kb", action="store_true", help="агент-дослідник з базою знань ЛР 2"
    )
    parser.add_argument(
        "--human", action="store_true", help="підтвердження людини для ризикових звітів"
    )
    args = parser.parse_args()

    builders = {
        "team": build_workflow,
        "solo": build_solo_agent,
        "coordinator": build_coordinator,
    }
    flags = (
        {"with_kb": args.kb, "with_human": args.human} if args.mode == "team" else {}
    )
    agent = builders[args.mode](default_model(), **flags)
    request = read_request(args.request)
    sent = solo_input(request) if args.mode == "solo" else request
    result = asyncio.run(run_once(agent, sent, answer=ask_human))

    if args.mode == "coordinator":
        for step in result["trace"]:
            print(f"{step['t']:>6}s  {step['author']:<20} {step['text'][:90]!r}")
        report = result["trace"][-1]["text"] if result["trace"] else ""
    else:
        state = result["state"]
        if args.mode == "solo":
            state = solo_state(state, request)
        report = state.get("report") or render_report(state)
        print(report)
        for step in result["trace"]:
            print(f"  {step['author']:<14} {step['node']:<18} {step['route'] or '-'}")
    print(
        f"\n[{args.mode}] LLM calls: {result['llm_calls']}, "
        f"tokens: {sum(result['tokens'].values())}, time: {result['seconds']} s"
    )

    out = Path("runs") / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.mode}_report.md").write_text(report, encoding="utf-8")
    (out / f"{args.mode}_trace.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
