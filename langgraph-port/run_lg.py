"""Запуск LangGraph-версії: uv run python run_lg.py ../comment-team/examples/r2.txt"""

import os
import sys
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

from lg_team.graph import build_graph, gemini_llm

load_dotenv("../comment-team/.env")


def main() -> None:
    calls = Counter()
    graph = build_graph(gemini_llm(os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"), calls))
    started = time.perf_counter()
    state = graph.invoke({"request": Path(sys.argv[1]).read_text(encoding="utf-8")})
    print(state.get("report", "запит відхилено"))
    print("\ntrace:", " | ".join(state["trace"]))
    print(f"[langgraph] LLM calls: {dict(calls)}, time: {time.perf_counter() - started:.2f} s")


if __name__ == "__main__":
    main()
