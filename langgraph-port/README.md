# langgraph-port

Перенесення системи comment-team у LangGraph (просунуте завдання 15).
Ключ і модель читаються з `../comment-team/.env`.

```bash
uv sync
uv run pytest -v
uv run python run_lg.py ../comment-team/examples/r2.txt
```
