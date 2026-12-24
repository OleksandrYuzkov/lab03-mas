# comment-team

Мультиагентна система «Аналіз коментарів під відео» на Google ADK 2.x (граф Workflow).
Лабораторна робота 3 з дисципліни «Штучний інтелект у програмній інженерії».

На вхід система отримує коментарі глядачів до одного відео (необов'язковий перший рядок
`Відео: <назва>`, далі по одному коментарю в рядку, від 3 до 40 коментарів). На виході
вона дає звіт для автора відео: статистику категорій і тональності, теми обговорення,
ключові висновки з посиланнями на номери коментарів, рекомендації і список порушень.

## Граф

```
START -> intake -(reject)-> reject
           |ok
        classifier -> labels_check -(fix, до 2 спроб)-> classifier
                          |ok
              +-----------+-----------+-------------------+
         topic_analyst          moderator          [researcher, --kb]
              +-----------+-----------+-------------------+
                       analysis (JoinNode)
                          |
                       writer -> digest_check -(fix)-> writer
                                     |ok
                                  editor -> gate -(revise, до 3 чернеток)-> writer
                                              |publish
                                     [human_review, --human] -(hold)-> hold
                                              |
                                           publish
```

| Вузол | Тип | Вихідна схема | Ключ стану |
|---|---|---|---|
| intake | функція | - | comments, comments_text |
| classifier | LLM | Labels | labels |
| labels_check | функція | - | label_tries, label_feedback |
| topic_analyst | LLM | Topics | topics |
| moderator | LLM | Moderation | moderation |
| analysis | JoinNode | - | - |
| writer | LLM | Digest | digest |
| digest_check | функція | - | drafts, feedback |
| editor | LLM | Verdict | verdict |
| gate | функція | - | stop_reason |
| publish | функція | - | report |

## Запуск

```bash
uv sync
cp .env.example .env              # вписати GEMINI_API_KEY
uv run pytest tests -q            # 19 тестів без звернень до API
uv run python run_cli.py examples/r2.txt
uv run python run_cli.py examples/r2.txt --human     # підтвердження людини
uv run python run_cli.py examples/r4.txt --kb        # агент-дослідник з базою знань ЛР 2
uv run python run_cli.py examples/r1.txt --mode solo # один агент
agents-cli playground
```

Експеримент і порівняння:

```bash
uv run python -m eval.make_requests        # 5 наборів справжніх коментарів
uv run python -m eval.run_experiment       # команда і один агент -> eval/results.csv
uv run python -m eval.compare_coordinator  # граф і координатор -> eval/coordinator.csv
```

## Дані

Набори `examples/r1.txt` - `r5.txt` складено з публічних коментарів YouTube, зібраних для
кваліфікаційної роботи. Автори і @згадки видалені, коментарі з телефонами та e-mail
виключені.

## Структура

- `app/schemas.py` - контракти даних Pydantic
- `app/agents.py` - п'ять LLM-агентів, `build_agents(model)`
- `app/nodes.py` - детерміновані вузли і перевірки
- `app/agent.py` - граф, `build_workflow(model, with_kb, with_human)`
- `app/human.py`, `app/research.py` - людина в циклі і агент-дослідник
- `app/baseline.py`, `app/coordinator.py` - один агент і координатор з експертами
- `tests/` - підмінна модель `ScriptedLlm` і тести
- `eval/` - експеримент, сліпа оцінка, порівняння з координатором
- `../langgraph-port` - та сама система на LangGraph
