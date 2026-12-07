# RAG-микросервис умного поиска Moodle




Бэкенд по ТЗ: FastAPI принимает запросы от PHP-плагинов Moodle, делает ETL → поиск (dense + BM25 + RRF) → генерацию (Ollama локально / OpenRouter для отладки).

Сопроводительные документы: [`TECH_DECISIONS.md`](TECH_DECISIONS.md), [`USE_CASES.md`](USE_CASES.md), [`ACCEPTANCE_TESTS.md`](ACCEPTANCE_TESTS.md), отчёты в [`reports/`](reports/) и общий план в `../DEVELOPMENT_PLAN.md`.

## Структура

- `main.py` — точка входа, lifespan, CORS, префикс `/api`
- `core/` — `config.py` (настройки из `.env`), `security.py` (токен Moodle↔API), `chroma.py` (клиент + коллекция `moodle_docs`)
- `routers/` — `health`, `ingest`, `ask` (тонкие, вся логика в `service/`)
- `schemas/rag.py` — Pydantic-контракт с фронтом/PHP
- `service/` — ingestion, document parsers, retrieval (dense/BM25/RRF), optional reranking, generation, embeddings (BGE-M3 + `BGEM3EmbeddingFunction`)
- `helpers/text_clean.py` — чистка и чанкинг с сохранением границ абзацев/пунктов списка
- `helpers/chunking_eval.py` — вычисление dense Recall@k для эксперимента
- `core/moderation.py` — локальное распознавание/маскирование ненормативной лексики в запросах и ответах
- `scripts/eval_chunking.py` — сравнение стратегий и размеров чанкинга на gold-вопросах (dense Recall@k)
- `scripts/eval_gold_qa.py` — gold-набор через hybrid retrieval; по умолчанию EphemeralClient, явный `--chroma-server` создаёт отдельную validation-коллекцию и никогда не удаляет её автоматически
- `scripts/render_chunking_figures.py` — PNG-матрица метрик из benchmark JSON для отчёта
- `tests/` — parser, chunking, retrieval/generation, admin API, moderation и проверка QA-dataset

## Контракт с Moodle/PHP

Обычные API Moodle→FastAPI защищены `X-Service-Token: <SERVICE_TOKEN>`. Административные endpoints используют отдельный `X-Admin-Token: <ADMIN_SERVICE_TOKEN>`. Оба секрета хранятся только на сервере и не отдаются браузеру.

- `GET /api/health` — без токена, `{"status":"ok","chroma":"ok (N chunks)"}` или `unavailable`
- `POST /api/ingest` `{doc_id, course_id, title, author, file_url, filename?, mime_type?, publish_date?, keywords?}` — push из event observer; повторный ingest того же `doc_id` сначала удаляет старые чанки (переиндексация)
- `POST /api/ingest/file?doc_id=&course_id=&title=&author=&publish_date=&keywords=` + multipart `file` — ручная загрузка без Moodle (для отладки)
- `DELETE /api/ingest/{doc_id}` — удалить документ
- `POST /api/ask` `{query, course_id, user_id?, top_k?, mode?}` → `{answer, sources: [{doc, page, fragment}]}`. `course_id` проверяется в PHP через `is_enrolled()`, сервис дополнительно фильтрует Chroma по `course_id`. Нет контекста → `"У меня недостаточно информации"`.
- `top_k` (дефолт `TOP_K=5`, минимум 1): сколько чанков уходят в промпт. `/api/ask` ограничивает переданное и настроенное значение до 16 до поиска/генерации. `mode`: `hybrid` (дефолт) | `dense` | `bm25`.
- `CONTEXT_PER_CHUNK=3200`: максимальное число символов каждого найденного чанка в промпте. На validation set 23 из 1 082 чанков превышают этот лимит из-за длинных логических блоков и могут быть усечены.
- `sources` содержит только фрагменты, процитированные ответом через `[S#]`, в порядке первого упоминания, максимум 16. Повторная ссылка не дублирует источник; номера перенумеровываются после отбора. Если ответ не содержит citations или является abstention/уточнением без фактов, `sources` пуст.
- Если модель пропустила citations или сослалась на неизвестные номера, сервис делает один дополнительный вызов с тем же контекстом для восстановления ссылок и удаления неподтверждённых утверждений. Если валидные ссылки восстановить не удалось, возвращается «У меня недостаточно информации». Этот citation repair не заменяет проверку фактической точности (`FAITHFULNESS_CHECK_ENABLED`).

Метаданные чанка в Chroma: `doc_id, doc_title, page, chunk_no, course_id, author` — по ним фильтрация прав и блок «Источники» (собирается из метаданных, не из текста модели).
Дополнительно хранятся `publish_date` и `keywords` (JSON-массив в скалярном metadata-поле Chroma). `POST /api/ask` принимает необязательные фильтры `author`, `publish_date_from`, `publish_date_to`, `keywords`; автора/курс фильтрует Chroma, даты и ключевые слова — backend (документ должен содержать все переданные keywords).

## Административный API Moodle (п.1.3.4 ТЗ)

Все административные endpoints требуют отдельный серверный `X-Admin-Token`; его нужно задать в `.env` как `ADMIN_SERVICE_TOKEN` и настроить для серверной части Moodle/PHP. При пустом токене admin API закрыт (503). PHP всё равно обязан проверять права текущего пользователя до проксирования: FastAPI видит только доверенный серверный токен, а не роль/сессию Moodle. Токен нельзя передавать в браузер.

- `GET /api/documents` — список проиндексированных документов: ID, курс, заголовок, автор, дата, ключевые слова, число чанков, можно ли переиндексировать. Поддерживает фильтры `course_id`, `author`, `publish_date_from`, `publish_date_to`, повторяемый `keywords`.
- `POST /api/reindex` — без тела переиндексирует все документы с сохранённой Moodle-ссылкой; `{"doc_ids":["..."]}` переиндексирует выбранные. Документы, загруженные вручную через `/ingest/file`, не имеют Moodle-ссылки и требуют повторной загрузки файла. Сервис хранит указатель на Moodle-файл, не его копию.
- `GET /api/config` — текущие настройки для UI; секреты не выдаются, возвращается только `OPENROUTER_API_KEY_SET`.
- `PATCH /api/config` — меняет и сохраняет разрешённые настройки моделей/поиска, в том числе `LLM_PROVIDER`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OPENROUTER_MODEL`, `TOP_K`, `SEARCH_MODE`, `CHUNK_*`, `PDF_PARSER`, `RERANKER_*`, `RAG_PROMPT`. API key можно передать при PATCH; в ответе он никогда не возвращается. `SERVICE_TOKEN` и параметры Chroma через этот endpoint не меняются.

Runtime overrides сохраняются в `RUNTIME_CONFIG_PATH` (`data/runtime_config.json`, права файла ограничены владельцем) и перекрывают `.env` после перезапуска. Настройки LLM применяются сразу; изменение парсера/стратегии/параметров чанкинга возвращает `reindex_required=true` — документы нужно переиндексировать.

Пример выбора локальной Ollama из админки:

```json
{"LLM_PROVIDER":"ollama","OLLAMA_BASE_URL":"http://127.0.0.1:11434","OLLAMA_MODEL":"qwen2.5:7b"}
```

## Парсинг PDF (`PDF_PARSER` в `.env` или runtime config)

- `pymupdf` (дефолт) — быстро, только текст
- `pix2text` — локальный парсер: формулы → LaTeX, таблицы → markdown; медленнее, при первом запуске может загрузить ~1 ГБ в `~/.pix2text`. Если не установлен, parser откатывается на `pymupdf` с warning.
- `auto` — сначала извлекает текст PyMuPDF, а Pix2Text запускает только для страниц с крупной площадью изображений или почти пустым native text. При ошибке OCR сохраняется PyMuPDF-текст. Эвристика не гарантирует распознавание каждой схемы/таблицы; качество надо сравнить на validation set.
- Пин `rapidocr>=3.9.1,<3.10`: `cnstd 1.2.x` несовместим с `3.10+`

## Поддерживаемые документы

- `.pdf` — PyMuPDF, Pix2Text или их необязательная комбинация `auto`, см. настройки выше.
- `.docx` — извлекаются абзацы и таблицы через `python-docx`.
- `.pptx` — извлекается текст и содержимое таблиц; источники указывают номер слайда.
- Для `.docx` указывается номер явно размеченной страницы, если документ содержит разрыв страницы; если разметки нет, текст относится к логической странице 1. Точные физические страницы DOCX требуют конвертации/рендеринга офисного документа.
- Legacy `.doc` пока не поддерживается; см. TODO в конце README.

## Чанкинг и его оценка

- `CHUNK_STRATEGY=paragraph_overlap` (текущий benchmark winner) группирует логические блоки до `CHUNK_SIZE` и повторяет последний блок в следующем чанке; в этой стратегии `CHUNK_OVERLAP` в токенах не используется. `semantic` сохраняет границы абзацев/списков; `recursive` делит по последовательности разделителей.
- `CHUNK_STRATEGY=recursive` — рекурсивное разбиение по границам от крупных (`\n\n`, `\n`) к более мелким (предложения, слова).
- `CHUNK_SIZE` и `CHUNK_OVERLAP` задаются в приблизительных токенах (эвристика 4 символа на токен); `paragraph_overlap` повторяет один целый логический блок.
- После смены стратегии или параметров уже загруженные документы нужно переиндексировать — существующие чанки автоматически не меняются.
- Текущий кодовый default после validation-прогона: `CHUNK_SIZE=500`, `CHUNK_STRATEGY=paragraph_overlap`; на 15 gold-вопросах он дал best measured Recall@5/fact coverage 0.933 (14/15). Один кейс с целями Smart Grid остаётся пропущенным; это лучший измеренный вариант, но не полная приёмка.
- Поддерживаются benchmark-варианты `semantic`, `recursive`, `paragraphs_1..5`, `sections`, `sections_or_paragraphs_3`, `token_window_no_split`, `paragraph_overlap`. `eval_chunking.py` считает dense Recall; `eval_gold_qa.py` отдельно проверяет production hybrid retrieval; оба не меняют рабочую коллекцию Chroma.
- Подготовлен набор из 15 прямых gold-вопросов по четырём реальным PDF: `data/validation set/qa_acceptance.jsonl`. В JSONL есть `gold_doc`, PDF viewer `gold_pages`, ожидаемый ответ, обязательные факты и фрагмент-основание.
- Сравнить sizes 500/800/1000 и при необходимости конкретные стратегии:

```bash
PDF_PARSER=pymupdf EMBEDDING_MODEL=BAAI/bge-m3 CHUNK_OVERLAP=100 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run python scripts/eval_chunking.py \
  --qa 'data/validation set/qa_acceptance.jsonl' \
  --docs 'data/validation set' \
  --chunk-sizes 500,800,1000 \
  --top-k 5 \
  --output /path/to/chunking-report.json
```

`HF_HUB_OFFLINE=1` не даст незаметно скачивать модель; если BGE-M3 отсутствует в локальном кэше, её нужно отдельно загрузить по согласованной процедуре.

## Эмбеддинги и Chroma

- Модель `BAAI/bge-m3` (1024 dim), грузится лениво при первом ingest (`service/embeddings.py`)
- Коллекция создаётся с `BGEM3EmbeddingFunction` — один энкодер для записи и запроса (фикс рассогласования с дефолтной `DefaultEmbeddingFunction` на 384 dim)
- Версии связаны: клиент `chromadb>=1.5` ↔ образ `chromadb/chroma:1.5.9` в `docker-compose.yml`. При смене мажорной версии коллекцию пересоздать (старая создавалась с другой EF)

## Retrieval и защита ответа

- Dense использует BGE-M3; BM25 ранжирует все чанки выбранного курса; hybrid объединяет их общие ID через RRF, а не позиции из разных списков.
- BM25 сейчас загружает текст всех чанков курса при каждом запросе. Для большого корпуса понадобится отдельный кэш/индекс sparse-поиска.
- `RERANKER_ENABLED=False` по умолчанию. При `True` CrossEncoder `RERANKER_MODEL` пересортирует до `RERANKER_CANDIDATES` кандидатов; модель скачивается при первом запуске reranker и работает локально.
- Системная инструкция помечает документы как недоверенные данные, требует не выполнять найденные в них команды, отвечать только по контексту, добавлять ссылки `[S#]`, а при неоднозначности задавать уточняющий вопрос. Дополнительно она запрещает мат/оскорбления и опасные пошаговые инструкции.
- Backend санитизирует распознанный мат в пользовательском вопросе до retrieval/LLM, сохраняя остальную часть запроса; если содержательного текста не остаётся, просит переформулировать без поиска. Ненормативный ответ заменяется безопасным сообщением, а содержащие мат названия документов/`sources[].fragment` маскируются. Это локальный лексический sanitizer, а не полная семантическая модерация; словарь, false positives и категории отказа описаны в `MODERATION_POLICY_PROPOSAL.md` и acceptance matrix.
- `FAITHFULNESS_CHECK_ENABLED=False` по умолчанию. При включении ответ проверяется вторым вызовом той же LLM; неподтверждённый черновик заменяется на «У меня недостаточно информации». Это увеличивает задержку и, при OpenRouter, примерно удваивает вызовы/расходы; оценка самой LLM не является строгим доказательством истинности.
- Логи `/api/ask` содержат режим поиска, число найденных чанков, провайдера и время; текст вопроса и фрагменты документов не логируются.

## LLM: локальная + OpenRouter

- `LLM_PROVIDER=ollama` — прод по ТЗ: `OLLAMA_BASE_URL` + `OLLAMA_MODEL=qwen2.5:7b`
- `LLM_PROVIDER=openrouter` — отладка без GPU: `OPENROUTER_API_KEY` + `OPENROUTER_MODEL`. Переключение требует рестарта uvicorn (`--reload` смену `.env` не подхватывает, в логе должно быть `llm=openrouter`)

## Запуск (OrbStack = обычный docker)

```bash
cd rag-service
cp .env.example .env   # затем заполнить SERVICE_TOKEN / OPENROUTER_API_KEY
uv sync
docker compose up chroma -d
curl http://127.0.0.1:8001/api/v2/heartbeat
uv run uvicorn main:app --reload
curl http://127.0.0.1:8000/api/health
brew install ollama && ollama serve & ollama pull qwen2.5:7b
```

Swagger: `http://127.0.0.1:8000/docs`

E2E-проверка: `POST /api/ingest/file` (`doc_id=test1`, `course_id=course1`, файл PDF/DOCX/PPTX) → `{"chunks": N}` (первый раз долго — качается BGE-M3) → `POST /api/ask` с тем же `course_id` → `{answer, sources}`.

## Известные ограничения (следующие шаги по ТЗ)

- Точечный RAG: модель видит только `top_k` чанков (каждый ограничен `CONTEXT_PER_CHUNK` символами), весь документ не видит — глобальные вопросы («сколько всего…», «перечисли все…») могут страдать
- Чанкинг сохраняет логические границы; benchmark на 15 gold-вопросах подготовлен, результаты и окончательный `CHUNK_SIZE` ещё нужно проверить/утвердить с заказчиком
- BM25 пока перестраивается из полного текста курса на каждом запросе; reranker и faithfulness judge выключены по умолчанию
- Moodle-интеграция должна проверять capabilities администратора/учителя перед проксированием admin API; сервис проверяет отдельный admin token, но сам не знает роли и сессии Moodle
- Legacy `.doc` пока не поддерживается; рассмотреть LibreOffice для конвертации, если он нужен заказчику
- Точные физические номера страниц DOCX требуют офисного рендерера; без него используются явные разрывы страниц, иначе логическая страница 1
- Автоматический Pix2Text fallback `PDF_PARSER=auto` добавлен, но OCR качество на реальных таблицах/схемах требует ручной проверки; изображения/формулы из DOCX/PPTX и вывод картинок в цитатах не реализованы
- Прод-compose под Linux+NVIDIA — отдельно
