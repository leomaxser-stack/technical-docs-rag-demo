# Technical document RAG assistant

[Leer en español](README.md)

This public repository is a portfolio demo that reproduces a real technical specification assistant designed and tested for an industrial manufacturer and distributor of technical components. The company's technical archive holds 500 or more PDFs across datasheets, shop drawings, multi-product catalogs, and blank forms. An internal 50-page pilot (43 technical PDFs) validated the architecture against locked, human-verified answer keys. To protect company confidentiality, this repository contains zero real company files. It replaces all proprietary data with a 100% synthetic fictional dataset called NovaSeal Industrial (15 documents, 16 pages, and 155 extracted records). The assistant runs offline in plain Python and SQLite FTS5 with deterministic verification guardrails and zero API keys. It also supports optional live Large Language Model (LLM) calls under Zero Data Retention (ZDR, a provider policy that does not store or train on your prompts).

Jump to a section:

- [Part 1. Overview for recruiters and non-technical readers](#part-1-overview-for-recruiters-and-non-technical-readers)
- [Part 2. Technical architecture for engineers and managers](#part-2-technical-architecture-for-engineers-and-managers)
- [Quickstart](#quickstart)

## Part 1. Overview for recruiters and non-technical readers

This section explains the business problem, the core design, the live interface, and the measured pilot results in plain English.

### The business problem

This architecture solves a daily workflow problem at an industrial manufacturer and distributor of technical components. The company's technical archive holds 500 or more messy PDF files that mix single-page datasheets, shop drawings, multi-product catalogs, and blank intake forms. An internal 50-page pilot (43 technical PDFs) validated the system against locked, human-verified answer keys. To protect company confidentiality, this public demo contains zero real company files and uses the fictional NovaSeal Industrial dataset instead.

Real technical archives carry several daily hazards. A single page can list two contradictory values for the same part. Older revisions sit beside newer releases. Some sheets report degrees Celsius (`°C`) while others report degrees Fahrenheit (`°F`). Users misspell customer names, and confidential documents are restricted to Engineering staff.

Standard chatbots handle these archives poorly. They guess missing numbers, pull restricted files into general searches, or convert units silently and introduce rounding errors.

### AI as researcher, Python and SQLite as security guard

This project uses RAG (Retrieval-Augmented Generation). In a RAG system, code searches a private document index first and sends only matching facts to an AI model so the model answers from real records instead of memory.

The assistant queries SQLite (a self-contained relational database stored in one local file) and FTS5 (Full-Text Search version 5, SQLite's built-in engine for fast word and prefix matching). The AI model accesses the database through tool calling, a structured loop where the model asks the server to run fixed search functions and waits for real rows before writing an answer. Every verification step runs as a deterministic guardrail, meaning fixed Python code that returns the exact same pass or fail decision on the same inputs without asking another AI model for an opinion.

The split of responsibilities stays strict:

- The AI model never sees restricted files and never writes database queries. It can only call 5 fixed read-only search tools.
- Python and SQLite enforce every permission rule on every database query and file request.
- Python checks every cited record ID and every number against the current turn's tool outputs before text reaches the screen.
- Python removes any URLs or file paths the model writes, attaches document warnings automatically, and generates all clickable PDF and page-preview links.

### Live interface examples

All four screenshots below come from the live web application running locally on the 100% synthetic NovaSeal Industrial dataset.

#### Vague use-case search with mixed units and live tool trace

An open question ("We need a food-grade belt for a hot bakery line") triggers 3 search rounds across 5 tool calls. The assistant returns all 3 matching NovaSeal belts (`NSB-210` in `°C`, `NSB-145` in `°C`, and `NSB-400F` in `°F` left unconverted). The response card shows the emerald **Verified** badge, 9 verified records, clickable source buttons, and the expanded tool-call trace.

![Vague bakery belt query showing three matching NovaSeal belts with Fahrenheit left unconverted and a three-round tool trace](docs/images/01-vague-bakery-query.png)

#### Conflicting sheet values and role-scoped older-revision warnings

On gasket `NSG-704`, Python attaches a red **CONFLICT** warning for both Material (`EPDM Rubber` vs `Viton Fluoroelastomer`) and Color (`Black` vs `Rust Brown`). The answer lists both entries side by side without picking a winner. On shaft seal `8810400215`, Python compares dates across visible pages and attaches an **OLDER REVISION** banner to `Rev A` pointing to `Rev B` (`2025-09-22`). Under the **General** role, `Rev B` shows no older-revision banner because `Rev C Prototype` is restricted to **Engineering**.

![Conflict warning for gasket NSG-704 and older-revision warning for shaft seal 8810400215 with source links](docs/images/02-conflict-and-older-version.png)

#### Typo clarification and verified follow-up turn

When a user asks about the misspelled customer `"Hearthston Bakery"`, the assistant runs `suggest_similar`. It returns a **Clarify** card asking `"Did you mean Hearthstone Bakery Co.?"` with 0 record rows and zero leaked specifications. When the user replies `"Yes"`, the assistant uses 1 memory turn to resolve the customer name. It then runs fresh `search_pages` and `get_page_records` tool calls and returns 13 verified records for `NSB-210` and `NSB-145`.

![Typo clarification for Hearthston Bakery followed by a Yes confirmation answered using one memory turn and fresh tool calls](docs/images/03-typo-clarification-followup.png)

#### Role switch, server memory wipe, and restricted document unlock

Switching the role selector from **General** (13 of 16 pages visible) to **Engineering** (all 16 pages visible) wipes server-side memory (`Memory turns used: 0`) and rotates the conversation ID. The Engineering role then unlocks restricted specification `NSX-900-PRO` (`Prototype Aramid Expansion Joint` for `Apex Defense Dynamics`).

![Role switched to Engineering resetting server memory and unlocking restricted specification NSX-900-PRO](docs/images/04-role-switch-engineering.png)

### Step-by-step walkthrough of the hot bakery belt question

The table below traces every step the server runs for `"We need a food-grade belt for a hot bakery line"` under the **General** role.

| Step | Action | Output |
| --- | --- | --- |
| Round 1 | Call `search_values(value="bakery")` and `search_pages(text="belt")`. | Returns 6 value hits and 5 belt pages visible to **General**. |
| Round 2 | Call `search_values(property="operating temperature", page_ids=["a1010001-p1", "a1010002-p1", "a1010003-p1", "a1010004-p1", "e5050002-p1"])` and `search_values(value="FDA")`. | Returns 4 operating temperature records across candidate pages and 3 FDA food-contact records, including `F.D.A.` matched after dotted-acronym normalization. |
| Round 3 | Call `get_page_records(page_ids=["a1010001-p1", "a1010002-p1", "a1010003-p1"], properties=["application", "food grade", "operating temperature"])`. | Returns 21 verified records across the 3 matching bakery belt sheets, including `-40 to 425 °F` on `NSB-400F`. |
| Python verification | Check fresh per-turn `Evidence`, strip links, and assemble metadata. | Confirms every cited `record_id` came from this turn, confirms every number (`140`, `180`, `125`, `150`, `40`, `425`, `21`, `177.2600`, and product code digits) exists in tool outputs, removes any URLs, loads warnings for cited pages only, and generates `/files/` and `/pages/` links. |
| Web UI output | Render JSON response in the browser. | Displays the emerald **Verified** badge, all 3 belts with `°F` left unconverted, a 9-row verified records table, 3 PDF and page-preview source buttons, and the expandable tool-call trace. |

### Private-pilot benchmark highlights

The measured figures below come from a separate private 50-page internal pilot (43 technical PDFs) built for an anonymous industrial manufacturer and distributor of technical components and evaluated against locked, human-verified answer keys. This public repository contains no private files and runs on 100% synthetic NovaSeal Industrial data.

| Metric | Earlier two-call baseline | Multi-round tool architecture |
| --- | --- | --- |
| Locked regression set (Q01 to Q30) | 28 of 30 correct | 28 of 30 correct |
| New business scenarios (B01 to B11) | Not supported | 11 of 11 correct |
| Combined accuracy | 28 of 30 (regression set only) | 39 of 41 correct |
| Restricted-document leaks | 0 | 0 |
| Raw URLs in answer text | 0 | 0 |
| Median latency per question | 3.4 s | 5.0 s |
| Average cost per question | $0.0028 | $0.0048 |

The 2 misses on Q01 to Q30 came from external limits. One miss was a provider content-filter block on a prompt-injection trap. The second miss was a pair of handwritten numbers that the upstream extractor did not capture.

The 11 new scenarios (B01 to B11) tested customer filters, dimensions, drawing reuse, multi-condition filters, comparisons, counts, and spelling typos. Total evaluation spend was $0.2032 under a $0.50 cap. Live UI test spend was $0.0501 under a $0.15 cap.

### Role and attribution

Architecture, permission model, data-quality rules, evaluation scenarios, and live testing by Leonardo; implemented with generative AI coding tools.

## Part 2. Technical architecture for engineers and managers

This section documents the indexing pipeline, live request loop, SQLite schema, security boundaries, 5 read-only tools, verification invariants, and engineering tradeoffs.

### Architecture diagrams

#### Offline extraction and SQLite FTS5 indexing pipeline

```mermaid
flowchart TD
    Cfg["corpus_config.json (roles, curation, paths)"] --> Loader["rag_demo/corpus.py load_corpus()"]
    Sel["selection.json (pages, PDFs, PNG renders)"] --> Loader
    Ext["Extractor JSON files (results/extractor/run1/*.json)"] --> Loader
    Loader --> Norm["normalize(), code_key(), parse_dates()"]
    Norm --> Flags["static_flags() and role-scoped older_version()"]
    Flags --> Build["rag_demo/store.py build_database()"]
    Build --> Tmp["Write demo.sqlite.tmp (core tables, visible, warnings, FTS5)"]
    Tmp --> Swap["Atomic os.replace() to data/demo.sqlite"]
    Swap --> Store["Store opened read-only via SQLite URI (?mode=ro)"]
```

#### Live multi-round tool-calling and deterministic verification loop

```mermaid
sequenceDiagram
    participant B as Browser
    participant W as HTTP Server (web.py)
    participant A as Assistant (chat.py)
    participant S as Store (SQLite ?mode=ro)
    participant M as Model (Demo or Live ZDR)

    B->>W: POST /api/chat (cookie, X-Demo-Token, JSON)
    W->>W: Check Host, Origin, CSRF token, 32 KB cap, JSON allowlist
    W->>A: ask(session_id, conversation_id, question)
    A->>A: Verify conversation_id and snapshot 5-turn history
    alt 10-digit numeric item code in question
        A->>S: visible_item_codes(role, codes)
        S-->>A: Empty set if missing or restricted
        A-->>W: status="not_found" (0 model calls)
    end
    loop Up to 5 tool rounds (max 6 calls per round)
        A->>M: step(messages, TOOLS, final=False)
        M-->>A: Tool calls or structured JSON answer
        opt Model requested tools
            A->>S: run_tool() against role-scoped SQLite queries
            S-->>A: Rows recorded in fresh Evidence
        end
    end
    opt Final structured answer not yet returned
        A->>M: step(messages, TOOLS, final=True, tool_choice="none")
        M-->>A: Strict ANSWER_SCHEMA JSON
    end
    A->>A: Verify record_ids and unverified_numbers(), strip_links()
    A->>S: warnings(role, cited_page_ids)
    S-->>A: Cited-page warnings
    A->>A: Build /files/ and /pages/ links, re-check conversation_id, update deque(maxlen=5)
    A-->>W: Verified Reply.as_json() (Reply.hidden omitted)
    W-->>B: 200 JSON (Cache-Control: no-store, nonce CSP)
```

### Database schema and permission boundary

`build_database()` in `rag_demo/store.py` creates seven regular SQLite tables and two FTS5 virtual tables inside `data/demo.sqlite`:

- `meta` stores the corpus label, schema version (`1`), and aggregate document, page, and record counts.
- `documents` stores one row per source PDF (`id`, `file_name`, `pdf_path`, `doc_type`, `restricted`).
- `pages` stores page metadata (`id`, `document_id`, `position`, `physical_page`, `image_path`, `product_code`, `product_title`, `material`, `description`, `identity_note`, `customer`, `seller`). It also stores normalized grouping keys (`material_key`, `customer_key`, `seller_key`) and example record ID pointers (`material_record_id`, `customer_record_id`, `seller_record_id`).
- `records` stores document-level (`:d1` to `:d4`) and extracted value (`:v1` to `:vN`) rows with `product_code`, `property`, `value`, `unit`, `tolerance`, `conditions`, `status`, `note`, and `origin`.
- `page_codes` is a `WITHOUT ROWID` lookup table indexed on `code_key`. It maps every page-level and record-level product code (including multi-product catalog pages) to an uppercase alphanumeric key.
- `visible` is a `WITHOUT ROWID` access-control table listing every `(role, page_id)` pair a role may read.
- `warnings` stores precomputed per-role warnings (`draft`, `blank_form`, `conflict`, and role-scoped `older_version`), indexed on `(role, page_id, position)`.
- `page_search` and `record_search` are FTS5 virtual tables using `tokenize = "unicode61 remove_diacritics 2"`.

Before indexing and querying, `corpus.normalize()` strips Unicode combining marks via NFKD decomposition, lowercases text, collapses dotted acronyms (`F.D.A.` becomes `fda`), and replaces non-alphanumeric separators with spaces. `store.fts_terms()` quotes every search token into a safe FTS5 `AND` query and adds `*` prefix matching on ASCII alphabetic tokens with 4 or more letters.

Four layered boundaries enforce data isolation:

1. **Database layer.** `Store._connect()` opens SQLite through a read-only URI (`?mode=ro`). Every query in `Store` joins `visible(role, page_id)` with parameterized SQL.
2. **Precheck layer.** `Assistant._answer()` scans each question for 10-digit numeric item codes (`(?<!\d)\d{10}(?!\d)`) before calling any model. If `store.visible_item_codes(role, item_codes)` returns empty, the assistant returns `status="not_found"` with zero model calls. A restricted code like `8890550099` returns the exact same payload as a nonexistent code under the `general` role.
3. **Asset layer.** `GET /files/<doc_id>.pdf` and `GET /pages/<page_id>.png` validate strict hex ID patterns and re-check `visible` against the active session role on every request. Unauthenticated, missing, and restricted requests all receive identical `404` JSON responses.
4. **HTTP layer.** `rag_demo/web.py` binds exclusively to `127.0.0.1` loopback and checks exact `Host` and `Origin` headers. It sets an `HttpOnly; SameSite=Strict` session cookie (`demo_session`) and requires a per-process `X-Demo-Token` header checked with `secrets.compare_digest`. That token blocks CSRF (Cross-Site Request Forgery), an attack where another web page tricks a browser into sending unauthorized requests to a local server. Every response sends `Cache-Control: no-store` and a strict CSP (Content Security Policy), a browser header that controls allowed scripts, images, and connections. The policy injects a per-process script nonce and sets `default-src 'none'`, `frame-ancestors 'none'`, `base-uri 'none'`, and `form-action 'none'`. `POST` handlers accept only exact JSON key allowlists (`{"role"}` on `/api/role` and `{"conversation_id", "question"}` on `/api/chat`), so client-sent `history` or `role` fields on `/api/chat` fail immediately. Request bodies are capped at 32 KB (`32768` bytes), questions are capped at `2000` characters, `Transfer-Encoding` and non-standard JSON constants (`NaN`, `Infinity`) are rejected, and `log_message` is a no-op so queries never reach server logs.

### The 5 read-only tools

Every tool is defined declaratively in `rag_demo/tools.py` with strict JSON Schema validation (`additionalProperties: false`). Invalid arguments return a structured `{"error": ...}` JSON payload to the model instead of crashing the turn.

| Tool | Inputs | Purpose | Safety constraints |
| --- | --- | --- | --- |
| `search_pages` | `text`, `customer`, `seller`, `material`, `code`, `doc_type`, `limit` (1 to 25, default 10) | Locate role-visible pages using FTS5 keywords, exact numeric or partial alphanumeric codes, metadata filters, or document type. | Requires at least one searchable filter. Numeric-only codes match `page_codes` exactly. Joins `visible`, truncates descriptions to 200 characters, and returns warning kind names only. |
| `search_values` | `property`, `value`, `page_ids` (1 to 50), `doc_type`, `limit` (1 to 50, default 20) | Search extracted technical property and value records across visible pages, optionally filtered to candidate `page_ids` or `doc_type`. | Requires searchable `property` or `value`. Joins `visible` on every row and caps output at 50 records. |
| `get_page_records` | `page_ids` (required, 1 to 5), `properties` (optional, 1 to 10) | Read full page metadata, role-scoped warnings, and extracted records for specific pages, optionally keeping only matching value properties alongside document identity records. | Hard caps of 5 pages per call and `MAX_RECORDS_PER_READ = 120` records total. Joins `visible` and reports missing or restricted IDs identically in `not_found`. |
| `suggest_similar` | `text` (required), `field` (`code`, `material`, `title`, `customer`, `seller`, `property`, `any`, default `any`) | Suggest close spelling matches from role-visible vocabulary when an exact lookup returns no hits. | Rejects queries containing 6 or more consecutive digits (`LONG_DIGITS`) and skips numeric-only codes. Requires similarity score at least `0.75`, capped at 5 suggestions and 3 page IDs each. |
| `count_summary` | `group_by` (required: `material`, `customer`, `seller`, `doc_type`), `top` (1 to 20, default 20) | Return exact SQL `GROUP BY` document and page counts for written variants without LLM arithmetic. | Maps `group_by` through a fixed allowlist (`_GROUP_SPECS`) with no dynamic SQL columns. Joins `visible`, keeps written variants separate, and returns up to 3 `example_record_ids` per group. |

### Deterministic verification and memory invariants

`Assistant` in `rag_demo/chat.py` enforces five invariants on every turn:

- **Fresh per-turn evidence ledger.** Each call to `Assistant._answer()` creates a new `Evidence` object. `tools.walk()` collects text and numeric values from tool payloads into `Evidence.facts`. It explicitly skips `ID_FIELDS` (`page_id`, `record_id`, `page_ids`, `record_ids`, `example_record_ids`, `document_id`) so digits inside opaque IDs cannot whitelist invented measurements.
- **Strict record ID and number checks.** Every ID in the model's `record_ids` list must exist in this turn's `Evidence.records`. `unverified_numbers()` extracts every numeric token from the cleaned prose and normalizes commas and trailing zeros with `Decimal`. It strips known IDs, list markers, valid physical page numbers, and bounded result counts, then verifies every remaining number against `Evidence.facts`, cited counts, and user questions. If any ID or number fails, `Assistant._unverified()` sets `status="unverified"` and stores the rejected text in `Reply.hidden`, which `Reply.as_json()` excludes. The user then sees a fixed safe message plus up to 60 directly retrieved records (`UNVERIFIED_RECORDS`).
- **Asymmetric memory grounding.** Earlier user questions in the 5-turn window are joined into `asked`, so the assistant can repeat numeric constraints the user stated (such as a target temperature or diameter). Numbers and record IDs that appeared only in earlier assistant replies are excluded from `asked` and `Evidence.records`. On follow-up turns, the model must call tools fresh to cite any specification.
- **Cited-page warnings and Python-generated links.** `strip_links()` removes `http://`, `https://`, `www.`, and path-like tokens from model prose. `_warnings()` fetches warnings only for the unique `page_id` values present in displayed records, so unreferenced search hits never add unrelated alerts. `_sources()` and `_format_records()` construct `/files/<document_id>.pdf#page=<physical_page>` and `/pages/<page_id>.png` links in Python.
- **Server-side sliding memory.** Sessions live in server RAM (temporary memory cleared when the process exits) inside an LRU-evicted `OrderedDict` capped at `MAX_SESSIONS = 20`. Each `Session` holds `role`, `conversation_id`, and a `deque(maxlen=5)` of verified plain-text `(question, answer)` pairs. Raw tool JSON and client-supplied history never enter memory. Switching roles or clicking **New conversation** calls `switch_role()`, which wipes `session.history` and rotates `conversation_id`. Any in-flight request that finishes after a rotation sees the mismatch under `self._lock` and returns `status="discarded"`. Turns with status `discarded`, `unverified`, `out_of_scope`, precheck rejections, or model errors are never saved to history.

### Engineering tradeoffs

| Decision | Alternatives considered | Why chosen | Limitations and next step at 500+ docs |
| --- | --- | --- | --- |
| Single strong vision extractor | Dual-extractor cross-checking across two vision models | Cuts extraction cost and latency in half while keeping one structured JSON schema per page. Deterministic conflict and number checks catch bad prose downstream. | Handwritten annotations or faint scans missed by one extractor stay absent from SQLite. At 500+ docs, add a targeted second-pass audit or human review queue for low-confidence and handwritten pages. |
| SQLite, FTS5, and 5 read-only tools | NoSQL store, pure vector search, or raw AI-generated SQL | Relational joins enforce role visibility and exact numeric code matching, FTS5 handles fast word and prefix lookup in one local file, and `count_summary` gives exact SQL `GROUP BY` totals without LLM arithmetic or SQL injection risk. | Keyword and prefix search can miss heavy engineering paraphrases that share no words with the sheet. At 500+ docs, keep SQLite as the system of record and add a small domain synonym table or hybrid embedding recall as a candidate feed into the same verified tools. |
| Plain Python standard library | LangChain or similar orchestration frameworks | Zero runtime dependencies in `pyproject.toml`, full control over HTTP security headers, strict JSON schemas, and deterministic verification across 8 core modules (4,270 lines, plus 1,070 lines for the offline scripted demo model). | Custom retry logic, streaming responses, and telemetry exporters must be written explicitly if needed. At 500+ docs in multi-team production, keep the verification core in plain Python and place a standard ASGI server or reverse proxy in front of it. |
| 5-turn server-RAM sliding window (`deque(maxlen=5)`) | AI-summarized memory or persistent database chat history | Predictable token budget, zero prompt-summary drift, instant memory wipe on role switch, and zero sensitive query logs written to disk. | Restarting the process clears active sessions, and memory does not share across multiple server workers. At 500+ docs with multi-worker deployment, move session state to encrypted, TTL-expiring Redis keyed by role and conversation ID. |
| Strict Zero Data Retention (ZDR) and worst-case spend reservation | Standard API routing or post-hoc billing alerts | `OpenRouterZDRModel.connect()` verifies provider ZDR listings and refuses endpoints with `safety_retention` enabled. `SpendLedger.reserve()` locks worst-case cost before every network call so concurrent requests cannot overrun the budget. | Restricts available providers and models to verified ZDR endpoints, and worst-case reservation can reject a request near the cap even when actual cost would be lower. At 500+ docs, pair enterprise ZDR agreements with per-team spend ledgers and automated budget rollovers. |

### Quickstart

Offline demo mode requires Python 3.11 or newer and zero third-party packages. No API key is needed.

1. Build the local SQLite FTS5 index from the synthetic NovaSeal corpus:

```bash
python3 -m rag_demo build
```

Expected output:

```text
Built data/demo.sqlite (15 documents, 16 pages, 155 records; general=13, engineering=16).
```

2. Start the localhost web server in offline demo mode:

```bash
python3 -m rag_demo serve
```

Expected output:

```text
Serving NovaSeal Industrial Technical Corpus with model 'demo/scripted-tool-caller' at http://127.0.0.1:8768
```

3. Open `http://127.0.0.1:8768/` in a local browser.

#### Optional live Zero Data Retention (ZDR) mode

Zero Data Retention (ZDR) guarantees that the model provider does not retain your prompts or answers for logging or training.

Run with OpenRouter ZDR routing (`openrouter-gpt` or `openrouter-claude`, capped at `$0.15` by default):

```bash
OPENROUTER_API_KEY=your-openrouter-key python3 -m rag_demo serve --mode openrouter --profile openrouter-gpt --limit 0.15
```

Run against a direct OpenAI-compatible endpoint (defaults to `gpt-4.1-mini` and `https://api.openai.com/v1`, configurable via `OPENAI_MODEL` and `OPENAI_BASE_URL`):

```bash
OPENAI_API_KEY=your-openai-key python3 -m rag_demo serve --mode openai --limit 0.15
```

#### Reproducing synthetic data, screenshots, and checks

Install development dependencies (`pytest`, `ruff`, and `Pillow` for synthetic PDF and PNG generation):

```bash
pip install pytest ruff Pillow
```

Regenerate the synthetic NovaSeal dataset (15 documents, 16 pages, and 155 extracted records) and rebuild the index:

```bash
python3 scripts/generate_corpus.py
python3 -m rag_demo build
```

Regenerate the 4 Retina UI screenshots in `docs/images/` (uses Python stdlib plus a local Chromium binary at `/usr/bin/chromium`, override with `--chromium`):

```bash
python3 scripts/capture_screenshots.py
```

Run the full verification suite (112 pytest tests, Ruff lint, Ruff format check, and privacy scan):

```bash
pytest -q
ruff check rag_demo scripts tests
ruff format --check rag_demo scripts tests
python3 scripts/privacy_check.py
```

### Repository layout

```text
.
├── .github/
│   └── workflows/
│       └── ci.yml                  # CI matrix (Python 3.11 and 3.12): ruff, build, pytest, privacy check
├── data/
│   └── novaseal/
│       ├── corpus_config.json      # Role restrictions and curation notes
│       ├── selection.json          # Page manifest linking PDFs, PNGs, and extractions
│       ├── pdfs/ready/             # 15 synthetic NovaSeal PDFs grouped by document type
│       ├── renders/                # 16 rendered page preview PNGs
│       └── results/extractor/run1/ # 16 extracted page JSON files (155 records total)
├── docs/
│   └── images/                     # 4 live Retina UI screenshots embedded in this README
├── rag_demo/
│   ├── __init__.py
│   ├── __main__.py                 # CLI entry point: build and serve subcommands
│   ├── chat.py                     # Multi-round tool loop, deterministic verification, 5-turn memory
│   ├── corpus.py                   # Normalization, date parsing, static and role-scoped warnings
│   ├── demo_model.py               # Offline scripted tool-calling model for deterministic demo flows
│   ├── index.html                  # Single-file web UI (nonce CSP, CSRF header, expandable trace)
│   ├── model.py                    # OpenRouter ZDR and OpenAI adapters plus SpendLedger reservation
│   ├── store.py                    # Atomic SQLite FTS5 builder and read-only role-scoped Store
│   ├── tools.py                    # 5 declarative read-only tools, strict JSON schemas, Evidence ledger
│   └── web.py                      # Hardened 127.0.0.1 HTTP server (CSRF, CSP, allowlists, asset checks)
├── scripts/
│   ├── capture_screenshots.py      # Headless Chromium CDP screenshot generator and link verifier
│   ├── generate_corpus.py          # Deterministic synthetic NovaSeal PDF, PNG, and JSON generator
│   └── privacy_check.py            # Zero-dependency privacy and secret hygiene scanner
├── tests/
│   ├── conftest.py                 # Shared synthetic database fixtures
│   ├── test_chat_and_model.py      # Verification guardrails, memory invariants, ZDR and spend tests
│   ├── test_http.py                # Loopback, Host, Origin, CSRF, CSP, allowlist, and asset tests
│   ├── test_store.py               # Normalization, FTS5 search, warnings, and role isolation tests
│   └── test_tools.py               # Strict schema parsing, evidence walking, and tool boundary tests
├── LICENSE                         # MIT License
├── pyproject.toml                  # Zero runtime dependencies; optional dev tools and ruff/pytest config
├── README.en.md                    # English documentation
└── README.md                       # Spanish documentation (primary)
```

### License

This repository is released under the MIT License. See [LICENSE](LICENSE) for full terms.
