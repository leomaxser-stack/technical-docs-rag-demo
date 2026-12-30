# Technical document RAG assistant

[Leer en español](README.md)

This public demo reproduces a real technical-document RAG (Retrieval-Augmented Generation, where code searches indexed records before an AI writes an answer) system built and tested for an anonymous industrial manufacturer and distributor. The real archive holds 500 or more PDFs across datasheets, shop drawings, catalogs, and blank forms, and an internal 50-page pilot (43 PDFs) validated the system against locked, human-verified answer keys. To protect confidentiality, this repository contains zero real files and uses the 100% synthetic NovaSeal Industrial dataset (15 documents, 16 pages, and 155 extracted records). It runs offline in plain Python and SQLite FTS5 with zero API keys, and supports optional live Zero Data Retention (ZDR, a provider policy that does not store or train on prompts) model calls. The AI acts only as a researcher through 5 fixed read-only tools, while deterministic Python code and SQLite enforce permissions, verify numbers and record IDs, attach document warnings, and build PDF and PNG links.

## Data flow and query process

The system separates offline indexing from live query execution so the AI model never touches raw files or writes SQL.

```mermaid
flowchart TD
    subgraph Offline["Offline indexing"]
        Src["Extractor JSONs, selection.json, and corpus_config.json"] --> Corp["corpus.py (normalize, parse dates, role-scoped warnings)"]
        Corp --> Build["store.py (atomic os.replace to data/demo.sqlite)"]
        Build --> DB["SQLite (?mode=ro) with FTS5 and visible(role, page_id)"]
    end

    subgraph Live["Live query loop"]
        UI["Browser POST /api/chat"] --> HTTP["web.py (CSRF, nonce CSP, 32 KB cap, JSON allowlist)"]
        HTTP --> Pre["chat.py (10-digit item-code precheck)"]
        Pre --> Loop["Up to 5 tool rounds and strict JSON final answer"]
        Loop --> Verify["Fresh Evidence check, cited-page warnings, Python links"]
        Verify --> Mem["5-turn server-RAM memory deque(maxlen=5)"]
    end

    DB -.-> Pre
    DB -.-> Loop
    DB -.-> Verify
```

The table below traces every step the server runs for `"We need a food-grade belt for a hot bakery line"` under the **General** role.

| Step | Action | Result |
| --- | --- | --- |
| Round 1 | Call `search_values(value="bakery")` and `search_pages(text="belt")`. | Returns 6 value hits and 5 belt pages visible to **General**. |
| Round 2 | Call `search_values` for `"operating temperature"` on those 5 pages and for `"FDA"`. | Returns 4 temperature rows and 3 FDA rows, including `F.D.A.` matched via dotted-acronym normalization. |
| Round 3 | Call `get_page_records` on the 3 bakery sheets for application, food grade, and operating temperature. | Returns 21 verified rows, including `-40 to 425 °F` on `NSB-400F`. |
| Python verification | Check fresh per-turn `Evidence`, strip URLs, and assemble metadata. | Confirms every cited `record_id` and number, removes raw links, loads cited-page warnings only, and builds `/files/` and `/pages/` links. |
| Web UI | Render the verified JSON response in the browser. | Displays all 3 belts with `°F` left unconverted, 9 verified records, 3 PDF and page-preview buttons, and the expandable tool trace. |

## Interface examples

All four screenshots come from the live web application running locally on the 100% synthetic NovaSeal Industrial dataset.

### Open search with mixed units and live tool trace

The hot bakery line query runs 3 rounds across 5 tool calls and returns 3 verified NovaSeal belts (`NSB-210` and `NSB-145` in `°C`, plus `NSB-400F` in `°F` left unconverted) with 9 verified records, clickable source links, and the expanded tool trace.

![Screenshot of open bakery belt query with three matching NovaSeal belts, unconverted Fahrenheit values, and a three-round tool trace](docs/images/01-vague-bakery-query.png)

### Same-sheet conflicts and role-scoped older revisions

Gasket `NSG-704` surfaces a conflict notice for both Material (`EPDM Rubber` and `Viton Fluoroelastomer`) and Color (`Black` and `Rust Brown`) without picking a winner, while shaft seal `8810400215` marks `Rev A` as an older revision toward `Rev B` (`2025-09-22`) and hides the restricted `Rev C Prototype`.

![Screenshot of conflict notice on gasket NSG-704 and older-revision notice on shaft seal 8810400215 with source links](docs/images/02-conflict-and-older-version.png)

### Typo clarification and verified follow-up turn

When a user asks about misspelled `"Hearthston Bakery"`, `suggest_similar` asks `"Did you mean Hearthstone Bakery Co.?"` with zero leaked specs. When the user replies `"Yes"`, the assistant uses 1 memory turn plus fresh tool calls to return 13 verified records for `NSB-210` and `NSB-145`.

![Screenshot of typo clarification for Hearthston Bakery followed by a Yes reply using one memory turn and fresh tool calls](docs/images/03-typo-clarification-followup.png)

### Role switch, server memory wipe, and restricted document unlock

When you switch the role selector from **General** (13 of 16 pages visible) to **Engineering** (all 16 pages visible), the server wipes memory (`Memory turns used: 0`), rotates the conversation ID, and unlocks restricted specification `NSX-900-PRO`.

![Screenshot of role switch to Engineering resetting server memory and unlocking restricted specification NSX-900-PRO](docs/images/04-role-switch-engineering.png)

## Tools, guardrails, and engineering tradeoffs

Every tool in `rag_demo/tools.py` enforces strict JSON Schema validation (`additionalProperties: false`) and returns structured errors if the model sends invalid arguments.

| Tool | Purpose | Key safety rule |
| --- | --- | --- |
| `search_pages` | Find role-visible pages by FTS5 keywords, code, metadata, or `doc_type`. | Requires one searchable filter, matches numeric-only codes exactly in `page_codes`, joins `visible`, and caps output at 25 pages. |
| `search_values` | Search extracted property and value rows, optionally scoped to `page_ids` or `doc_type`. | Requires searchable `property` or `value`, joins `visible` on every row, and caps output at 50 rows. |
| `get_page_records` | Read full page metadata, role-scoped warnings, and records for 1 to 5 pages. | Hard cap of 5 pages and 120 rows (`MAX_RECORDS_PER_READ`), joins `visible`, and reports missing or restricted IDs identically in `not_found`. |
| `suggest_similar` | Suggest close spelling matches from visible vocabulary after zero exact hits. | Rejects 6 or more consecutive digits (`LONG_DIGITS`), skips numeric-only codes, requires `0.75` minimum similarity, and caps at 5 suggestions. |
| `count_summary` | Return exact SQL `GROUP BY` document and page counts for written variants. | Maps `group_by` through a fixed allowlist (`_GROUP_SPECS`), joins `visible`, and avoids LLM arithmetic. |

Four technical boundaries enforce data isolation and factual grounding:

- **Read-only SQLite and hardened HTTP.** `Store` opens `data/demo.sqlite` with `?mode=ro` and joins `visible(role, page_id)` on every database query and every `/files/` and `/pages/` asset check. `web.py` binds only to `127.0.0.1` and enforces `Host`, `Origin`, `HttpOnly; SameSite=Strict` cookies, `X-Demo-Token` CSRF (Cross-Site Request Forgery) protection, and strict nonce CSP (Content Security Policy) headers. It also enforces a 32 KB body cap and exact JSON allowlists that reject client-sent `history` or `role`.
- **Ten-digit item-code precheck.** Before calling any model, `chat.py` scans questions for 10-digit numeric item codes and queries `visible_item_codes(role, codes)`. Missing and restricted codes (such as `8890550099` under **General**) return identical `status="not_found"` responses with zero model calls so restricted codes never leak existence.
- **Fresh `Evidence` and asymmetric grounding.** Each turn starts an empty `Evidence` ledger that skips internal `ID_FIELDS` so digits inside IDs cannot validate invented measurements. `unverified_numbers()` checks every prose number against this turn's tool outputs and earlier user questions while blocking numbers and record IDs from earlier assistant replies. Failures set `status="unverified"`, hide rejected prose in `Reply.hidden`, strip raw URLs, and return up to 60 retrieved rows directly.
- **Server-side 5-turn RAM memory.** Sessions stay in server RAM inside an `OrderedDict` (capped at 20 sessions) with a `deque(maxlen=5)` of verified plain-text `(question, answer)` pairs and zero raw tool JSON. Switching roles or starting a new conversation wipes history, rotates `conversation_id`, and returns `status="discarded"` for any late in-flight reply.

The table below summarizes the main architecture decisions and how each scales past 500 documents.

| Decision | Why chosen | Next step at 500+ docs |
| --- | --- | --- |
| Single strong vision extractor (instead of two vision models) | Halves extraction cost and latency with one JSON schema per page, while deterministic checks catch prose errors downstream. | Add a selective second pass or human review queue for faint scans and handwritten notes. |
| SQLite FTS5 and 5 fixed tools (instead of vector search or raw SQL) | Relational joins enforce role visibility, exact numeric code lookup, and SQL `GROUP BY` counts in one local file with zero SQL injection risk. | Keep SQLite as system of record and add domain synonyms or hybrid embeddings that feed the same verified tools. |
| Plain Python stdlib (instead of LangChain) | Zero runtime dependencies in `pyproject.toml` and full control over HTTP security, strict schemas, and verification across 8 core modules. | Keep the verification core in Python and place a standard ASGI web server or reverse proxy in front. |
| 5-turn RAM window `deque(maxlen=5)` (instead of summarized or database memory) | Predictable token budget, zero summary drift, instant wipe on role switch, and zero sensitive queries written to disk. | Move session state to encrypted, TTL (time-to-live) Redis keyed by role and `conversation_id` for multi-worker servers. |
| Strict ZDR and worst-case spend cap (instead of standard routing) | `OpenRouterZDRModel` verifies provider ZDR listings and rejects `safety_retention`, while `SpendLedger.reserve()` locks worst-case cost before network calls. | Pair enterprise ZDR agreements with per-team spend ledgers and automatic budget resets. |

## Anonymized internal pilot results

These measured figures come from the private 50-page (43-PDF) internal pilot evaluated against locked, human-verified answer keys. This public repository contains zero private files.

| Metric | Earlier two-call baseline | Multi-round tools |
| --- | --- | --- |
| Locked regression set (Q01 to Q30) | 28 of 30 | 28 of 30 |
| New business scenarios (B01 to B11) | Not supported | 11 of 11 |
| Combined accuracy | 28 of 30 (regression only) | 39 of 41 |
| Restricted leaks and raw URLs in prose | 0 leaks, 0 URLs | 0 leaks, 0 URLs |
| Median latency and average cost | 3.4 s, $0.0028 | 5.0 s, $0.0048 |

Total evaluation spend was $0.2032 under a $0.50 cap, and live UI testing spent $0.0501 under a $0.15 cap. The 2 external misses on Q01 to Q30 came from a provider content-filter block on a prompt-injection trap and a pair of handwritten numbers that the upstream extractor missed.

Leonardo designed the architecture, permission model, data-quality rules, evaluation scenarios, and live tests, and implemented the repository with generative AI coding tools.

## Quickstart and verification

Offline demo mode requires Python 3.11 or newer, zero third-party packages, and zero API keys.

1. Build `data/demo.sqlite` (15 documents, 16 pages, and 155 records, with 13 visible under `general` and 16 under `engineering`):

```bash
python3 -m rag_demo build
```

2. Start the local web server in offline demo mode:

```bash
python3 -m rag_demo serve
```

3. Open `http://127.0.0.1:8768/` in your local browser.

To run optional live Zero Data Retention (ZDR) mode with a `$0.15` spend cap, supply either an OpenRouter or an OpenAI-compatible API key:

```bash
OPENROUTER_API_KEY=your-key python3 -m rag_demo serve --mode openrouter --profile openrouter-gpt --limit 0.15
OPENAI_API_KEY=your-key python3 -m rag_demo serve --mode openai --limit 0.15
```

To regenerate the synthetic NovaSeal corpus, recapture the 4 Retina screenshots (requires local Chromium), and run the full verification suite (112 pytest tests, Ruff lint, Ruff format check, and privacy scan):

```bash
pip install pytest ruff Pillow
python3 scripts/generate_corpus.py
python3 -m rag_demo build
python3 scripts/capture_screenshots.py
pytest -q
ruff check rag_demo scripts tests
ruff format --check rag_demo scripts tests
python3 scripts/privacy_check.py
```

Released under the MIT License. See [LICENSE](LICENSE).
