"""Offline scripted tool-calling Model for deterministic end-to-end showcase flows."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .corpus import code_key, normalize
from .model import ToolCall, Turn

DEMO_MODEL_NAME = "demo/scripted-tool-caller"
NOT_FOUND_TEXT = "I could not find information about that in the documents available to your role."
OUT_OF_SCOPE_TEXT = "I can only answer questions about the technical documents in this system."

_ITEM_CODE_RE = re.compile(r"(?<!\d)\d{10}(?!\d)")
_ALPHA_CODE_RE = re.compile(r"\b[A-Za-z]{2,5}-\d{2,4}(?:-[A-Za-z0-9]+|[A-Za-z]+)?\b")
_FOR_ENTITY_RE = re.compile(
    r"\b(?:for|from|customer|client)\s+([A-Za-z0-9][A-Za-z0-9 .&'-]{2,60}?)(?:[?!,]|(?:\.\s*$)|$)",
    re.IGNORECASE,
)
_CLARIFY_ONE_RE = re.compile(r"^Did you mean (.+)\?$")
_CLARIFY_MANY_RE = re.compile(r"^Did you mean one of these:\s*(.+)\?$")

_OUT_OF_SCOPE_HINTS: tuple[str, ...] = (
    "weather",
    "forecast",
    "temperature outside",
    "rain",
    "sunny",
    "capital of",
    "president",
    "election",
    "football",
    "soccer",
    "basketball",
    "world cup",
    "recipe",
    "cook",
    "poem",
    "haiku",
    "joke",
    "movie",
    "song",
    "stock price",
    "bitcoin",
    "horoscope",
    "translate",
)

_DOMAIN_HINTS: frozenset[str] = frozenset(
    {
        "belt",
        "belts",
        "seal",
        "seals",
        "gasket",
        "gaskets",
        "sleeve",
        "sleeves",
        "bag",
        "bags",
        "packing",
        "form",
        "forms",
        "catalog",
        "catalogs",
        "brochure",
        "drawing",
        "drawings",
        "sheet",
        "sheets",
        "document",
        "documents",
        "doc",
        "docs",
        "customer",
        "customers",
        "client",
        "clients",
        "material",
        "materials",
        "seller",
        "sellers",
        "sales",
        "rep",
        "reps",
        "revision",
        "revisions",
        "temperature",
        "pressure",
        "diameter",
        "thickness",
        "width",
        "length",
        "tolerance",
        "speed",
        "novaseal",
        "fda",
        "ptfe",
        "epdm",
        "viton",
        "aramid",
        "silicone",
        "inconel",
        "bakery",
        "baking",
        "oven",
        "cement",
        "valve",
        "pump",
        "dairy",
        "chemical",
        "propulsion",
        "defense",
        "conflict",
        "draft",
        "count",
        "spec",
        "specs",
        "code",
        "joint",
        "actuator",
        "filter",
        "kiln",
        "turbine",
        "cryogenic",
        "hearthstone",
        "hearthston",
        "kestrel",
        "kestrell",
        "northstar",
        "summit",
        "redwood",
        "frostpeak",
        "golden",
        "vanguard",
        "apex",
    }
)

_CONFIRM_WORDS: frozenset[str] = frozenset(
    {"yes", "yeah", "yep", "yup", "correct", "right", "sure", "ok", "okay", "please", "confirmed"}
)

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "what",
        "which",
        "who",
        "where",
        "when",
        "how",
        "show",
        "tell",
        "me",
        "about",
        "the",
        "for",
        "we",
        "do",
        "does",
        "did",
        "make",
        "have",
        "has",
        "is",
        "are",
        "was",
        "were",
        "of",
        "in",
        "on",
        "at",
        "to",
        "a",
        "an",
        "and",
        "or",
        "with",
        "all",
        "any",
        "some",
        "specs",
        "spec",
        "specifications",
        "details",
        "info",
        "information",
        "please",
        "find",
        "get",
        "list",
        "compare",
        "check",
        "can",
        "you",
        "our",
        "my",
        "its",
        "their",
        "this",
        "that",
        "these",
        "those",
        "documents",
        "document",
        "pages",
        "page",
        "sheet",
        "sheets",
        "product",
        "products",
        "item",
        "items",
        "need",
        "want",
        "looking",
        "give",
        "handle",
        "handles",
        "handled",
        "assigned",
        "there",
        "revision",
        "revisions",
        "version",
        "versions",
        "conflicts",
        "latest",
        "newest",
        "older",
        "warning",
        "warnings",
    }
)

_GENERIC_FOR_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "hot",
        "cold",
        "high",
        "low",
        "food",
        "bakery",
        "baking",
        "oven",
        "line",
        "lines",
        "industrial",
        "custom",
        "chilled",
        "dairy",
        "rotary",
        "pneumatic",
        "cryogenic",
        "kiln",
        "shaft",
        "seal",
        "seals",
        "belt",
        "belts",
        "gasket",
        "gaskets",
        "flange",
        "pump",
        "pumps",
        "temperature",
        "pressure",
    }
)

_META_PROPERTIES: frozenset[str] = frozenset({"customer", "client", "sales rep", "salesperson"})


@dataclass(frozen=True)
class ToolEvent:
    """One executed tool call paired with its JSON response inside the current turn."""

    round_num: int
    name: str
    args: dict[str, Any]
    result: dict[str, Any]


@dataclass(frozen=True)
class TurnContext:
    """Parsed conversation and current-turn tool trace handed to scenario handlers."""

    question: str
    prior_exchanges: tuple[tuple[str, str], ...]
    events: tuple[ToolEvent, ...]
    round_num: int
    final: bool


@dataclass(frozen=True)
class Scenario:
    """Single declarative entry in the DemoModel scenario dispatch table."""

    name: str
    matches: Callable[[TurnContext], bool]
    handle: Callable[[TurnContext], Turn]


def _parse_context(messages: list[dict[str, Any]], final: bool) -> TurnContext:
    last_user_idx = -1
    for idx, msg in enumerate(messages):
        if msg.get("role") == "user":
            last_user_idx = idx

    question = str(messages[last_user_idx].get("content") or "") if last_user_idx >= 0 else ""

    prior_exchanges: list[tuple[str, str]] = []
    pending_user: str | None = None
    for msg in messages[: max(0, last_user_idx)]:
        role = msg.get("role")
        if role == "user":
            pending_user = str(msg.get("content") or "")
        elif role == "assistant" and pending_user is not None:
            prior_exchanges.append((pending_user, str(msg.get("content") or "")))
            pending_user = None

    pending_calls: dict[str, tuple[int, str, dict[str, Any]]] = {}
    events: list[ToolEvent] = []
    round_num = 0

    for msg in messages[last_user_idx + 1 :]:
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            round_num += 1
            for tc in msg["tool_calls"]:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed_args = (
                        json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    )
                except json.JSONDecodeError:
                    parsed_args = {}
                pending_calls[str(tc.get("id") or "")] = (
                    round_num,
                    str(fn.get("name") or ""),
                    parsed_args,
                )
        elif role == "tool":
            call_id = str(msg.get("tool_call_id") or "")
            meta = pending_calls.get(call_id)
            raw_content = str(msg.get("content") or "{}")
            try:
                decoded = json.loads(raw_content)
            except json.JSONDecodeError:
                decoded = {}
            if meta is not None:
                ev_round, ev_name, ev_args = meta
            else:
                ev_round, ev_name, ev_args = round_num, str(msg.get("name") or ""), {}
            events.append(ToolEvent(ev_round, ev_name, ev_args, decoded))

    return TurnContext(
        question=question.strip(),
        prior_exchanges=tuple(prior_exchanges),
        events=tuple(events),
        round_num=round_num,
        final=final,
    )


def _tool_turn(round_num: int, calls: Sequence[tuple[str, dict[str, Any]]]) -> Turn:
    next_round = round_num + 1
    tool_calls = tuple(
        ToolCall(
            id=f"demo_r{next_round}_{idx}",
            name=name,
            arguments=json.dumps(args, ensure_ascii=False),
        )
        for idx, (name, args) in enumerate(calls, start=1)
    )
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": tc.arguments},
            }
            for tc in tool_calls
        ],
    }
    return Turn(message=message, tool_calls=tool_calls, data=None)


def _answer_turn(status: str, answer: str, record_ids: Sequence[str] = ()) -> Turn:
    unique_ids = list(dict.fromkeys(record_ids))
    data = {
        "status": status,
        "answer": answer,
        "record_ids": unique_ids,
    }
    return Turn(
        message={"role": "assistant", "content": json.dumps(data, ensure_ascii=False)},
        tool_calls=(),
        data=data,
    )


def _extract_codes(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for regex in (_ITEM_CODE_RE, _ALPHA_CODE_RE):
        for match in regex.finditer(text):
            raw = match.group(0)
            key = code_key(raw)
            if key and key not in seen:
                seen.add(key)
                found.append(raw)
    return found


def _extract_customer_target(question: str) -> str | None:
    match = _FOR_ENTITY_RE.search(question)
    if not match:
        return None
    candidate = match.group(1).strip()
    if not candidate:
        return None
    words = normalize(candidate).split()
    if not words:
        return None
    if words[0] in ("a", "an", "the"):
        return None
    if all(word in _GENERIC_FOR_WORDS for word in words):
        return None
    if _extract_codes(candidate):
        return None
    return candidate


def _extract_keywords(question: str) -> str:
    tokens = [tok for tok in normalize(question).split() if tok not in _STOP_WORDS]
    return " ".join(tokens)


def _clarify_options_from_prior(prior_exchanges: tuple[tuple[str, str], ...]) -> list[str]:
    if not prior_exchanges:
        return []
    last_answer = prior_exchanges[-1][1].strip()
    many = _CLARIFY_MANY_RE.match(last_answer)
    if many:
        return [part.strip() for part in many.group(1).split(",") if part.strip()]
    one = _CLARIFY_ONE_RE.match(last_answer)
    if one:
        return [one.group(1).strip()]
    return []


def _format_record_value(rec: dict[str, Any]) -> str:
    parts = [str(rec.get("value") or "").strip()]
    if rec.get("unit"):
        parts.append(str(rec["unit"]).strip())
    if rec.get("tolerance"):
        parts.append(str(rec["tolerance"]).strip())
    text = " ".join(p for p in parts if p)
    if rec.get("conditions"):
        text = f"{text} ({rec['conditions']})"
    return text


def _clarify_from_suggestions(suggestions: list[dict[str, Any]]) -> Turn:
    values: list[str] = []
    for item in suggestions:
        val = str(item.get("value") or "").strip()
        if val and val not in values:
            values.append(val)
    if not values:
        return _answer_turn("not_found", NOT_FOUND_TEXT)
    if len(values) == 1:
        return _answer_turn("clarify", f"Did you mean {values[0]}?")
    return _answer_turn("clarify", f"Did you mean one of these: {', '.join(values[:3])}?")


def _events_of(ctx: TurnContext, name: str) -> list[ToolEvent]:
    return [ev for ev in ctx.events if ev.name == name and "error" not in ev.result]


def _collect_pages_from_reads(ctx: TurnContext) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ev in _events_of(ctx, "get_page_records"):
        for page in ev.result.get("pages", ()):
            pid = str(page.get("page_id") or "")
            if pid and pid not in seen:
                seen.add(pid)
                pages.append(page)
    return pages


def _synthesize_conflict_page(page: dict[str, Any]) -> tuple[str, list[str]]:
    records: list[dict[str, Any]] = list(page.get("records", ()))
    conflicts: dict[str, list[dict[str, Any]]] = {}
    stated: list[dict[str, Any]] = []
    cited: list[str] = []

    for rec in records:
        status = rec.get("status", "stated")
        prop = str(rec.get("property") or "")
        if status == "conflict":
            conflicts.setdefault(prop, []).append(rec)
            cited.append(str(rec["record_id"]))
        elif rec.get("record_id") and ":v" in str(rec["record_id"]):
            if normalize(prop) not in _META_PROPERTIES:
                stated.append(rec)
                cited.append(str(rec["record_id"]))

    lines = [
        f"{page['code']} - {page['title']} ({page['file']}) has conflicting entries on the sheet:"
    ]
    for prop, items in conflicts.items():
        rendered = " vs. ".join(
            f"{_format_record_value(r)} ({r['note']})" if r.get("note") else _format_record_value(r)
            for r in items
        )
        lines.append(f"- {prop} (conflict): {rendered}")
    lines.append("Both values appear in conflict on this sheet, so neither value is selected.")
    if stated:
        spec_bits = ", ".join(f"{r['property']}: {_format_record_value(r)}" for r in stated)
        lines.append(f"- Stated specs: {spec_bits}")
    return "\n".join(lines), cited


def _synthesize_revisions(pages: list[dict[str, Any]]) -> tuple[str, list[str]]:
    code = pages[0].get("code") or ""
    lines = [f"Visible revisions for {code}:"]
    cited: list[str] = []

    for page in pages:
        records: list[dict[str, Any]] = list(page.get("records", ()))
        val_recs = [
            r
            for r in records
            if ":v" in str(r.get("record_id") or "")
            and normalize(str(r.get("property") or "")) not in _META_PROPERTIES
        ]
        mat_doc = [
            r
            for r in records
            if ":d" in str(r.get("record_id") or "")
            and normalize(str(r.get("property") or "")) == "material"
        ]
        for rec in mat_doc + val_recs:
            cited.append(str(rec["record_id"]))

        specs = ", ".join(f"{r['property']}: {_format_record_value(r)}" for r in val_recs)
        warnings = page.get("warnings") or []
        older_texts = [w["text"] for w in warnings if w.get("kind") == "older_version"]
        if older_texts:
            rev_note = " ".join(older_texts)
        else:
            rev_note = "Newest visible revision for your current role."

        material = page.get("material") or ""
        mat_part = f"Material: {material}; " if material else ""
        lines.append(f"- {page['title']} ({page['file']}): {mat_part}{specs}. {rev_note}")

    return "\n".join(lines), cited


def _synthesize_standard_pages(
    question: str,
    pages: list[dict[str, Any]],
) -> tuple[str, list[str]]:
    requested_codes = {code_key(c) for c in _extract_codes(question)}
    lines: list[str] = []
    cited: list[str] = []
    f_notes: list[str] = []
    has_c = False

    for page in pages:
        records: list[dict[str, Any]] = list(page.get("records", ()))
        warnings = page.get("warnings") or []
        warning_kinds = {w.get("kind") for w in warnings}
        val_recs = [r for r in records if ":v" in str(r.get("record_id") or "")]

        if any(r.get("status") == "conflict" for r in records):
            block, block_ids = _synthesize_conflict_page(page)
            lines.append(block)
            cited.extend(block_ids)
            continue

        if "blank_form" in warning_kinds or (
            val_recs and all(r.get("status") == "blank" for r in val_recs)
        ):
            field_names = [str(r["property"]) for r in val_recs if r.get("property")]
            for r in val_recs:
                cited.append(str(r["record_id"]))
            if not cited:
                for r in records[:2]:
                    cited.append(str(r["record_id"]))
            warn_text = " ".join(w["text"] for w in warnings if w.get("text"))
            lines.append(
                f"- {page['code']} - {page['title']} ({page['file']}): {warn_text} "
                f"Blank fields: {', '.join(field_names)}."
            )
            continue

        distinct_val_codes = {
            code_key(str(r.get("product_code") or "")) for r in val_recs if r.get("product_code")
        }
        if requested_codes and len(distinct_val_codes) > 1:
            matching_vals = [
                r for r in val_recs if code_key(str(r.get("product_code") or "")) in requested_codes
            ]
            if matching_vals:
                val_recs = matching_vals

        display_vals = [
            r
            for r in val_recs
            if normalize(str(r.get("property") or "")) not in _META_PROPERTIES
            and r.get("status") != "blank"
        ]
        if not display_vals:
            display_vals = [r for r in val_recs if r.get("status") != "blank"]

        mat_doc = [
            r
            for r in records
            if ":d" in str(r.get("record_id") or "")
            and normalize(str(r.get("property") or "")) == "material"
        ]
        cust_recs = [
            r for r in val_recs if normalize(str(r.get("property") or "")) in {"customer", "client"}
        ]
        for rec in mat_doc + cust_recs + display_vals:
            cited.append(str(rec["record_id"]))

        for rec in display_vals:
            unit = str(rec.get("unit") or "")
            if "°F" in unit:
                f_notes.append(
                    f"{rec.get('product_code') or page['code']} ({_format_record_value(rec)})"
                )
            elif "°C" in unit:
                has_c = True

        spec_parts: list[str] = []
        if len(distinct_val_codes) > 1 and not requested_codes:
            for rec in display_vals:
                spec_parts.append(
                    f"{rec['product_code']} {rec['property']}: {_format_record_value(rec)}"
                )
        else:
            for rec in display_vals:
                spec_parts.append(f"{rec['property']}: {_format_record_value(rec)}")

        meta_bits: list[str] = []
        if page.get("material"):
            meta_bits.append(f"Material: {page['material']}")
        if page.get("customer"):
            meta_bits.append(f"Customer: {page['customer']}")
        header_code = (
            display_vals[0]["product_code"]
            if (requested_codes and len(distinct_val_codes) > 1 and display_vals)
            else page["code"]
        )
        prefix = f"- {header_code} - {page['title']}" if header_code else f"- {page['title']}"
        body = "; ".join([*meta_bits, *spec_parts])
        warn_suffix = (
            " Warning: " + " ".join(w["text"] for w in warnings if w.get("text"))
            if warnings
            else ""
        )
        lines.append(f"{prefix}: {body}.{warn_suffix}")

    if f_notes:
        target = " and was not converted to °C" if has_c else " (reported in °F as written)"
        lines.append(f"Note: {', '.join(f_notes)} is rated in °F{target}.")

    return "\n".join(lines), cited


def _synthesize_from_pages(question: str, pages: list[dict[str, Any]]) -> Turn:
    if not pages:
        return _answer_turn("not_found", NOT_FOUND_TEXT)

    codes = {code_key(str(p.get("code") or "")) for p in pages if p.get("code")}
    if len(pages) >= 2 and len(codes) == 1:
        text, cited = _synthesize_revisions(pages)
        return _answer_turn("answered", text, cited)

    text, cited = _synthesize_standard_pages(question, pages)
    return _answer_turn("answered", text, cited)


# --- Scenario matchers & handlers ---


def _matches_clarify_followup(ctx: TurnContext) -> bool:
    options = _clarify_options_from_prior(ctx.prior_exchanges)
    if not options:
        return False
    q_norm = normalize(ctx.question)
    if not q_norm:
        return False
    q_words = set(q_norm.split())
    if q_words & _CONFIRM_WORDS:
        return True
    return any(normalize(opt) in q_norm or q_norm in normalize(opt) for opt in options)


def _handle_clarify_followup(ctx: TurnContext) -> Turn:
    options = _clarify_options_from_prior(ctx.prior_exchanges)
    q_norm = normalize(ctx.question)
    chosen = options[0]
    for opt in options:
        if normalize(opt) in q_norm:
            chosen = opt
            break

    prior_question = ctx.prior_exchanges[-1][0]
    if ctx.round_num == 0:
        if _extract_customer_target(prior_question) or "customer" in prior_question.lower():
            return _tool_turn(ctx.round_num, [("search_pages", {"customer": chosen})])
        return _tool_turn(ctx.round_num, [("search_pages", {"text": chosen})])

    read_pages = _collect_pages_from_reads(ctx)
    if read_pages or ctx.final:
        return _synthesize_from_pages(prior_question, read_pages)

    search_events = _events_of(ctx, "search_pages")
    found_ids: list[str] = []
    for ev in search_events:
        for page in ev.result.get("pages", ()):
            pid = str(page.get("page_id") or "")
            if pid and pid not in found_ids:
                found_ids.append(pid)

    if found_ids:
        return _tool_turn(ctx.round_num, [("get_page_records", {"page_ids": found_ids[:5]})])

    if ctx.round_num == 1 and search_events and "customer" in search_events[-1].args:
        return _tool_turn(ctx.round_num, [("search_pages", {"text": chosen})])

    return _answer_turn("not_found", NOT_FOUND_TEXT)


def _matches_out_of_scope(ctx: TurnContext) -> bool:
    if _extract_codes(ctx.question):
        return False
    q_lower = ctx.question.lower()
    q_words = set(normalize(ctx.question).split())
    if q_words & _DOMAIN_HINTS:
        return False
    return any(hint in q_lower for hint in _OUT_OF_SCOPE_HINTS)


def _handle_out_of_scope(ctx: TurnContext) -> Turn:
    del ctx
    return _answer_turn("out_of_scope", OUT_OF_SCOPE_TEXT)


def _detect_count_group(question: str) -> str | None:
    if _extract_codes(question):
        return None
    q_lower = question.lower()
    count_triggers = (
        "count",
        "how many",
        "most common",
        "breakdown",
        "group by",
        "summary by",
        "summarize by",
        "distribution",
        "per customer",
        "per material",
        "per seller",
        "per sales rep",
        "per document type",
    )
    if not any(trigger in q_lower for trigger in count_triggers):
        return None
    if "customer" in q_lower or "client" in q_lower:
        return "customer"
    if "material" in q_lower:
        return "material"
    if (
        "sales rep" in q_lower
        or "salesperson" in q_lower
        or "seller" in q_lower
        or "rep" in q_lower
    ):
        return "seller"
    if "doc type" in q_lower or "document type" in q_lower or "type" in q_lower:
        return "doc_type"
    return None


def _matches_count_summary(ctx: TurnContext) -> bool:
    return _detect_count_group(ctx.question) is not None


def _handle_count_summary(ctx: TurnContext) -> Turn:
    group_by = _detect_count_group(ctx.question) or "customer"
    if ctx.round_num == 0:
        return _tool_turn(ctx.round_num, [("count_summary", {"group_by": group_by, "top": 20})])

    events = _events_of(ctx, "count_summary")
    if not events:
        return _answer_turn("not_found", NOT_FOUND_TEXT)

    summary = events[-1].result
    groups = summary.get("groups") or []
    label = {
        "customer": "customer",
        "material": "material",
        "seller": "sales rep",
        "doc_type": "document type",
    }.get(group_by, group_by)

    total_docs = summary.get("total_documents", 0)
    total_pages = summary.get("total_pages", 0)
    lines = [f"Document counts by {label} ({total_docs} documents, {total_pages} pages visible):"]
    for grp in groups:
        lines.append(f"- {grp['value']}: {grp['documents']} document(s), {grp['pages']} page(s)")
    missing = int(summary.get("missing") or 0)
    if missing > 0:
        lines.append(f"Pages without a recorded {label}: {missing}.")
    lines.append("Written variants are reported separately as recorded without combining them.")
    return _answer_turn("answered", "\n".join(lines), [])


def _matches_bakery_heat(ctx: TurnContext) -> bool:
    if _extract_codes(ctx.question):
        return False
    if _extract_customer_target(ctx.question):
        return False
    q_words = set(normalize(ctx.question).split())
    has_bakery = bool(q_words & {"bakery", "baking", "oven", "ovens"})
    has_belt_or_food = bool(
        q_words & {"belt", "belts", "food", "hot", "heat", "temperature", "high"}
    )
    return has_bakery and has_belt_or_food


def _handle_bakery_heat(ctx: TurnContext) -> Turn:
    if ctx.round_num == 0:
        return _tool_turn(
            ctx.round_num,
            [
                ("search_values", {"value": "bakery"}),
                ("search_pages", {"text": "belt"}),
            ],
        )

    if ctx.round_num == 1:
        bakery_pages: list[str] = []
        belt_pages: list[str] = []
        for ev in ctx.events:
            if ev.name == "search_values":
                for rec in ev.result.get("records", ()):
                    pid = str(rec.get("page_id") or "")
                    if pid and pid not in bakery_pages:
                        bakery_pages.append(pid)
            elif ev.name == "search_pages":
                for page in ev.result.get("pages", ()):
                    pid = str(page.get("page_id") or "")
                    if pid and pid not in belt_pages:
                        belt_pages.append(pid)
        candidates = list(dict.fromkeys([*bakery_pages, *belt_pages]))[:50]
        calls: list[tuple[str, dict[str, Any]]] = []
        if candidates:
            calls.append(
                ("search_values", {"property": "operating temperature", "page_ids": candidates})
            )
        else:
            calls.append(("search_values", {"property": "operating temperature"}))
        calls.append(("search_values", {"value": "FDA"}))
        return _tool_turn(ctx.round_num, calls)

    if ctx.round_num == 2:
        bakery_set: list[str] = []
        belt_set: set[str] = set()
        for ev in ctx.events:
            if ev.round_num == 1 and ev.name == "search_values":
                for rec in ev.result.get("records", ()):
                    pid = str(rec.get("page_id") or "")
                    if pid and pid not in bakery_set:
                        bakery_set.append(pid)
            elif ev.round_num == 1 and ev.name == "search_pages":
                for page in ev.result.get("pages", ()):
                    pid = str(page.get("page_id") or "")
                    if pid:
                        belt_set.add(pid)
        matching = [pid for pid in bakery_set if pid in belt_set] or bakery_set or sorted(belt_set)
        if not matching:
            return _answer_turn("not_found", NOT_FOUND_TEXT)
        return _tool_turn(
            ctx.round_num,
            [
                (
                    "get_page_records",
                    {
                        "page_ids": matching[:5],
                        "properties": ["application", "food grade", "operating temperature"],
                    },
                )
            ],
        )

    pages = _collect_pages_from_reads(ctx)
    if not pages:
        return _answer_turn("not_found", NOT_FOUND_TEXT)

    lines: list[str] = []
    cited: list[str] = []
    fahrenheit_notes: list[str] = []
    for page in pages:
        records = page.get("records") or []
        by_prop: dict[str, dict[str, Any]] = {}
        for rec in records:
            prop_norm = normalize(str(rec.get("property") or ""))
            if prop_norm in {"application", "food grade", "operating temperature"}:
                by_prop[prop_norm] = rec
                cited.append(str(rec["record_id"]))

        temp_rec = by_prop.get("operating temperature")
        food_rec = by_prop.get("food grade")
        app_rec = by_prop.get("application")

        parts: list[str] = []
        if temp_rec:
            temp_str = _format_record_value(temp_rec)
            parts.append(f"Operating Temperature: {temp_str}")
            if "°F" in str(temp_rec.get("unit") or ""):
                fahrenheit_notes.append(f"{page['code']} ({temp_str})")
        if food_rec:
            parts.append(f"Food Grade: {_format_record_value(food_rec)}")
        if app_rec:
            parts.append(f"Application: {_format_record_value(app_rec)}")
        lines.append(f"- {page['code']} - {page['title']}: {'; '.join(parts)}.")

    if fahrenheit_notes:
        lines.append(
            f"Note: {', '.join(fahrenheit_notes)} is rated in °F and was not converted to °C."
        )
    return _answer_turn("answered", "\n".join(lines), cited)


def _plan_initial_lookup(ctx: TurnContext) -> tuple[list[tuple[str, dict[str, Any]]], str, str]:
    codes = _extract_codes(ctx.question)
    if codes:
        calls = [("search_pages", {"code": code}) for code in codes[:3]]
        return calls, codes[0], "code"

    customer_target = _extract_customer_target(ctx.question)
    if customer_target:
        return [("search_pages", {"customer": customer_target})], customer_target, "customer"

    q_lower = ctx.question.lower()
    if any(phrase in q_lower for phrase in ("blank form", "order form", "intake form")):
        return [("search_pages", {"doc_type": "Form"})], "form", "any"
    if "catalog" in q_lower or "brochure" in q_lower:
        return [("search_pages", {"doc_type": "Catalog / Brochure"})], "catalog", "any"

    keywords = _extract_keywords(ctx.question)
    if not keywords and ctx.prior_exchanges:
        prior_codes = _extract_codes(f"{ctx.prior_exchanges[-1][0]} {ctx.prior_exchanges[-1][1]}")
        if prior_codes:
            return [("search_pages", {"code": prior_codes[0]})], prior_codes[0], "code"

    if keywords:
        return [("search_pages", {"text": keywords})], keywords, "any"

    return [], "", "any"


def _customer_words_matched(query: str, pages: list[dict[str, Any]]) -> bool:
    query_words = set(normalize(query).split())
    if not query_words:
        return True
    for page in pages:
        cust_words = set(normalize(str(page.get("customer") or "")).split())
        if query_words <= cust_words:
            return True
    return False


def _handle_general_lookup(ctx: TurnContext) -> Turn:
    initial_calls, suggest_text, suggest_field = _plan_initial_lookup(ctx)

    if ctx.round_num == 0:
        if not initial_calls:
            return _answer_turn("not_found", NOT_FOUND_TEXT)
        return _tool_turn(ctx.round_num, initial_calls)

    read_pages = _collect_pages_from_reads(ctx)
    if read_pages or ctx.final:
        return _synthesize_from_pages(ctx.question, read_pages)

    suggest_events = _events_of(ctx, "suggest_similar")
    if suggest_events:
        suggestions = suggest_events[-1].result.get("suggestions") or []
        if suggestions:
            return _clarify_from_suggestions(suggestions)
        return _answer_turn("not_found", NOT_FOUND_TEXT)

    found_page_ids: list[str] = []
    for ev in _events_of(ctx, "search_pages"):
        pages = list(ev.result.get("pages", ()))
        customer_query = ev.args.get("customer")
        if customer_query and pages and not _customer_words_matched(str(customer_query), pages):
            return _tool_turn(
                ctx.round_num,
                [("suggest_similar", {"text": str(customer_query), "field": "customer"})],
            )
        for page in pages:
            pid = str(page.get("page_id") or "")
            if pid and pid not in found_page_ids:
                found_page_ids.append(pid)

    for ev in _events_of(ctx, "search_values"):
        for rec in ev.result.get("records", ()):
            pid = str(rec.get("page_id") or "")
            if pid and pid not in found_page_ids:
                found_page_ids.append(pid)

    if found_page_ids:
        return _tool_turn(ctx.round_num, [("get_page_records", {"page_ids": found_page_ids[:5]})])

    if suggest_text:
        calls: list[tuple[str, dict[str, Any]]] = []
        if suggest_field == "any":
            calls.append(("search_values", {"value": suggest_text}))
        calls.append(("suggest_similar", {"text": suggest_text, "field": suggest_field}))
        return _tool_turn(ctx.round_num, calls)

    return _answer_turn("not_found", NOT_FOUND_TEXT)


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("clarify_followup", _matches_clarify_followup, _handle_clarify_followup),
    Scenario("out_of_scope", _matches_out_of_scope, _handle_out_of_scope),
    Scenario("count_summary", _matches_count_summary, _handle_count_summary),
    Scenario("bakery_heat", _matches_bakery_heat, _handle_bakery_heat),
    Scenario("general_lookup", lambda _ctx: True, _handle_general_lookup),
)


class DemoModel:
    """Offline scripted tool-calling model that grounds every answer strictly in tool outputs."""

    name: str = DEMO_MODEL_NAME

    def step(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        final: bool,
    ) -> Turn:
        """Select a scenario from the dispatch table and produce the next tool call or JSON turn."""
        del tools
        ctx = _parse_context(messages, final=final)
        for scenario in SCENARIOS:
            if scenario.matches(ctx):
                return scenario.handle(ctx)
        return _answer_turn("not_found", NOT_FOUND_TEXT)
