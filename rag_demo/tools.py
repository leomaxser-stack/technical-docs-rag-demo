"""Read-only declarative tools, strict JSON schemas, and per-turn evidence tracking."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

from .corpus import DOC_TYPES, OTHER_DOC_TYPE, Record, code_key, normalize
from .store import PageInfo, Store

DOC_TYPE_VALUES: tuple[str, ...] = (*DOC_TYPES.values(), OTHER_DOC_TYPE)
SUGGEST_FIELDS: tuple[str, ...] = (
    "code",
    "material",
    "title",
    "customer",
    "seller",
    "property",
    "any",
)
COUNT_FIELDS: tuple[str, ...] = ("material", "customer", "seller", "doc_type")

MAX_RECORDS_PER_READ = 120
MIN_SCORE = 0.75
MAX_SUGGESTIONS = 5
MAX_SUGGESTION_PAGES = 3
LONG_DIGITS = re.compile(r"\d{6,}")
ID_FIELDS: frozenset[str] = frozenset(
    {
        "page_id",
        "record_id",
        "page_ids",
        "record_ids",
        "example_record_ids",
        "document_id",
    }
)


class BadCall(ValueError):
    """Raised when a model supplies invalid arguments to a tool."""


@dataclass(frozen=True)
class Param:
    """Declarative parameter specification with strict JSON Schema export and parsing."""

    name: str
    kind: str
    description: str
    required: bool = False
    options: tuple[str, ...] = ()
    low: int = 1
    high: int = 1
    default: int = 0

    def schema(self) -> dict[str, Any]:
        """Generate a strict-mode-compatible JSON Schema node for this parameter."""
        if self.kind == "str":
            return {
                "type": "string" if self.required else ["string", "null"],
                "description": self.description,
            }
        if self.kind == "int":
            return {
                "type": "integer" if self.required else ["integer", "null"],
                "description": self.description,
            }
        if self.kind == "enum":
            if self.required:
                return {
                    "type": "string",
                    "enum": list(self.options),
                    "description": self.description,
                }
            return {
                "type": ["string", "null"],
                "enum": [*self.options, None],
                "description": self.description,
            }
        if self.kind == "list":
            return {
                "type": "array" if self.required else ["array", "null"],
                "items": {"type": "string"},
                "description": self.description,
            }
        raise ValueError(f"Unsupported Param kind: {self.kind!r}")

    def parse(self, raw: Any) -> Any:
        """Validate and normalize a raw argument value, raising BadCall on invalid input."""
        if raw is None:
            if self.required:
                raise BadCall(f"Missing required parameter '{self.name}'.")
            return self.default if self.kind == "int" else None

        if self.kind == "str":
            if not isinstance(raw, str):
                raise BadCall(f"Parameter '{self.name}' must be a string.")
            cleaned = raw.strip()
            if not cleaned:
                if self.required:
                    raise BadCall(f"Parameter '{self.name}' must not be empty.")
                return None
            return cleaned

        if self.kind == "int":
            if type(raw) is not int:
                raise BadCall(f"Parameter '{self.name}' must be an integer.")
            if not (self.low <= raw <= self.high):
                raise BadCall(
                    f"Parameter '{self.name}' must be between {self.low} and {self.high}."
                )
            return raw

        if self.kind == "enum":
            if not isinstance(raw, str):
                raise BadCall(f"Parameter '{self.name}' must be a string.")
            cleaned = raw.strip()
            if cleaned not in self.options:
                allowed = ", ".join(self.options)
                raise BadCall(f"Parameter '{self.name}' must be one of: {allowed}.")
            return cleaned

        if self.kind == "list":
            if not isinstance(raw, list):
                raise BadCall(f"Parameter '{self.name}' must be a list of strings.")
            items: list[str] = []
            seen: set[str] = set()
            for entry in raw:
                if not isinstance(entry, str) or not entry.strip():
                    raise BadCall(f"Parameter '{self.name}' must contain only non-empty strings.")
                cleaned = entry.strip()
                if cleaned not in seen:
                    seen.add(cleaned)
                    items.append(cleaned)
            if not (self.low <= len(items) <= self.high):
                raise BadCall(
                    f"Parameter '{self.name}' must have between {self.low} and {self.high} items."
                )
            return items

        raise ValueError(f"Unsupported Param kind: {self.kind!r}")


@dataclass(frozen=True)
class Tool:
    """Declarative read-only tool specification with strict OpenAI function schema."""

    name: str
    description: str
    params: tuple[Param, ...]

    def schema(self) -> dict[str, Any]:
        """Generate a strict OpenAI-style function tool schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {param.name: param.schema() for param in self.params},
                    "required": [param.name for param in self.params],
                    "additionalProperties": False,
                },
            },
        }

    def parse(self, args: Any) -> dict[str, Any]:
        """Validate a raw arguments mapping against this tool's parameter declarations."""
        if not isinstance(args, Mapping):
            raise BadCall("Tool arguments must be a JSON object.")
        known = {param.name for param in self.params}
        unknown = [key for key in args if key not in known]
        if unknown:
            raise BadCall(f"Unknown parameter(s): {', '.join(sorted(str(k) for k in unknown))}.")
        return {param.name: param.parse(args.get(param.name)) for param in self.params}


@dataclass
class Evidence:
    """Per-turn evidence ledger populated exclusively by tool results."""

    pages: dict[str, PageInfo] = field(default_factory=dict)
    records: dict[str, Record] = field(default_factory=dict)
    facts: list[str] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    round: int = 0


def walk(node: Any, facts: list[str]) -> None:
    """Collect strings and numbers from a tool payload, excluding ID fields."""
    if isinstance(node, Mapping):
        for key, value in node.items():
            if key in ID_FIELDS:
                continue
            walk(value, facts)
    elif isinstance(node, (list, tuple)):
        for item in node:
            walk(item, facts)
    elif isinstance(node, str):
        if node:
            facts.append(node)
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        facts.append(str(node))


def _record_dict(rec: Record) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "record_id": rec.id,
        "page_id": rec.page_id,
        "product_code": rec.product_code,
        "property": rec.property,
        "value": rec.value,
        "status": rec.status,
    }
    if rec.unit:
        payload["unit"] = rec.unit
    if rec.tolerance:
        payload["tolerance"] = rec.tolerance
    if rec.conditions:
        payload["conditions"] = rec.conditions
    if rec.note:
        payload["note"] = rec.note
    return payload


def _property_matches(record_property: str, filters: list[str]) -> bool:
    prop_tokens = normalize(record_property).split()
    if not prop_tokens:
        return False
    for raw_filter in filters:
        filter_tokens = normalize(raw_filter).split()
        if not filter_tokens:
            continue
        all_matched = True
        for token in filter_tokens:
            if len(token) >= 4 and token.isascii() and token.isalpha():
                singular = token[:-1] if len(token) >= 5 and token.endswith("s") else token
                matched = any(rt.startswith(token) or rt.startswith(singular) for rt in prop_tokens)
            else:
                matched = token in prop_tokens
            if not matched:
                all_matched = False
                break
        if all_matched:
            return True
    return False


def _window_similarity(query_norm: str, query_code: str, value: str, field_name: str) -> float:
    val_norm = normalize(value)
    if not val_norm:
        return 0.0
    best = SequenceMatcher(None, query_norm, val_norm).ratio()
    if field_name == "code" and query_code:
        val_code = code_key(value)
        if val_code:
            best = max(best, SequenceMatcher(None, query_code, val_code).ratio())

    q_words = query_norm.split()
    v_words = val_norm.split()
    if q_words and len(v_words) > len(q_words):
        width = len(q_words)
        for idx in range(len(v_words) - width + 1):
            window = " ".join(v_words[idx : idx + width])
            score = SequenceMatcher(None, query_norm, window).ratio()
            if score > best:
                best = score
    return best


def _require_searchable(name: str, value: str | None) -> None:
    if value is not None and not normalize(value):
        raise BadCall(f"Parameter '{name}' must contain searchable words.")


def _tool_search_pages(
    store: Store,
    role: str,
    args: dict[str, Any],
    evidence: Evidence,
) -> dict[str, Any]:
    text: str | None = args["text"]
    customer: str | None = args["customer"]
    seller: str | None = args["seller"]
    material: str | None = args["material"]
    code: str | None = args["code"]
    doc_type: str | None = args["doc_type"]
    limit: int = args["limit"]

    for field_name, val in (
        ("text", text),
        ("customer", customer),
        ("seller", seller),
        ("material", material),
    ):
        _require_searchable(field_name, val)

    if code is not None and not code_key(code):
        raise BadCall("Parameter 'code' must contain letters or digits.")

    if not any((text, customer, seller, material, code, doc_type)):
        raise BadCall(
            "Provide at least one searchable filter, document type, or alphanumeric code."
        )

    total, pages = store.search_pages(
        role,
        text=text,
        customer=customer,
        seller=seller,
        material=material,
        code=code,
        doc_type=doc_type,
        limit=limit,
    )
    warns = store.warnings(role, [p.id for p in pages])
    cards: list[dict[str, Any]] = []
    for page in pages:
        evidence.pages[page.id] = page
        cards.append(
            {
                "page_id": page.id,
                "code": page.product_code,
                "title": page.product_title,
                "material": page.material,
                "description": page.description[:200],
                "customer": page.customer,
                "seller": page.seller,
                "doc_type": page.doc_type,
                "file": page.file_name,
                "page": page.physical_page,
                "warnings": [flag.kind for flag in warns.get(page.id, ())],
            }
        )
    return {
        "total": total,
        "shown": len(cards),
        "pages": cards,
        "truncated": total > len(cards),
    }


def _tool_search_values(
    store: Store,
    role: str,
    args: dict[str, Any],
    evidence: Evidence,
) -> dict[str, Any]:
    prop: str | None = args["property"]
    val: str | None = args["value"]
    page_ids: list[str] | None = args["page_ids"]
    doc_type: str | None = args["doc_type"]
    limit: int = args["limit"]

    _require_searchable("property", prop)
    _require_searchable("value", val)
    if prop is None and val is None:
        raise BadCall("Provide 'property' or 'value' with searchable words.")

    total, recs = store.search_values(
        role,
        property=prop,
        value=val,
        page_ids=page_ids,
        doc_type=doc_type,
        limit=limit,
    )
    pages = store.pages(role, [rec.page_id for rec in recs])
    evidence.pages.update(pages)
    for rec in recs:
        evidence.records[rec.id] = rec

    page_map = {
        page.id: {
            "code": page.product_code,
            "title": page.product_title,
            "file": page.file_name,
            "page": page.physical_page,
            "doc_type": page.doc_type,
        }
        for page in pages.values()
    }
    return {
        "total": total,
        "shown": len(recs),
        "records": [_record_dict(rec) for rec in recs],
        "pages": page_map,
        "truncated": total > len(recs),
    }


def _tool_get_page_records(
    store: Store,
    role: str,
    args: dict[str, Any],
    evidence: Evidence,
) -> dict[str, Any]:
    page_ids: list[str] = args["page_ids"]
    properties: list[str] | None = args["properties"]

    found_pages = store.pages(role, page_ids)
    not_found = [pid for pid in page_ids if pid not in found_pages]
    recs_by_page = store.records(role, list(found_pages))
    warns_by_page = store.warnings(role, list(found_pages))

    remaining = MAX_RECORDS_PER_READ
    truncated = False
    out_pages: list[dict[str, Any]] = []

    for pid, page in found_pages.items():
        page_recs = recs_by_page.get(pid, [])
        if properties:
            matched_values = [
                rec
                for rec in page_recs
                if rec.origin != "document" and _property_matches(rec.property, properties)
            ]
            if matched_values:
                matched_ids = {rec.id for rec in matched_values}
                selected = [
                    rec for rec in page_recs if rec.origin == "document" or rec.id in matched_ids
                ]
            else:
                selected = page_recs
        else:
            selected = page_recs

        kept = selected[:remaining]
        if len(kept) < len(selected):
            truncated = True
        remaining -= len(kept)

        evidence.pages[page.id] = page
        for rec in kept:
            evidence.records[rec.id] = rec

        out_pages.append(
            {
                "page_id": page.id,
                "code": page.product_code,
                "title": page.product_title,
                "material": page.material,
                "description": page.description,
                "identity_note": page.identity_note,
                "customer": page.customer,
                "seller": page.seller,
                "doc_type": page.doc_type,
                "file": page.file_name,
                "page": page.physical_page,
                "warnings": [
                    {"kind": flag.kind, "text": flag.text}
                    for flag in warns_by_page.get(page.id, ())
                ],
                "records": [_record_dict(rec) for rec in kept],
            }
        )

    return {
        "pages": out_pages,
        "not_found": not_found,
        "truncated": truncated,
    }


def _tool_suggest_similar(
    store: Store,
    role: str,
    args: dict[str, Any],
    evidence: Evidence,
) -> dict[str, Any]:
    del evidence
    text: str = args["text"]
    field_filter: str = args["field"] or "any"

    if LONG_DIGITS.search(text):
        return {
            "suggestions": [],
            "note": "Numeric item codes are matched exactly only.",
        }

    query_norm = normalize(text)
    if not query_norm:
        raise BadCall("Parameter 'text' must contain searchable words.")
    query_code = code_key(text)

    grouped: dict[tuple[str, str], list[str]] = {}
    for field_name, value, page_id in store.vocabulary(role):
        if field_filter != "any" and field_name != field_filter:
            continue
        if code_key(value).isdigit():
            continue
        pages_for_entry = grouped.setdefault((field_name, value), [])
        if page_id not in pages_for_entry:
            pages_for_entry.append(page_id)

    best_by_value: dict[str, tuple[float, str, str, list[str]]] = {}
    for (field_name, value), page_ids in grouped.items():
        score = _window_similarity(query_norm, query_code, value, field_name)
        if score < MIN_SCORE:
            continue
        dedup_key = normalize(value)
        existing = best_by_value.get(dedup_key)
        if (
            existing is None
            or score > existing[0]
            or (score == existing[0] and existing[2] == "title" and field_name != "title")
        ):
            best_by_value[dedup_key] = (score, value, field_name, page_ids[:MAX_SUGGESTION_PAGES])

    ranked = sorted(best_by_value.values(), key=lambda item: (-item[0], item[1]))
    suggestions = [
        {
            "value": value,
            "field": field_name,
            "score": round(score, 2),
            "page_ids": page_ids,
        }
        for score, value, field_name, page_ids in ranked[:MAX_SUGGESTIONS]
    ]
    return {"suggestions": suggestions}


def _tool_count_summary(
    store: Store,
    role: str,
    args: dict[str, Any],
    evidence: Evidence,
) -> dict[str, Any]:
    group_by: str = args["group_by"]
    top: int = args["top"]

    summary = store.count_summary(role, group_by, top=top)
    example_ids: list[str] = []
    for group in summary["groups"]:
        example_ids.extend(group.get("example_record_ids", ()))

    if example_ids:
        recs = store.record_list(role, example_ids)
        pages = store.pages(role, [rec.page_id for rec in recs])
        for rec in recs:
            evidence.records[rec.id] = rec
        evidence.pages.update(pages)

    return {**summary, "shown": len(summary["groups"])}


_TOOL_SPECS: tuple[Tool, ...] = (
    Tool(
        name="search_pages",
        description=(
            "Search role-visible technical document pages by text, customer, sales rep, "
            "material, product code, or document type."
        ),
        params=(
            Param("text", "str", "Free-text keywords across page title, description, and fields."),
            Param("customer", "str", "Customer or client name filter."),
            Param("seller", "str", "Sales rep or seller name filter."),
            Param("material", "str", "Material name filter."),
            Param("code", "str", "Product code or alphanumeric part number."),
            Param(
                "doc_type",
                "enum",
                "Document type filter.",
                options=DOC_TYPE_VALUES,
            ),
            Param(
                "limit",
                "int",
                "Maximum number of pages to return (1-25, default 10).",
                low=1,
                high=25,
                default=10,
            ),
        ),
    ),
    Tool(
        name="search_values",
        description=(
            "Search extracted technical property/value records across visible pages, "
            "optionally restricted to specific page IDs or document type."
        ),
        params=(
            Param("property", "str", "Property name to match (for example Operating Temperature)."),
            Param("value", "str", "Value, unit, condition, or application text to match."),
            Param(
                "page_ids",
                "list",
                "Optional list of 1 to 50 page IDs to filter.",
                low=1,
                high=50,
            ),
            Param(
                "doc_type",
                "enum",
                "Document type filter.",
                options=DOC_TYPE_VALUES,
            ),
            Param(
                "limit",
                "int",
                "Maximum number of records to return (1-50, default 20).",
                low=1,
                high=50,
                default=20,
            ),
        ),
    ),
    Tool(
        name="get_page_records",
        description=(
            "Read full page details, warnings, and extracted records for 1 to 5 page IDs, "
            "optionally filtering value records by property names."
        ),
        params=(
            Param(
                "page_ids",
                "list",
                "List of 1 to 5 page IDs to inspect.",
                required=True,
                low=1,
                high=5,
            ),
            Param(
                "properties",
                "list",
                "Optional list of 1 to 10 property names to keep alongside identity fields.",
                low=1,
                high=10,
            ),
        ),
    ),
    Tool(
        name="suggest_similar",
        description=(
            "Suggest close spelling matches in visible vocabulary when a lookup returns no hits. "
            "Never matches numeric-only item codes."
        ),
        params=(
            Param(
                "text", "str", "Misspelled name, material, title, code, or property.", required=True
            ),
            Param(
                "field",
                "enum",
                "Optional vocabulary field to search (default any).",
                options=SUGGEST_FIELDS,
            ),
        ),
    ),
    Tool(
        name="count_summary",
        description=(
            "Return exact SQL document and page counts grouped by written variants of "
            "material, customer, seller, or doc_type."
        ),
        params=(
            Param(
                "group_by",
                "enum",
                "Field to group exact written variants by.",
                required=True,
                options=COUNT_FIELDS,
            ),
            Param(
                "top",
                "int",
                "Maximum number of groups to return (1-20, default 20).",
                low=1,
                high=20,
                default=20,
            ),
        ),
    ),
)

_HANDLERS: dict[str, Callable[[Store, str, dict[str, Any], Evidence], dict[str, Any]]] = {
    "search_pages": _tool_search_pages,
    "search_values": _tool_search_values,
    "get_page_records": _tool_get_page_records,
    "suggest_similar": _tool_suggest_similar,
    "count_summary": _tool_count_summary,
}

BY_NAME: dict[str, Tool] = {tool.name: tool for tool in _TOOL_SPECS}
TOOLS: list[dict[str, Any]] = [tool.schema() for tool in _TOOL_SPECS]


def _summarize_call(name: str, result: dict[str, Any]) -> dict[str, Any]:
    if "error" in result:
        return {"ok": False, "error": result["error"]}
    summary: dict[str, Any] = {"ok": True}
    if name in ("search_pages", "search_values"):
        summary["hits"] = result.get("shown", 0)
        summary["shown"] = result.get("shown", 0)
        summary["total"] = result.get("total", 0)
    elif name == "get_page_records":
        pages = result.get("pages", ())
        rec_count = sum(len(p.get("records", ())) for p in pages)
        summary["pages"] = len(pages)
        summary["returned"] = rec_count
        summary["not_found"] = len(result.get("not_found", ()))
    elif name == "suggest_similar":
        count = len(result.get("suggestions", ()))
        summary["hits"] = count
        summary["suggestions"] = count
    elif name == "count_summary":
        summary["returned"] = result.get("shown", 0)
        summary["shown"] = result.get("shown", 0)
        summary["groups_total"] = result.get("groups_total", 0)
    return summary


def run_tool(
    store: Store,
    role: str,
    name: str,
    raw_args: str | Mapping[str, Any],
    evidence: Evidence,
) -> dict[str, Any]:
    """Parse args, execute a read-only tool, record trace/facts, and never raise BadCall."""
    tool = BY_NAME.get(name)
    if tool is None:
        result = {"error": f"Unknown tool: {name}"}
        evidence.calls.append(
            {
                "round": evidence.round,
                "tool": name,
                "args": raw_args,
                **_summarize_call(name, result),
            }
        )
        return result

    parsed_args: dict[str, Any] | None = None
    try:
        if isinstance(raw_args, str):
            try:
                decoded = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError as exc:
                raise BadCall(f"Invalid JSON arguments: {exc.msg}.") from exc
        else:
            decoded = raw_args
        parsed_args = tool.parse(decoded)
        handler = _HANDLERS[name]
        result = handler(store, role, parsed_args, evidence)
    except BadCall as exc:
        result = {"error": str(exc)}
        evidence.calls.append(
            {
                "round": evidence.round,
                "tool": name,
                "args": parsed_args if parsed_args is not None else raw_args,
                **_summarize_call(name, result),
            }
        )
        return result

    walk(result, evidence.facts)
    evidence.calls.append(
        {
            "round": evidence.round,
            "tool": name,
            "args": {k: v for k, v in parsed_args.items() if v is not None},
            **_summarize_call(name, result),
        }
    )
    return result
