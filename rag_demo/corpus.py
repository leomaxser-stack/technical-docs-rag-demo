"""Corpus domain model, text normalization, date parsing, and role-scoped warnings."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Any

ROLES: dict[str, str] = {"general": "General", "engineering": "Engineering"}
DOC_TYPES: dict[str, str] = {
    "technical-sheets": "Technical Sheet",
    "product-drawings": "Product Drawing",
    "catalogs-and-brochures": "Catalog / Brochure",
    "forms": "Form",
}
OTHER_DOC_TYPE = "Other"
CUSTOMER_PROPERTIES = frozenset(("customer", "client"))
SELLER_PROPERTIES = frozenset(("sales rep", "salesperson", "seller"))
DOCUMENT_FIELDS = (
    ("Code", "product_code"),
    ("Title", "product_title"),
    ("Description", "description"),
    ("Material", "material"),
)

VALID_FLAG_KINDS = frozenset(("draft", "blank_form", "older_version", "conflict"))
VALID_FLAG_SOURCES = frozenset(("extractor", "dates", "curation"))
VALID_RECORD_STATUSES = frozenset(("stated", "blank", "conflict"))
VALID_RECORD_ORIGINS = frozenset(("document", "value"))

_DOTTED_ACRONYM_RE = re.compile(r"(?<![a-z0-9])(?:[a-z]\.){2,}[a-z]?\.?")
_NON_ALNUM_RE = re.compile(r"[\W_]+")
_DOC_SUFFIX_RE = re.compile(r"(?:\s+\[[0-9a-fA-F]{8}\])?\.pdf$", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)")
_DMY_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})/(\d{1,2})/(\d{2}|\d{4})(?!\d)")


def strip_doc_suffix(file_name: str) -> str:
    """Strip trailing ' [8-hex].pdf' (or '.pdf') from a PDF filename."""
    return _DOC_SUFFIX_RE.sub("", file_name)


def normalize(text: str) -> str:
    """Normalize text for matching: strip diacritics, lowercase, collapse acronyms, tidy spaces."""
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    lowered = stripped.lower()
    collapsed = _DOTTED_ACRONYM_RE.sub(lambda m: m.group(0).replace(".", ""), lowered)
    return _NON_ALNUM_RE.sub(" ", collapsed).strip()


def code_key(code: str) -> str:
    """Return uppercase alphanumeric key derived from normalized product code."""
    return "".join(ch for ch in normalize(code) if ch.isalnum()).upper()


def doc_type_of(relative_path: str) -> str:
    """Map the folder directly under 'ready/' in a relative path to a document type label."""
    parts = PurePosixPath(relative_path.replace("\\", "/")).parts
    for idx, part in enumerate(parts):
        if part.lower() == "ready" and idx + 2 < len(parts):
            return DOC_TYPES.get(parts[idx + 1].lower(), OTHER_DOC_TYPE)
    return OTHER_DOC_TYPE


def parse_dates(*texts: str) -> tuple[date, ...]:
    """Parse YYYY-MM-DD and DD/MM/YYYY (or DD/MM/YY) dates, ignoring malformed tokens."""
    found: set[date] = set()
    for text in texts:
        if not text:
            continue
        for match in _ISO_DATE_RE.finditer(text):
            year, month, day = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
            if 1900 <= year <= 2100:
                try:
                    found.add(date(year, month, day))
                except ValueError:
                    continue
        for match in _DMY_DATE_RE.finditer(text):
            day, month, raw_year = int(match.group(1)), int(match.group(2)), match.group(3)
            year = int(raw_year)
            if len(raw_year) == 2:
                year = 2000 + year if year < 70 else 1900 + year
            if 1900 <= year <= 2100:
                try:
                    found.add(date(year, month, day))
                except ValueError:
                    continue
    return tuple(sorted(found))


@dataclass(frozen=True)
class Flag:
    """Warning attached to a page from extractor output, date comparison, or curation."""

    kind: str
    text: str
    source: str


@dataclass(frozen=True)
class Record:
    """Single document-level or extracted technical value record on a page."""

    id: str
    page_id: str
    product_code: str
    property: str
    value: str
    unit: str
    tolerance: str
    conditions: str
    status: str
    note: str
    origin: str


@dataclass(frozen=True)
class Page:
    """Single rendered and extracted page belonging to a technical document."""

    id: str
    document_id: str
    file_name: str
    physical_page: int
    pdf_path: Path
    image_path: Path
    product_code: str
    product_title: str
    material: str
    description: str
    identity_note: str
    dates: tuple[date, ...]
    restricted: bool
    flags: tuple[Flag, ...]
    older_note: str
    doc_type: str
    customer: str
    seller: str
    material_record_id: str
    customer_record_id: str
    seller_record_id: str

    @property
    def stem(self) -> str:
        """Filename without trailing ' [8-hex].pdf'."""
        return strip_doc_suffix(self.file_name)


def older_version(page: Page, visible_pages: Iterable[Page]) -> tuple[Flag, ...]:
    """Compute role-scoped older-version warning using only pages visible to the caller's role."""
    key = code_key(page.product_code)
    dated_partners: list[Page] = []
    if key:
        for other in visible_pages:
            if other.id != page.id and other.dates and code_key(other.product_code) == key:
                dated_partners.append(other)

    if page.dates and dated_partners:
        page_max = max(page.dates)
        newest = max(
            dated_partners,
            key=lambda p: (max(p.dates), p.file_name, p.physical_page),
        )
        newest_date = max(newest.dates)
        if newest_date > page_max:
            return (
                Flag(
                    kind="older_version",
                    text=(
                        f"Older revision: product code {page.product_code} appears with a newer "
                        f'date ({newest_date}) in "{newest.file_name}", '
                        f"page {newest.physical_page}."
                    ),
                    source="dates",
                ),
            )
        return ()

    if page.older_note:
        return (Flag(kind="older_version", text=page.older_note, source="curation"),)
    return ()


def static_flags(
    document: Mapping[str, Any],
    records: Sequence[Record],
    curation: Mapping[str, Any] | None = None,
) -> tuple[Flag, ...]:
    """Build non-role-dependent page flags from extractor metadata, conflicts, and curation."""
    curation_map = curation or {}
    flags: list[Flag] = []

    if document.get("is_draft"):
        flags.append(Flag(kind="draft", text="This page is marked as a draft.", source="extractor"))
    elif curation_map.get("draft"):
        raw = curation_map["draft"]
        text = (
            raw.strip()
            if isinstance(raw, str) and raw.strip()
            else "This page is marked as a draft."
        )
        flags.append(Flag(kind="draft", text=text, source="curation"))

    if document.get("is_blank_form"):
        flags.append(Flag(kind="blank_form", text="This page is a blank form.", source="extractor"))
    elif curation_map.get("blank_form"):
        raw = curation_map["blank_form"]
        text = raw.strip() if isinstance(raw, str) and raw.strip() else "This page is a blank form."
        flags.append(Flag(kind="blank_form", text=text, source="curation"))

    conflicts_by_prop: dict[str, list[str]] = {}
    for rec in records:
        if rec.status != "conflict":
            continue
        formatted = f"{rec.value} {rec.unit}".strip() if rec.unit else rec.value
        values = conflicts_by_prop.setdefault(rec.property, [])
        if formatted and formatted not in values:
            values.append(formatted)

    if conflicts_by_prop:
        detail = "; ".join(
            f"{prop}: {' / '.join(vals)}" for prop, vals in conflicts_by_prop.items()
        )
        flags.append(
            Flag(
                kind="conflict",
                text=f"Conflicting values on this page ({detail}).",
                source="extractor",
            )
        )

    if curation_map.get("conflict"):
        raw = curation_map["conflict"]
        text = (
            raw.strip()
            if isinstance(raw, str) and raw.strip()
            else "Conflicting values noted in curation."
        )
        flags.append(Flag(kind="conflict", text=text, source="curation"))

    return tuple(flags)


@dataclass
class Corpus:
    """In-memory loaded technical corpus with role-scoped visibility and warning caches."""

    label: str
    pages: tuple[Page, ...]
    records: tuple[Record, ...]
    restricted_documents: frozenset[str]
    _visible_cache: dict[str, tuple[Page, ...]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _flags_cache: dict[str, dict[str, tuple[Flag, ...]]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def visible(self, role: str) -> tuple[Page, ...]:
        """Return pages visible to the given role, cached per role."""
        if role not in ROLES:
            raise ValueError(f"Unknown role: {role!r}")
        cached = self._visible_cache.get(role)
        if cached is not None:
            return cached
        if role == "engineering":
            result = self.pages
        else:
            result = tuple(page for page in self.pages if not page.restricted)
        self._visible_cache[role] = result
        return result

    def flags(self, role: str) -> dict[str, tuple[Flag, ...]]:
        """Return static plus role-scoped older-version flags per visible page, cached per role."""
        if role not in ROLES:
            raise ValueError(f"Unknown role: {role!r}")
        cached = self._flags_cache.get(role)
        if cached is not None:
            return cached
        visible_pages = self.visible(role)
        result = {
            page.id: page.flags + older_version(page, visible_pages) for page in visible_pages
        }
        self._flags_cache[role] = result
        return result


def _resolve_relative(base_dir: Path, raw_path: str) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    return (base_dir / candidate).resolve()


def _extract_date_texts(document: Mapping[str, Any]) -> list[str]:
    texts: list[str] = []
    for key in ("date", "elaboration_date", "drawing_date", "revision_date"):
        val = document.get(key)
        if isinstance(val, str) and val.strip():
            texts.append(val)
    extra_dates = document.get("dates")
    if isinstance(extra_dates, list):
        texts.extend(str(item) for item in extra_dates if item)
    return texts


def load_corpus(config_path: Path | str) -> Corpus:
    """Load corpus configuration, selection manifest, and extracted page records from disk."""
    cfg_path = Path(config_path).resolve()
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    base_dir = cfg_path.parent

    label = str(config.get("label") or cfg_path.stem)
    sources = config.get("sources") or ["."]
    selection_file = str(config.get("selection_file") or "selection.json")
    extractor_rel = str(config.get("extractor_dir") or "results/extractor/run1")
    renders_rel = str(config.get("renders_dir") or "renders")
    restricted_documents = frozenset(
        str(doc_id) for doc_id in config.get("restricted_documents", ())
    )
    curation_by_page: Mapping[str, Mapping[str, Any]] = config.get("curation") or {}

    pages: list[Page] = []
    all_records: list[Record] = []

    for src in sources:
        source_dir = _resolve_relative(base_dir, str(src))
        selection_path = _resolve_relative(source_dir, selection_file)
        selection = json.loads(selection_path.read_text(encoding="utf-8"))

        pdf_root = _resolve_relative(source_dir, str(selection.get("root") or "pdfs"))
        renders_dir = _resolve_relative(source_dir, renders_rel)
        extractor_dir = _resolve_relative(source_dir, extractor_rel)

        for entry in selection.get("pages", ()):
            page_id = str(entry["page_id"])
            document_id = str(entry["document_id"])
            relative_path = str(entry["relative_path"])
            physical_page = int(entry.get("physical_page", 1))
            image_name = str(entry.get("image") or f"{page_id}.png")

            pdf_path = _resolve_relative(pdf_root, relative_path)
            image_path = _resolve_relative(renders_dir, image_name)
            file_name = PurePosixPath(relative_path.replace("\\", "/")).name
            doc_type = doc_type_of(relative_path)

            extract_path = extractor_dir / f"{page_id}.json"
            payload = json.loads(extract_path.read_text(encoding="utf-8"))
            document: Mapping[str, Any] = payload.get("document") or {}
            raw_values: Sequence[Mapping[str, Any]] = payload.get("values") or ()

            product_code = str(document.get("product_code") or "").strip()
            product_title = str(document.get("product_title") or "").strip()
            material = str(document.get("material") or "").strip()
            description = str(document.get("description") or "").strip()
            identity_note = str(document.get("identity_note") or "").strip()

            page_records: list[Record] = []
            material_record_id = ""
            doc_field_values = {
                "product_code": product_code,
                "product_title": product_title,
                "description": description,
                "material": material,
            }
            doc_idx = 0
            for prop_label, attr_name in DOCUMENT_FIELDS:
                val = doc_field_values[attr_name]
                if not val:
                    continue
                doc_idx += 1
                rec = Record(
                    id=f"{page_id}:d{doc_idx}",
                    page_id=page_id,
                    product_code=product_code,
                    property=prop_label,
                    value=val,
                    unit="",
                    tolerance="",
                    conditions="",
                    status="stated",
                    note="",
                    origin="document",
                )
                page_records.append(rec)
                if attr_name == "material":
                    material_record_id = rec.id

            customer = ""
            customer_record_id = ""
            seller = ""
            seller_record_id = ""
            for val_idx, item in enumerate(raw_values, start=1):
                rec_status = str(item.get("status") or "stated").strip()
                if rec_status not in VALID_RECORD_STATUSES:
                    raise ValueError(
                        f"Invalid record status {rec_status!r} on page {page_id}, value #{val_idx}"
                    )
                rec_code = str(item.get("product_code") or "").strip() or product_code
                rec_prop = str(item.get("property") or "").strip()
                rec_val = str(item.get("value") or "").strip()
                rec = Record(
                    id=f"{page_id}:v{val_idx}",
                    page_id=page_id,
                    product_code=rec_code,
                    property=rec_prop,
                    value=rec_val,
                    unit=str(item.get("unit") or "").strip(),
                    tolerance=str(item.get("tolerance") or "").strip(),
                    conditions=str(item.get("conditions") or "").strip(),
                    status=rec_status,
                    note=str(item.get("note") or "").strip(),
                    origin="value",
                )
                page_records.append(rec)

                if rec_status != "blank" and rec_val:
                    prop_norm = normalize(rec_prop)
                    if not customer and prop_norm in CUSTOMER_PROPERTIES:
                        customer = rec_val
                        customer_record_id = rec.id
                    if not seller and prop_norm in SELLER_PROPERTIES:
                        seller = rec_val
                        seller_record_id = rec.id

            page_curation = curation_by_page.get(page_id) or {}
            older_raw = page_curation.get("older_version")
            older_note = older_raw.strip() if isinstance(older_raw, str) else ""
            dates = parse_dates(*_extract_date_texts(document))
            flags = static_flags(document, page_records, page_curation)

            pages.append(
                Page(
                    id=page_id,
                    document_id=document_id,
                    file_name=file_name,
                    physical_page=physical_page,
                    pdf_path=pdf_path,
                    image_path=image_path,
                    product_code=product_code,
                    product_title=product_title,
                    material=material,
                    description=description,
                    identity_note=identity_note,
                    dates=dates,
                    restricted=document_id in restricted_documents,
                    flags=flags,
                    older_note=older_note,
                    doc_type=doc_type,
                    customer=customer,
                    seller=seller,
                    material_record_id=material_record_id,
                    customer_record_id=customer_record_id,
                    seller_record_id=seller_record_id,
                )
            )
            all_records.extend(page_records)

    return Corpus(
        label=label,
        pages=tuple(pages),
        records=tuple(all_records),
        restricted_documents=restricted_documents,
    )
