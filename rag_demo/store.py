"""Role-scoped SQLite FTS5 store and atomic database builder."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterable, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag_demo.corpus import (
    DOC_TYPES,
    ROLES,
    Flag,
    Record,
    code_key,
    load_corpus,
    normalize,
    strip_doc_suffix,
)

SCHEMA_VERSION = "1"

SCHEMA_SQL = """
CREATE TABLE meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE documents (
    id TEXT PRIMARY KEY,
    file_name TEXT NOT NULL,
    pdf_path TEXT NOT NULL,
    doc_type TEXT NOT NULL,
    restricted INTEGER NOT NULL
);

CREATE TABLE pages (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id),
    position INTEGER NOT NULL,
    physical_page INTEGER NOT NULL,
    image_path TEXT NOT NULL,
    product_code TEXT NOT NULL,
    product_title TEXT NOT NULL,
    material TEXT NOT NULL,
    description TEXT NOT NULL,
    identity_note TEXT NOT NULL,
    customer TEXT NOT NULL,
    seller TEXT NOT NULL,
    material_key TEXT NOT NULL,
    customer_key TEXT NOT NULL,
    seller_key TEXT NOT NULL,
    material_record_id TEXT NOT NULL,
    customer_record_id TEXT NOT NULL,
    seller_record_id TEXT NOT NULL
);

CREATE TABLE records (
    id TEXT PRIMARY KEY,
    page_id TEXT NOT NULL REFERENCES pages(id),
    position INTEGER NOT NULL,
    product_code TEXT NOT NULL,
    property TEXT NOT NULL,
    value TEXT NOT NULL,
    unit TEXT NOT NULL,
    tolerance TEXT NOT NULL,
    conditions TEXT NOT NULL,
    status TEXT NOT NULL,
    note TEXT NOT NULL,
    origin TEXT NOT NULL
);

CREATE TABLE page_codes (
    page_id TEXT NOT NULL,
    code_key TEXT NOT NULL,
    code TEXT NOT NULL,
    PRIMARY KEY (page_id, code_key)
) WITHOUT ROWID;

CREATE INDEX page_codes_key ON page_codes(code_key);
CREATE INDEX records_page ON records(page_id, position);
CREATE INDEX pages_document ON pages(document_id);

CREATE TABLE visible (
    role TEXT NOT NULL,
    page_id TEXT NOT NULL,
    PRIMARY KEY (role, page_id)
) WITHOUT ROWID;

CREATE TABLE warnings (
    role TEXT NOT NULL,
    page_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    source TEXT NOT NULL
);

CREATE INDEX warnings_role_page ON warnings(role, page_id, position);

CREATE VIRTUAL TABLE page_search USING fts5(
    page_id UNINDEXED,
    code,
    title,
    material,
    description,
    customer,
    seller,
    file,
    tokenize = "unicode61 remove_diacritics 2"
);

CREATE VIRTUAL TABLE record_search USING fts5(
    record_id UNINDEXED,
    page_id UNINDEXED,
    property,
    value,
    tokenize = "unicode61 remove_diacritics 2"
);
"""

_GROUP_SPECS: dict[str, tuple[str, str, str | None]] = {
    "material": ("p.material_key", "p.material", "p.material_record_id"),
    "customer": ("p.customer_key", "p.customer", "p.customer_record_id"),
    "seller": ("p.seller_key", "p.seller", "p.seller_record_id"),
    "doc_type": ("d.doc_type", "d.doc_type", None),
}


def fts_terms(text: str) -> str:
    """Build a safe FTS5 AND query with prefix matching on 4+ char ASCII alphabetic tokens."""
    tokens = normalize(text).split()
    if not tokens:
        return ""
    parts: list[str] = []
    for token in tokens:
        safe = token.replace('"', '""')
        if len(token) >= 4 and token.isascii() and token.isalpha():
            parts.append(f'"{safe}"*')
        else:
            parts.append(f'"{safe}"')
    return " AND ".join(parts)


def fts_phrase(text: str) -> str:
    """Build a safe FTS5 exact-phrase query from normalized text."""
    norm = normalize(text)
    if not norm:
        return ""
    safe = norm.replace('"', '""')
    return f'"{safe}"'


def _resolve_doc_type(doc_type: str) -> str:
    cleaned = doc_type.strip()
    return DOC_TYPES.get(cleaned.lower(), cleaned)


def _check_role(role: str) -> str:
    if role not in ROLES:
        raise ValueError(f"Unknown role: {role!r}")
    return role


def _cleanup_sqlite_files(path: Path) -> None:
    for suffix in ("", "-journal", "-wal", "-shm"):
        candidate = path.with_name(path.name + suffix)
        if candidate.exists():
            candidate.unlink()


@dataclass(frozen=True)
class PageInfo:
    """Role-visible summary metadata for a single technical document page."""

    id: str
    document_id: str
    file_name: str
    physical_page: int
    doc_type: str
    product_code: str
    product_title: str
    material: str
    description: str
    identity_note: str
    customer: str
    seller: str
    restricted: bool = False

    @property
    def display(self) -> str:
        """Human-readable citation label including filename and physical page number."""
        return f"{self.file_name}, page {self.physical_page}"

    @property
    def stem(self) -> str:
        """Filename without trailing ' [8-hex].pdf'."""
        return strip_doc_suffix(self.file_name)


def _row_to_page_info(row: sqlite3.Row) -> PageInfo:
    return PageInfo(
        id=row["id"],
        document_id=row["document_id"],
        file_name=row["file_name"],
        physical_page=row["physical_page"],
        doc_type=row["doc_type"],
        product_code=row["product_code"],
        product_title=row["product_title"],
        material=row["material"],
        description=row["description"],
        identity_note=row["identity_note"],
        customer=row["customer"],
        seller=row["seller"],
        restricted=bool(row["restricted"]),
    )


def _row_to_record(row: sqlite3.Row) -> Record:
    return Record(
        id=row["id"],
        page_id=row["page_id"],
        product_code=row["product_code"],
        property=row["property"],
        value=row["value"],
        unit=row["unit"],
        tolerance=row["tolerance"],
        conditions=row["conditions"],
        status=row["status"],
        note=row["note"],
        origin=row["origin"],
    )


def build_database(config_path: Path | str, db_path: Path | str) -> dict[str, int]:
    """Build the SQLite FTS5 index atomically into a temp file and replace db_path."""
    cfg_path = Path(config_path)
    target_path = Path(db_path)
    corpus = load_corpus(cfg_path)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(target_path.name + ".tmp")
    _cleanup_sqlite_files(tmp_path)

    records_by_page: dict[str, list[Record]] = {}
    for rec in corpus.records:
        records_by_page.setdefault(rec.page_id, []).append(rec)

    try:
        with closing(sqlite3.connect(tmp_path)) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = DELETE")
            conn.executescript(SCHEMA_SQL)

            seen_docs: set[str] = set()
            for page in corpus.pages:
                if page.document_id in seen_docs:
                    continue
                seen_docs.add(page.document_id)
                conn.execute(
                    """
                    INSERT INTO documents (id, file_name, pdf_path, doc_type, restricted)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        page.document_id,
                        page.file_name,
                        str(page.pdf_path.resolve()),
                        page.doc_type,
                        int(page.restricted),
                    ),
                )

            for page_pos, page in enumerate(corpus.pages):
                conn.execute(
                    """
                    INSERT INTO pages (
                        id, document_id, position, physical_page, image_path,
                        product_code, product_title, material, description, identity_note,
                        customer, seller, material_key, customer_key, seller_key,
                        material_record_id, customer_record_id, seller_record_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        page.id,
                        page.document_id,
                        page_pos,
                        page.physical_page,
                        str(page.image_path.resolve()),
                        page.product_code,
                        page.product_title,
                        page.material,
                        page.description,
                        page.identity_note,
                        page.customer,
                        page.seller,
                        normalize(page.material),
                        normalize(page.customer),
                        normalize(page.seller),
                        page.material_record_id,
                        page.customer_record_id,
                        page.seller_record_id,
                    ),
                )

                page_records = records_by_page.get(page.id, [])
                code_entries: dict[str, str] = {}
                if page.product_code:
                    key = code_key(page.product_code)
                    if key:
                        code_entries[key] = page.product_code

                for rec_pos, rec in enumerate(page_records):
                    conn.execute(
                        """
                        INSERT INTO records (
                            id, page_id, position, product_code, property, value,
                            unit, tolerance, conditions, status, note, origin
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            rec.id,
                            rec.page_id,
                            rec_pos,
                            rec.product_code,
                            rec.property,
                            rec.value,
                            rec.unit,
                            rec.tolerance,
                            rec.conditions,
                            rec.status,
                            rec.note,
                            rec.origin,
                        ),
                    )
                    if rec.product_code:
                        key = code_key(rec.product_code)
                        if key and key not in code_entries:
                            code_entries[key] = rec.product_code

                    composite_value = " ".join(
                        part
                        for part in (rec.value, rec.unit, rec.tolerance, rec.conditions, rec.note)
                        if part
                    )
                    conn.execute(
                        """
                        INSERT INTO record_search (record_id, page_id, property, value)
                        VALUES (?, ?, ?, ?)
                        """,
                        (rec.id, rec.page_id, normalize(rec.property), normalize(composite_value)),
                    )

                code_search_terms: list[str] = []
                for key, raw_code in code_entries.items():
                    conn.execute(
                        "INSERT INTO page_codes (page_id, code_key, code) VALUES (?, ?, ?)",
                        (page.id, key, raw_code),
                    )
                    norm_code = normalize(raw_code)
                    if norm_code and norm_code not in code_search_terms:
                        code_search_terms.append(norm_code)
                    compact = key.lower()
                    if compact and compact not in code_search_terms:
                        code_search_terms.append(compact)

                material_values = [
                    r.value for r in page_records if normalize(r.property).startswith("material")
                ]
                extra_doc_values = [
                    r.value
                    for r in page_records
                    if r.origin == "document" and r.property != "Description"
                ]
                conn.execute(
                    """
                    INSERT INTO page_search (
                        page_id, code, title, material, description, customer, seller, file
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        page.id,
                        " ".join(code_search_terms),
                        normalize(" ".join((page.product_title, page.stem))),
                        normalize(" ".join((page.material, *material_values))),
                        normalize(" ".join((page.description, *extra_doc_values))),
                        normalize(page.customer),
                        normalize(page.seller),
                        normalize(page.stem),
                    ),
                )

            for role in ROLES:
                for page in corpus.visible(role):
                    conn.execute(
                        "INSERT INTO visible (role, page_id) VALUES (?, ?)",
                        (role, page.id),
                    )
                for page_id, page_flags in corpus.flags(role).items():
                    for pos, flag in enumerate(page_flags):
                        conn.execute(
                            """
                            INSERT INTO warnings (role, page_id, position, kind, text, source)
                            VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (role, page_id, pos, flag.kind, flag.text, flag.source),
                        )

            counts = {
                "documents": int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]),
                "pages": int(conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0]),
                "records": int(conn.execute("SELECT COUNT(*) FROM records").fetchone()[0]),
                "visible_general": int(
                    conn.execute("SELECT COUNT(*) FROM visible WHERE role = 'general'").fetchone()[
                        0
                    ]
                ),
                "visible_engineering": int(
                    conn.execute(
                        "SELECT COUNT(*) FROM visible WHERE role = 'engineering'"
                    ).fetchone()[0]
                ),
            }

            meta_rows = [
                ("label", corpus.label),
                ("schema_version", SCHEMA_VERSION),
                ("documents", str(counts["documents"])),
                ("pages", str(counts["pages"])),
                ("records", str(counts["records"])),
            ]
            conn.executemany("INSERT INTO meta (key, value) VALUES (?, ?)", meta_rows)
            conn.commit()

        os.replace(tmp_path, target_path)
    except Exception:
        _cleanup_sqlite_files(tmp_path)
        raise

    return counts


class Store:
    """Read-only, role-scoped SQLite FTS5 query interface for technical documents."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Database file not found: {self.path}")
        meta = self.meta()
        self.label = meta.get("label", "")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def _resolve_path(self, raw_path: str) -> Path:
        candidate = Path(raw_path)
        if candidate.is_absolute():
            return candidate
        return (self.path.resolve().parent / candidate).resolve()

    def meta(self) -> dict[str, str]:
        """Return database metadata key-value pairs."""
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT key, value FROM meta ORDER BY key").fetchall()
            return {row["key"]: row["value"] for row in rows}

    def page_image(self, role: str, page_id: str) -> Path | None:
        """Return the rendered PNG path for a page if visible to role, else None."""
        _check_role(role)
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT p.image_path
                FROM pages p
                JOIN visible v ON v.page_id = p.id AND v.role = ?
                WHERE p.id = ?
                """,
                (role, page_id),
            ).fetchone()
            if row is None:
                return None
            return self._resolve_path(row["image_path"])

    def document_pdf(self, role: str, document_id: str) -> Path | None:
        """Return the source PDF path for a document if at least one page is visible to role."""
        _check_role(role)
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT d.pdf_path
                FROM documents d
                WHERE d.id = ?
                  AND EXISTS (
                      SELECT 1
                      FROM pages p
                      JOIN visible v ON v.page_id = p.id AND v.role = ?
                      WHERE p.document_id = d.id
                  )
                """,
                (document_id, role),
            ).fetchone()
            if row is None:
                return None
            return self._resolve_path(row["pdf_path"])

    def pages(self, role: str, ids: Sequence[str] | None = None) -> dict[str, PageInfo]:
        """Fetch role-visible PageInfo entries keyed by page_id."""
        _check_role(role)
        base_select = """
            SELECT
                p.id, p.document_id, d.file_name, p.physical_page, d.doc_type,
                p.product_code, p.product_title, p.material, p.description,
                p.identity_note, p.customer, p.seller, d.restricted
            FROM pages p
            JOIN documents d ON d.id = p.document_id
            JOIN visible v ON v.page_id = p.id AND v.role = ?
        """
        with closing(self._connect()) as conn:
            if ids is None:
                rows = conn.execute(f"{base_select} ORDER BY p.position ASC", (role,)).fetchall()
                return {row["id"]: _row_to_page_info(row) for row in rows}

            unique_ids = list(dict.fromkeys(ids))
            if not unique_ids:
                return {}
            placeholders = ", ".join("?" for _ in unique_ids)
            rows = conn.execute(
                f"{base_select} WHERE p.id IN ({placeholders})",
                [role, *unique_ids],
            ).fetchall()
            by_id = {row["id"]: _row_to_page_info(row) for row in rows}
            return {page_id: by_id[page_id] for page_id in unique_ids if page_id in by_id}

    def records(self, role: str, page_ids: Sequence[str]) -> dict[str, list[Record]]:
        """Fetch ordered extracted records grouped by visible page_id."""
        _check_role(role)
        unique_ids = list(dict.fromkeys(page_ids))
        if not unique_ids:
            return {}
        placeholders = ", ".join("?" for _ in unique_ids)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"""
                SELECT
                    r.id, r.page_id, r.product_code, r.property, r.value,
                    r.unit, r.tolerance, r.conditions, r.status, r.note, r.origin
                FROM records r
                JOIN visible v ON v.page_id = r.page_id AND v.role = ?
                WHERE r.page_id IN ({placeholders})
                ORDER BY r.position ASC
                """,
                [role, *unique_ids],
            ).fetchall()
        grouped: dict[str, list[Record]] = {}
        for row in rows:
            grouped.setdefault(row["page_id"], []).append(_row_to_record(row))
        return {page_id: grouped[page_id] for page_id in unique_ids if page_id in grouped}

    def warnings(self, role: str, page_ids: Sequence[str]) -> dict[str, list[Flag]]:
        """Fetch role-scoped warning flags grouped by visible page_id."""
        _check_role(role)
        unique_ids = list(dict.fromkeys(page_ids))
        if not unique_ids:
            return {}
        placeholders = ", ".join("?" for _ in unique_ids)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"""
                SELECT w.page_id, w.kind, w.text, w.source
                FROM warnings w
                JOIN visible v ON v.page_id = w.page_id AND v.role = ?
                WHERE w.role = ?
                  AND w.page_id IN ({placeholders})
                ORDER BY w.position ASC
                """,
                [role, role, *unique_ids],
            ).fetchall()
        grouped: dict[str, list[Flag]] = {}
        for row in rows:
            grouped.setdefault(row["page_id"], []).append(
                Flag(kind=row["kind"], text=row["text"], source=row["source"])
            )
        return {page_id: grouped[page_id] for page_id in unique_ids if page_id in grouped}

    def visible_item_codes(self, role: str, keys: Iterable[str]) -> set[str]:
        """Return visible code_key values matching candidate product codes or code keys."""
        _check_role(role)
        normalized_keys = list(dict.fromkeys(code_key(k) for k in keys if code_key(k)))
        if not normalized_keys:
            return set()
        placeholders = ", ".join("?" for _ in normalized_keys)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"""
                SELECT DISTINCT pc.code_key
                FROM page_codes pc
                JOIN visible v ON v.page_id = pc.page_id AND v.role = ?
                WHERE pc.code_key IN ({placeholders})
                """,
                [role, *normalized_keys],
            ).fetchall()
        return {row["code_key"] for row in rows}

    def search_pages(
        self,
        role: str,
        *,
        text: str | None = None,
        customer: str | None = None,
        seller: str | None = None,
        material: str | None = None,
        code: str | None = None,
        doc_type: str | None = None,
        limit: int = 10,
    ) -> tuple[int, list[PageInfo]]:
        """Return (total, pages) for role-visible pages matching all provided filters."""
        _check_role(role)
        ctes: list[str] = []
        cte_params: list[Any] = []
        joins = [
            "JOIN documents d ON d.id = p.document_id",
            "JOIN visible v ON v.page_id = p.id",
        ]
        where_clauses = ["v.role = ?"]
        params: list[Any] = [role]
        order_by = "p.position ASC"

        if text and text.strip():
            query = fts_terms(text)
            if not query:
                return 0, []
            ctes.append(
                "text_hits AS ("
                "SELECT page_id, bm25(page_search) AS rank "
                "FROM page_search WHERE page_search MATCH ?"
                ")"
            )
            cte_params.append(query)
            joins.append("JOIN text_hits th ON th.page_id = p.id")
            order_by = "th.rank ASC, p.position ASC"

        for column, raw_val in (
            ("customer", customer),
            ("seller", seller),
            ("material", material),
        ):
            if raw_val and raw_val.strip():
                query = fts_terms(raw_val)
                if not query:
                    return 0, []
                where_clauses.append(
                    f"p.id IN (SELECT page_id FROM page_search WHERE {column} MATCH ?)"
                )
                params.append(query)

        if code and code.strip():
            key = code_key(code)
            phrase = fts_phrase(code)
            if not key and not phrase:
                return 0, []
            if key.isdigit():
                where_clauses.append(
                    "EXISTS ("
                    "SELECT 1 FROM page_codes pc "
                    "WHERE pc.page_id = p.id AND pc.code_key = ?"
                    ")"
                )
                params.append(key)
            else:
                where_clauses.append(
                    "("
                    "EXISTS ("
                    "SELECT 1 FROM page_codes pc "
                    "WHERE pc.page_id = p.id AND pc.code_key LIKE ?"
                    ") "
                    "OR p.id IN (SELECT page_id FROM page_search WHERE page_search MATCH ?)"
                    ")"
                )
                params.extend([f"%{key}%", phrase])

        if doc_type and doc_type.strip():
            where_clauses.append("LOWER(d.doc_type) = LOWER(?)")
            params.append(_resolve_doc_type(doc_type))

        cte_sql = f"WITH {', '.join(ctes)} " if ctes else ""
        base_from = f"FROM pages p {' '.join(joins)} WHERE {' AND '.join(where_clauses)}"
        base_params = [*cte_params, *params]
        with closing(self._connect()) as conn:
            total = int(
                conn.execute(f"{cte_sql}SELECT COUNT(*) {base_from}", base_params).fetchone()[0]
            )
            rows = conn.execute(
                f"{cte_sql}"
                "SELECT "
                "p.id, p.document_id, d.file_name, p.physical_page, d.doc_type, "
                "p.product_code, p.product_title, p.material, p.description, "
                "p.identity_note, p.customer, p.seller, d.restricted "
                f"{base_from} "
                f"ORDER BY {order_by} "
                "LIMIT ?",
                [*base_params, max(1, int(limit))],
            ).fetchall()
        return total, [_row_to_page_info(row) for row in rows]

    def search_values(
        self,
        role: str,
        *,
        property: str | None = None,
        value: str | None = None,
        page_ids: Sequence[str] | None = None,
        doc_type: str | None = None,
        limit: int = 20,
    ) -> tuple[int, list[Record]]:
        """Return (total, records) for role-visible extracted values matching the filters."""
        _check_role(role)
        if page_ids is not None and len(page_ids) == 0:
            return 0, []

        ctes: list[str] = []
        cte_params: list[Any] = []
        joins = [
            "JOIN pages p ON p.id = r.page_id",
            "JOIN documents d ON d.id = p.document_id",
            "JOIN visible v ON v.page_id = r.page_id",
        ]
        where_clauses = ["v.role = ?"]
        params: list[Any] = [role]
        order_by = "p.position ASC, r.position ASC"

        if property and property.strip():
            query = fts_terms(property)
            if not query:
                return 0, []
            where_clauses.append(
                "r.id IN (SELECT record_id FROM record_search WHERE property MATCH ?)"
            )
            params.append(query)

        if value and value.strip():
            query = fts_terms(value)
            if not query:
                return 0, []
            ctes.append(
                "val_hits AS ("
                "SELECT record_id, bm25(record_search) AS rank "
                "FROM record_search WHERE value MATCH ?"
                ")"
            )
            cte_params.append(query)
            joins.append("JOIN val_hits vh ON vh.record_id = r.id")
            order_by = "vh.rank ASC, p.position ASC, r.position ASC"

        if page_ids is not None:
            unique_ids = list(dict.fromkeys(page_ids))
            placeholders = ", ".join("?" for _ in unique_ids)
            where_clauses.append(f"r.page_id IN ({placeholders})")
            params.extend(unique_ids)

        if doc_type and doc_type.strip():
            where_clauses.append("LOWER(d.doc_type) = LOWER(?)")
            params.append(_resolve_doc_type(doc_type))

        cte_sql = f"WITH {', '.join(ctes)} " if ctes else ""
        base_from = f"FROM records r {' '.join(joins)} WHERE {' AND '.join(where_clauses)}"
        base_params = [*cte_params, *params]
        with closing(self._connect()) as conn:
            total = int(
                conn.execute(f"{cte_sql}SELECT COUNT(*) {base_from}", base_params).fetchone()[0]
            )
            rows = conn.execute(
                f"{cte_sql}"
                "SELECT "
                "r.id, r.page_id, r.product_code, r.property, r.value, "
                "r.unit, r.tolerance, r.conditions, r.status, r.note, r.origin "
                f"{base_from} "
                f"ORDER BY {order_by} "
                "LIMIT ?",
                [*base_params, max(1, int(limit))],
            ).fetchall()
        return total, [_row_to_record(row) for row in rows]

    def record_list(self, role: str, record_ids: Sequence[str]) -> list[Record]:
        """Fetch role-visible records by record_id, preserving requested order."""
        _check_role(role)
        unique_ids = list(dict.fromkeys(record_ids))
        if not unique_ids:
            return []
        placeholders = ", ".join("?" for _ in unique_ids)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"""
                SELECT
                    r.id, r.page_id, r.product_code, r.property, r.value,
                    r.unit, r.tolerance, r.conditions, r.status, r.note, r.origin
                FROM records r
                JOIN visible v ON v.page_id = r.page_id AND v.role = ?
                WHERE r.id IN ({placeholders})
                """,
                [role, *unique_ids],
            ).fetchall()
        by_id = {row["id"]: _row_to_record(row) for row in rows}
        return [by_id[rec_id] for rec_id in unique_ids if rec_id in by_id]

    def vocabulary(self, role: str) -> list[tuple[str, str, str]]:
        """Return (field_name, value, page_id) entries across all role-visible pages."""
        _check_role(role)
        join = "JOIN visible v ON v.page_id = p.id AND v.role = ?"
        queries = (
            (
                "code",
                f"SELECT pc.code, p.id FROM page_codes pc JOIN pages p ON p.id = pc.page_id {join}",
            ),
            ("material", f"SELECT p.material, p.id FROM pages p {join}"),
            (
                "material",
                "SELECT r.value, p.id FROM records r JOIN pages p ON p.id = r.page_id "
                f"{join} WHERE LOWER(r.property) LIKE 'material%'",
            ),
            ("title", f"SELECT p.product_title, p.id FROM pages p {join}"),
            ("customer", f"SELECT p.customer, p.id FROM pages p {join}"),
            ("seller", f"SELECT p.seller, p.id FROM pages p {join}"),
            (
                "property",
                f"SELECT r.property, p.id FROM records r JOIN pages p ON p.id = r.page_id {join}",
            ),
        )
        found: list[tuple[int, str, str, str]] = []
        with closing(self._connect()) as conn:
            positions = dict(
                conn.execute(
                    f"SELECT p.id, p.position FROM pages p {join}",
                    (role,),
                ).fetchall()
            )
            for field_name, query in queries:
                for value, page_id in conn.execute(query, (role,)).fetchall():
                    if value:
                        found.append((positions[page_id], field_name, value, page_id))
            stems = conn.execute(
                "SELECT d.file_name, p.id FROM pages p "
                f"JOIN documents d ON d.id = p.document_id {join}",
                (role,),
            ).fetchall()
        found.extend(
            (positions[page_id], "title", strip_doc_suffix(file_name), page_id)
            for file_name, page_id in stems
        )
        found.sort(key=lambda item: item[0])
        return [(field_name, value, page_id) for _, field_name, value, page_id in found]

    def count_summary(self, role: str, group_by: str, top: int = 20) -> dict[str, Any]:
        """Count visible documents and pages with SQL GROUP BY on exact written variants."""
        _check_role(role)
        spec = _GROUP_SPECS.get(group_by)
        if spec is None:
            raise ValueError(
                f"Unknown group_by: {group_by!r}. Expected one of: {', '.join(_GROUP_SPECS)}"
            )
        key_col, label_col, example_col = spec
        joins = (
            "FROM pages p JOIN documents d ON d.id = p.document_id "
            "JOIN visible v ON v.page_id = p.id AND v.role = ?"
        )
        limit = max(1, int(top))
        with closing(self._connect()) as conn:
            documents, pages, groups_total, missing = conn.execute(
                f"SELECT COUNT(DISTINCT p.document_id), COUNT(*), "
                f"COUNT(DISTINCT CASE WHEN {key_col} != '' THEN {key_col} END), "
                f"COALESCE(SUM({key_col} = ''), 0) {joins}",
                (role,),
            ).fetchone()
            rows = conn.execute(
                f"SELECT {key_col}, MIN({label_col}), COUNT(DISTINCT p.document_id), COUNT(*) "
                f"{joins} WHERE {key_col} != '' GROUP BY {key_col} "
                f"ORDER BY 3 DESC, 4 DESC, 1 ASC LIMIT ?",
                (role, limit),
            ).fetchall()
            groups: list[dict[str, Any]] = []
            for group_key, value, group_documents, group_pages in rows:
                examples: list[str] = []
                if example_col is not None:
                    examples = [
                        row[0]
                        for row in conn.execute(
                            f"SELECT {example_col} {joins} "
                            f"WHERE {key_col} = ? AND {example_col} != '' "
                            "ORDER BY p.position ASC LIMIT 3",
                            (role, group_key),
                        ).fetchall()
                    ]
                groups.append(
                    {
                        "value": value,
                        "documents": int(group_documents),
                        "pages": int(group_pages),
                        "example_record_ids": examples,
                    }
                )
        return {
            "group_by": group_by,
            "total_documents": int(documents),
            "total_pages": int(pages),
            "groups_total": int(groups_total),
            "missing": int(missing),
            "groups": groups,
        }
