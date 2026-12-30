"""Behavioral tests for text normalization, corpus loading, SQLite build, and Store queries."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from conftest import NOVASEAL_CONFIG

from rag_demo.corpus import doc_type_of, normalize
from rag_demo.store import Store, build_database


class TestNormalizeAndDocType:
    """Verify deterministic normalization and folder-to-doc_type mapping."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("F.D.A.", "fda"),
            ("F.D.A. Food Contact Compliant", "fda food contact compliant"),
            ("U.L. 94 V-0", "ul 94 v 0"),
            ("Étoile Métal S.A.", "etoile metal sa"),
            ("Élastomère — Céramique! (100%)", "elastomere ceramique 100"),
            ("  PTFE_Composite / ±0.05 mm  ", "ptfe composite 0 05 mm"),
            ("", ""),
        ],
    )
    def test_normalize_collapses_acronyms_strips_accents_and_punctuation(
        self, raw: str, expected: str
    ) -> None:
        assert normalize(raw) == expected

    @pytest.mark.parametrize(
        ("rel_path", "expected"),
        [
            ("ready/technical-sheets/NSB-210 [a1010001].pdf", "Technical Sheet"),
            ("ready/product-drawings/8810400215-RevA [c3030001].pdf", "Product Drawing"),
            (
                "ready/catalogs-and-brochures/NovaSeal-Thermal-Catalog-2025 [f6060001].pdf",
                "Catalog / Brochure",
            ),
            ("ready/forms/NSF-001-OrderForm [e5050002].pdf", "Form"),
            ("READY\\Forms\\custom.pdf", "Form"),
            ("ready/misc-archive/NSO-100 [cc000001].pdf", "Other"),
            ("technical-sheets/NSB-210.pdf", "Other"),
            ("ready/unfoldered.pdf", "Other"),
            ("", "Other"),
        ],
    )
    def test_doc_type_of_maps_ready_folders_and_falls_back_to_other(
        self, rel_path: str, expected: str
    ) -> None:
        assert doc_type_of(rel_path) == expected


class TestBuildDatabaseAndStoreSafety:
    """Verify atomic database builds, idempotency, read-only connections, and error handling."""

    def test_build_database_on_real_novaseal_corpus_returns_exact_counts_and_is_idempotent(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "novaseal.sqlite"
        first_counts = build_database(NOVASEAL_CONFIG, db_path)

        assert first_counts == {
            "documents": 15,
            "pages": 16,
            "records": 155,
            "visible_general": 13,
            "visible_engineering": 16,
        }
        assert db_path.is_file()
        assert not db_path.with_name(db_path.name + ".tmp").exists()

        second_counts = build_database(NOVASEAL_CONFIG, db_path)
        assert second_counts == first_counts
        assert not db_path.with_name(db_path.name + ".tmp").exists()

        built = Store(db_path)
        meta = built.meta()
        assert meta["label"] == "NovaSeal Industrial Technical Corpus"
        assert meta["documents"] == "15"
        assert meta["pages"] == "16"
        assert meta["records"] == "155"

    def test_build_database_on_synthetic_corpus_matches_expected_counts(
        self,
        tmp_path: Path,
        synthetic_corpus_config: tuple[Path, dict[str, int]],
    ) -> None:
        config_path, expected = synthetic_corpus_config
        db_path = tmp_path / "synthetic.sqlite"
        counts = build_database(config_path, db_path)

        assert counts["documents"] == expected["documents"]
        assert counts["pages"] == expected["pages"]
        assert counts["visible_general"] == expected["visible_general"]
        assert counts["visible_engineering"] == expected["visible_engineering"]
        assert counts["records"] > 0
        assert not db_path.with_name(db_path.name + ".tmp").exists()

    def test_store_raises_file_not_found_on_missing_db(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            Store(tmp_path / "does-not-exist.sqlite")

    def test_store_connections_are_strictly_read_only(self, store: Store) -> None:
        before = len(store.pages("general"))
        with closing(store._connect()) as conn:
            with pytest.raises(sqlite3.OperationalError):
                conn.execute("DELETE FROM visible")
        assert len(store.pages("general")) == before

    @pytest.mark.parametrize("bad_role", ["admin", "", "GENERAL", "root"])
    def test_store_rejects_unknown_role_with_value_error(
        self, real_store: Store, bad_role: str
    ) -> None:
        with pytest.raises(ValueError):
            real_store.pages(bad_role)
        with pytest.raises(ValueError):
            real_store.records(bad_role, ["a1010001-p1"])
        with pytest.raises(ValueError):
            real_store.warnings(bad_role, ["a1010001-p1"])
        with pytest.raises(ValueError):
            real_store.page_image(bad_role, "a1010001-p1")
        with pytest.raises(ValueError):
            real_store.document_pdf(bad_role, "a1010001")
        with pytest.raises(ValueError):
            real_store.visible_item_codes(bad_role, ["8810400215"])
        with pytest.raises(ValueError):
            real_store.search_pages(bad_role, text="belt")
        with pytest.raises(ValueError):
            real_store.search_values(bad_role, value="FDA")
        with pytest.raises(ValueError):
            real_store.record_list(bad_role, ["a1010001-p1:v1"])
        with pytest.raises(ValueError):
            real_store.vocabulary(bad_role)
        with pytest.raises(ValueError):
            real_store.count_summary(bad_role, "customer")


class TestRoleVisibilityAndWarnings:
    """Verify strict role isolation, role-scoped revision warnings, and multi-page PDFs."""

    RESTRICTED_DOCS = ("c3030003", "d4040001", "d4040002")
    RESTRICTED_PAGES = ("c3030003-p1", "d4040001-p1", "d4040002-p1")

    def test_general_never_sees_restricted_assets_records_warnings_or_codes(
        self, real_store: Store
    ) -> None:
        general_pages = real_store.pages("general")
        eng_pages = real_store.pages("engineering")

        assert len(general_pages) == 13
        assert len(eng_pages) == 16

        for pid in self.RESTRICTED_PAGES:
            assert pid not in general_pages
            assert pid in eng_pages
            assert real_store.pages("general", [pid]) == {}
            assert pid in real_store.pages("engineering", [pid])
            assert real_store.records("general", [pid]) == {}
            assert len(real_store.records("engineering", [pid])[pid]) > 0
            assert real_store.warnings("general", [pid]) == {}
            assert real_store.page_image("general", pid) is None
            eng_img = real_store.page_image("engineering", pid)
            assert eng_img is not None and eng_img.is_file()

        for doc_id in self.RESTRICTED_DOCS:
            assert real_store.document_pdf("general", doc_id) is None
            eng_pdf = real_store.document_pdf("engineering", doc_id)
            assert eng_pdf is not None and eng_pdf.is_file()

        assert real_store.visible_item_codes("general", ["8890550099", "NSX-900-PRO"]) == set()
        assert real_store.visible_item_codes("engineering", ["8890550099", "NSX-900-PRO"]) == {
            "8890550099",
            "NSX900PRO",
        }
        assert real_store.visible_item_codes("general", ["8810400215"]) == {"8810400215"}

    def test_role_scoped_older_version_warnings_never_leak_restricted_revisions(
        self, real_store: Store
    ) -> None:
        gen_rev_a = real_store.warnings("general", ["c3030001-p1"]).get("c3030001-p1", [])
        assert len(gen_rev_a) == 1
        assert gen_rev_a[0].kind == "older_version"
        assert gen_rev_a[0].source == "dates"
        assert "c3030002" in gen_rev_a[0].text
        assert "2025-09-22" in gen_rev_a[0].text
        assert "c3030003" not in gen_rev_a[0].text
        assert "RevC" not in gen_rev_a[0].text
        assert "2026-01-10" not in gen_rev_a[0].text

        # Rev B is the newest visible revision for general, so it must NOT be flagged.
        assert real_store.warnings("general", ["c3030002-p1"]) == {}

        # Engineering sees Rev C Prototype, so BOTH Rev A and Rev B point to c3030003.
        eng_warns = real_store.warnings(
            "engineering", ["c3030001-p1", "c3030002-p1", "c3030003-p1"]
        )
        assert len(eng_warns["c3030001-p1"]) == 1
        assert eng_warns["c3030001-p1"][0].kind == "older_version"
        assert "c3030003" in eng_warns["c3030001-p1"][0].text
        assert "2026-01-10" in eng_warns["c3030001-p1"][0].text

        assert len(eng_warns["c3030002-p1"]) == 1
        assert eng_warns["c3030002-p1"][0].kind == "older_version"
        assert "c3030003" in eng_warns["c3030002-p1"][0].text
        assert "2026-01-10" in eng_warns["c3030002-p1"][0].text
        assert "c3030003-p1" not in eng_warns

    def test_conflict_draft_blank_form_and_curation_warnings(self, real_store: Store) -> None:
        warns = real_store.warnings(
            "general",
            ["b2020001-p1", "e5050001-p1", "e5050002-p1", "g7070002-p1"],
        )

        conflict_flags = warns["b2020001-p1"]
        assert len(conflict_flags) == 1
        assert conflict_flags[0].kind == "conflict"
        assert conflict_flags[0].source == "extractor"
        assert "Material" in conflict_flags[0].text
        assert "EPDM Rubber" in conflict_flags[0].text
        assert "Viton Fluoroelastomer" in conflict_flags[0].text
        assert "Color" in conflict_flags[0].text
        assert "Black" in conflict_flags[0].text
        assert "Rust Brown" in conflict_flags[0].text

        draft_flags = warns["e5050001-p1"]
        assert len(draft_flags) == 1
        assert draft_flags[0].kind == "draft"
        assert draft_flags[0].source == "extractor"

        blank_flags = warns["e5050002-p1"]
        assert len(blank_flags) == 1
        assert blank_flags[0].kind == "blank_form"
        assert blank_flags[0].source == "extractor"

        curation_flags = warns["g7070002-p1"]
        assert len(curation_flags) == 1
        assert curation_flags[0].kind == "older_version"
        assert curation_flags[0].source == "curation"
        assert "2026" in curation_flags[0].text

    def test_multipage_pdf_shares_document_with_distinct_pages_images_and_records(
        self, real_store: Store
    ) -> None:
        pages = real_store.pages("general", ["f6060001-p1", "f6060001-p2"])
        assert list(pages.keys()) == ["f6060001-p1", "f6060001-p2"]
        p1, p2 = pages["f6060001-p1"], pages["f6060001-p2"]

        assert p1.document_id == p2.document_id == "f6060001"
        assert p1.physical_page == 1
        assert p2.physical_page == 2
        assert p1.doc_type == p2.doc_type == "Catalog / Brochure"

        pdf = real_store.document_pdf("general", "f6060001")
        img1 = real_store.page_image("general", "f6060001-p1")
        img2 = real_store.page_image("general", "f6060001-p2")
        assert pdf is not None and pdf.is_file()
        assert img1 is not None and img1.is_file()
        assert img2 is not None and img2.is_file()
        assert img1 != img2

        recs = real_store.records("general", ["f6060001-p1", "f6060001-p2"])
        p1_codes = {r.product_code for r in recs["f6060001-p1"]}
        p2_codes = {r.product_code for r in recs["f6060001-p2"]}
        assert {"NSC-500", "NSC-520"} <= p1_codes
        assert {"NSC-610", "NSC-620"} <= p2_codes

        doc_summary = real_store.count_summary("general", "doc_type")
        catalog_row = next(g for g in doc_summary["groups"] if g["value"] == "Catalog / Brochure")
        assert catalog_row["documents"] == 1
        assert catalog_row["pages"] == 2
