"""Behavioral tests for all 5 read-only tool schemas, execution, bounds, and Evidence."""

from __future__ import annotations

import pytest

from rag_demo.store import Store
from rag_demo.tools import BY_NAME, MAX_RECORDS_PER_READ, TOOLS, Evidence, run_tool


class TestToolSchemas:
    """Verify OpenAI strict-mode JSON Schema guarantees for all 5 declarative tools."""

    def test_all_five_tool_schemas_are_strict_closed_and_nullable_for_optionals(self) -> None:
        names = [tool["function"]["name"] for tool in TOOLS]
        assert names == [
            "search_pages",
            "search_values",
            "get_page_records",
            "suggest_similar",
            "count_summary",
        ]

        for schema in TOOLS:
            assert schema["type"] == "function"
            fn = schema["function"]
            assert fn["strict"] is True
            params = fn["parameters"]
            assert params["type"] == "object"
            assert params["additionalProperties"] is False
            props = params["properties"]
            assert params["required"] == list(props.keys())

            spec = BY_NAME[fn["name"]]
            for param in spec.params:
                node = props[param.name]
                if param.required:
                    assert isinstance(node["type"], str)
                    assert "null" not in node["type"]
                    if param.kind == "enum":
                        assert None not in node["enum"]
                else:
                    assert isinstance(node["type"], list)
                    assert "null" in node["type"]
                    if param.kind == "enum":
                        assert None in node["enum"]


class TestSearchPagesTool:
    """Verify search_pages filtering, prefix rules, code matching, pagination, and safety."""

    def test_case_and_accent_insensitive_filters_combined_with_and(self, store: Store) -> None:
        ev = Evidence()
        res = run_tool(
            store,
            "general",
            "search_pages",
            {
                "customer": "etoile metal sa",
                "seller": "RENE MOREAU",
                "material": "elastomere",
                "text": "ceramique",
                "doc_type": "Technical Sheet",
            },
            ev,
        )
        assert res["total"] == 1
        assert [p["page_id"] for p in res["pages"]] == ["h8080001-p1"]

        # Combine customer + seller with AND: Hearthstone has two reps, Elena Vance matches one.
        res_elena = run_tool(
            store,
            "general",
            "search_pages",
            {"customer": "HEARTHSTONE", "seller": "elena vance"},
            Evidence(),
        )
        assert [p["page_id"] for p in res_elena["pages"]] == ["a1010001-p1"]

        # Mismatched AND filter returns 0 hits.
        res_none = run_tool(
            store,
            "general",
            "search_pages",
            {"customer": "Hearthstone", "doc_type": "Form"},
            Evidence(),
        )
        assert res_none["total"] == 0
        assert res_none["pages"] == []

    def test_total_beyond_limit_and_limit_bounds(self, store: Store) -> None:
        default_res = run_tool(
            store,
            "general",
            "search_pages",
            {"customer": "Meridian Packaging Corp."},
            Evidence(),
        )
        assert default_res["total"] == 28
        assert default_res["shown"] == 10
        assert len(default_res["pages"]) == 10
        assert default_res["truncated"] is True

        max_res = run_tool(
            store,
            "general",
            "search_pages",
            {"customer": "Meridian Packaging Corp.", "limit": 25},
            Evidence(),
        )
        assert max_res["total"] == 28
        assert max_res["shown"] == 25
        assert len(max_res["pages"]) == 25
        assert max_res["truncated"] is True

        too_high = run_tool(
            store,
            "general",
            "search_pages",
            {"customer": "Meridian Packaging Corp.", "limit": 26},
            Evidence(),
        )
        assert "error" in too_high

        too_low = run_tool(
            store,
            "general",
            "search_pages",
            {"customer": "Meridian Packaging Corp.", "limit": 0},
            Evidence(),
        )
        assert "error" in too_low

    def test_numeric_codes_are_exact_only_while_alphanumeric_ignores_punctuation(
        self, store: Store
    ) -> None:
        exact_num = run_tool(store, "general", "search_pages", {"code": "8810400215"}, Evidence())
        assert exact_num["total"] == 2
        assert {p["page_id"] for p in exact_num["pages"]} == {"c3030001-p1", "c3030002-p1"}

        partial_num = run_tool(store, "general", "search_pages", {"code": "881040"}, Evidence())
        assert partial_num["total"] == 0
        assert partial_num["pages"] == []

        for variant in ("NSB-210", "nsb 210", "NSB210"):
            alpha = run_tool(store, "general", "search_pages", {"code": variant}, Evidence())
            assert [p["page_id"] for p in alpha["pages"]] == ["a1010001-p1"]

        catalog_code = run_tool(store, "general", "search_pages", {"code": "nsc 520"}, Evidence())
        assert [p["page_id"] for p in catalog_code["pages"]] == ["f6060001-p1"]

    def test_four_letter_ascii_prefix_matching_vs_three_letter_exact_only(
        self, store: Store
    ) -> None:
        prefix_4 = run_tool(store, "general", "search_pages", {"text": "sili"}, Evidence())
        assert "a1010001-p1" in {p["page_id"] for p in prefix_4["pages"]}

        prefix_3 = run_tool(store, "general", "search_pages", {"text": "sil"}, Evidence())
        assert prefix_3["total"] == 0

        exact_3 = run_tool(store, "general", "search_pages", {"text": "oil"}, Evidence())
        assert [p["page_id"] for p in exact_3["pages"]] == ["h8080001-p1"]

        prefix_3_bak = run_tool(store, "general", "search_pages", {"text": "bak"}, Evidence())
        assert prefix_3_bak["total"] == 0

        prefix_4_baki = run_tool(store, "general", "search_pages", {"text": "baki"}, Evidence())
        assert "a1010001-p1" in {p["page_id"] for p in prefix_4_baki["pages"]}

    @pytest.mark.parametrize(
        "hostile",
        [
            "'; DROP TABLE pages; --",
            '" OR 1=1 --',
            "belt* NEAR/0 (seal OR gasket)",
            "title:belt NOT material:rubber^99",
            '((())) "unterminated quote',
        ],
    )
    def test_hostile_sql_and_fts5_injection_strings_return_zero_safely(
        self, store: Store, hostile: str
    ) -> None:
        res = run_tool(store, "general", "search_pages", {"text": hostile}, Evidence())
        assert "error" not in res
        assert res["total"] == 0
        assert res["pages"] == []

    def test_restricted_pages_hidden_from_general_and_visible_to_engineering(
        self, store: Store
    ) -> None:
        for query in (
            {"code": "8890550099"},
            {"code": "NSX-900-PRO"},
            {"customer": "Vanguard Propulsion"},
            {"material": "Inconel"},
        ):
            gen = run_tool(store, "general", "search_pages", query, Evidence())
            assert gen["total"] == 0
            eng = run_tool(store, "engineering", "search_pages", query, Evidence())
            assert eng["total"] >= 1

    @pytest.mark.parametrize(
        "args",
        [
            {},
            {"text": "   "},
            {"text": "!!! --- ???"},
            {"customer": "..."},
            {"code": "--- ///"},
        ],
    )
    def test_empty_or_punctuation_only_filters_return_error(
        self, store: Store, args: dict[str, object]
    ) -> None:
        res = run_tool(store, "general", "search_pages", args, Evidence())
        assert "error" in res


class TestSearchValuesTool:
    """Verify search_values acronym matching, prefix stems, page_ids scoping, and role isolation."""

    def test_dotted_acronym_and_four_char_stem_matching(self, store: Store) -> None:
        ev = Evidence()
        fda = run_tool(store, "general", "search_values", {"value": "FDA"}, ev)
        fda_pages = {rec["page_id"] for rec in fda["records"]}
        assert "a1010001-p1" in fda_pages
        assert "a1010003-p1" in fda_pages
        assert "a1010004-p1" in fda_pages
        assert any(rec["value"] == "F.D.A. Food Contact Compliant" for rec in fda["records"])
        assert set(ev.records.keys()) >= {rec["record_id"] for rec in fda["records"]}

        ul = run_tool(store, "general", "search_values", {"value": "UL"}, Evidence())
        assert any("U.L." in rec["value"] for rec in ul["records"])

        sanit = run_tool(store, "general", "search_values", {"value": "sanit"}, Evidence())
        sanit_values = {rec["value"] for rec in sanit["records"]}
        assert "Sanitary Food-Grade PTFE" in sanit_values
        assert "FDA Sanitary Grade" in sanit_values

    def test_page_ids_narrows_search_and_empty_page_ids_behavior(self, store: Store) -> None:
        narrowed = run_tool(
            store,
            "general",
            "search_values",
            {"value": "FDA", "page_ids": ["a1010001-p1"]},
            Evidence(),
        )
        assert narrowed["total"] == 1
        assert {rec["page_id"] for rec in narrowed["records"]} == {"a1010001-p1"}

        # Store layer treats empty page_ids=[] as 0 results; tool schema enforces 1..50 bounds.
        assert store.search_values("general", value="FDA", page_ids=[]) == (0, [])
        tool_empty = run_tool(
            store,
            "general",
            "search_values",
            {"value": "FDA", "page_ids": []},
            Evidence(),
        )
        assert "error" in tool_empty

    def test_restricted_records_never_returned_to_general(self, store: Store) -> None:
        gen = run_tool(
            store,
            "general",
            "search_values",
            {"property": "Burst Pressure"},
            Evidence(),
        )
        assert gen["total"] == 0
        assert gen["records"] == []

        eng = run_tool(
            store,
            "engineering",
            "search_values",
            {"property": "Burst Pressure"},
            Evidence(),
        )
        assert eng["total"] == 1
        assert eng["records"][0]["page_id"] == "d4040001-p1"
        assert eng["records"][0]["value"] == "120"


class TestGetPageRecordsTool:
    """Verify get_page_records invisibility parity, property filtering, read cap, and bounds."""

    def test_restricted_and_unknown_page_ids_produce_identical_not_found_structure(
        self, store: Store
    ) -> None:
        restricted_res = run_tool(
            store, "general", "get_page_records", {"page_ids": ["d4040001-p1"]}, Evidence()
        )
        unknown_res = run_tool(
            store, "general", "get_page_records", {"page_ids": ["deadbeef-p1"]}, Evidence()
        )

        assert restricted_res["pages"] == unknown_res["pages"] == []
        assert restricted_res["truncated"] == unknown_res["truncated"] is False
        assert restricted_res["not_found"] == ["d4040001-p1"]
        assert unknown_res["not_found"] == ["deadbeef-p1"]
        assert set(restricted_res.keys()) == set(unknown_res.keys())

        eng_res = run_tool(
            store, "engineering", "get_page_records", {"page_ids": ["d4040001-p1"]}, Evidence()
        )
        assert eng_res["not_found"] == []
        assert len(eng_res["pages"]) == 1
        assert eng_res["pages"][0]["code"] == "8890550099"

    def test_properties_filter_keeps_identity_plus_prefix_matches_or_falls_back_to_all(
        self, store: Store
    ) -> None:
        filtered = run_tool(
            store,
            "general",
            "get_page_records",
            {"page_ids": ["a1010001-p1"], "properties": ["temp"]},
            Evidence(),
        )
        recs = filtered["pages"][0]["records"]
        doc_recs = [r for r in recs if ":d" in r["record_id"]]
        val_recs = [r for r in recs if ":v" in r["record_id"]]
        assert len(doc_recs) == 4
        assert [r["property"] for r in val_recs] == ["Operating Temperature"]

        # Unmatched property falls back to returning every record on the page.
        fallback = run_tool(
            store,
            "general",
            "get_page_records",
            {"page_ids": ["a1010001-p1"], "properties": ["nonexistent_property"]},
            Evidence(),
        )
        all_res = run_tool(
            store,
            "general",
            "get_page_records",
            {"page_ids": ["a1010001-p1"]},
            Evidence(),
        )
        assert fallback["pages"][0]["records"] == all_res["pages"][0]["records"]

    def test_caps_total_records_at_120_across_pages_with_truncated_true(self, store: Store) -> None:
        ev = Evidence()
        res = run_tool(
            store,
            "general",
            "get_page_records",
            {"page_ids": ["bb000001-p1", "bb000002-p1"]},
            ev,
        )
        total_returned = sum(len(page["records"]) for page in res["pages"])
        assert total_returned == MAX_RECORDS_PER_READ == 120
        assert res["truncated"] is True
        assert len(ev.records) == 120

    def test_enforces_page_ids_bounds_one_to_five(self, store: Store) -> None:
        empty = run_tool(store, "general", "get_page_records", {"page_ids": []}, Evidence())
        assert "error" in empty

        six = run_tool(
            store,
            "general",
            "get_page_records",
            {
                "page_ids": [
                    "a1010001-p1",
                    "a1010002-p1",
                    "a1010003-p1",
                    "a1010004-p1",
                    "b2020001-p1",
                    "c3030001-p1",
                ]
            },
            Evidence(),
        )
        assert "error" in six


class TestSuggestSimilarTool:
    """Verify fuzzy spelling suggestions, windowing, role isolation, and numeric exclusion."""

    def test_typo_and_sliding_word_window_match_with_bounds_and_descending_score(
        self, store: Store
    ) -> None:
        res = run_tool(
            store,
            "general",
            "suggest_similar",
            {"text": "Hearthston Bakery", "field": "customer"},
            Evidence(),
        )
        suggestions = res["suggestions"]
        assert len(suggestions) >= 1
        top = suggestions[0]
        assert top["value"] == "Hearthstone Bakery Co."
        assert top["field"] == "customer"
        assert top["score"] >= 0.75
        assert 1 <= len(top["page_ids"]) <= 3

        # Single-word sliding window matches multi-word customer/material names.
        window = run_tool(
            store,
            "general",
            "suggest_similar",
            {"text": "Hearthston", "field": "customer"},
            Evidence(),
        )
        assert any(s["value"] == "Hearthstone Bakery Co." for s in window["suggestions"])

        # Max 5 suggestions sorted by score descending.
        many = run_tool(
            store,
            "general",
            "suggest_similar",
            {"text": "Alloy Composit 01", "field": "material"},
            Evidence(),
        )
        assert 1 <= len(many["suggestions"]) <= 5
        scores = [s["score"] for s in many["suggestions"]]
        assert scores == sorted(scores, reverse=True)
        assert all(score >= 0.75 for score in scores)
        assert all(len(s["page_ids"]) <= 3 for s in many["suggestions"])

    def test_restricted_only_values_never_suggested_to_general_but_suggested_to_engineering(
        self, store: Store
    ) -> None:
        for text, field in (
            ("Vanguard Propulson", "customer"),
            ("Apex Defense Dynamcs", "customer"),
            ("Inconel 718 / Graphit", "material"),
            ("NSX-900-PR0", "code"),
        ):
            gen = run_tool(
                store,
                "general",
                "suggest_similar",
                {"text": text, "field": field},
                Evidence(),
            )
            assert gen["suggestions"] == []

            eng = run_tool(
                store,
                "engineering",
                "suggest_similar",
                {"text": text, "field": field},
                Evidence(),
            )
            assert len(eng["suggestions"]) >= 1

    @pytest.mark.parametrize("numeric_code", ["8890550098", "8810400216", "123456"])
    def test_numeric_item_codes_never_receive_fuzzy_suggestions(
        self, store: Store, numeric_code: str
    ) -> None:
        for role in ("general", "engineering"):
            res = run_tool(
                store,
                role,
                "suggest_similar",
                {"text": numeric_code},
                Evidence(),
            )
            assert res["suggestions"] == []
            assert "exact" in res["note"].lower()


class TestCountSummaryTool:
    """Verify full-corpus SQL grouping, variant separation, top=20 cap, and evidence examples."""

    def test_counts_all_visible_pages_beyond_pagination_and_excludes_restricted(
        self, store: Store
    ) -> None:
        gen_ev = Evidence()
        gen = run_tool(store, "general", "count_summary", {"group_by": "customer"}, gen_ev)
        eng = run_tool(store, "engineering", "count_summary", {"group_by": "customer"}, Evidence())

        assert eng["total_pages"] == gen["total_pages"] + 3
        assert eng["total_documents"] == gen["total_documents"] + 3

        by_customer = {g["value"]: g for g in gen["groups"]}
        assert by_customer["Meridian Packaging Corp."]["documents"] == 28
        assert by_customer["Meridian Packaging Corp."]["pages"] == 28
        assert "Vanguard Propulsion Corp." not in by_customer
        assert "Apex Defense Dynamics" not in by_customer

        eng_by_customer = {g["value"]: g for g in eng["groups"]}
        assert eng_by_customer["Vanguard Propulsion Corp."]["documents"] == 1
        assert eng_by_customer["Apex Defense Dynamics"]["documents"] == 1

        # Exact written customer variants remain separate.
        assert by_customer["Northstar Cement Plant A"]["documents"] == 1
        assert by_customer["Northstar Cement Plant B"]["documents"] == 1

        # Real example_record_ids are loaded into Evidence.
        meridian_examples = by_customer["Meridian Packaging Corp."]["example_record_ids"]
        assert len(meridian_examples) == 3
        for rid in meridian_examples:
            assert rid in gen_ev.records

    def test_keeps_material_variants_separate_caps_at_20_and_reports_missing(
        self, store: Store, real_store: Store
    ) -> None:
        # Extended synthetic store has > 25 distinct materials -> capped at top=20.
        mat_summary = run_tool(
            store, "general", "count_summary", {"group_by": "material"}, Evidence()
        )
        assert mat_summary["shown"] == 20
        assert len(mat_summary["groups"]) == 20
        assert mat_summary["groups_total"] >= 25
        assert mat_summary["missing"] >= 2

        # Real NovaSeal corpus has <= 20 materials, so both Aramid Felt variants appear directly.
        real_mat = run_tool(
            real_store, "general", "count_summary", {"group_by": "material"}, Evidence()
        )
        real_by_mat = {g["value"]: g for g in real_mat["groups"]}
        assert real_by_mat["Aramid Felt"]["documents"] == 1
        assert real_by_mat["Aramid Felt 550"]["documents"] == 1
        assert real_mat["missing"] == 1

        # doc_type groups carry empty example_record_ids and still report exact counts.
        doc_ev = Evidence()
        doc_res = run_tool(real_store, "general", "count_summary", {"group_by": "doc_type"}, doc_ev)
        assert all(g["example_record_ids"] == [] for g in doc_res["groups"])
        assert doc_ev.records == {}


class TestToolErrorHandlingAndEvidenceHygiene:
    """Verify invalid tool invocations never raise and Evidence.facts never contains IDs."""

    @pytest.mark.parametrize(
        ("tool_name", "raw_args"),
        [
            ("nonexistent_tool", {}),
            ("search_pages", "{bad json"),
            ("search_pages", "[1, 2, 3]"),
            ("search_pages", {"text": "belt", "unknown_param": "x"}),
            ("search_pages", {"text": 12345}),
            ("search_pages", {"text": "belt", "limit": "10"}),
            ("search_pages", {"text": "belt", "limit": True}),
            ("search_pages", {"doc_type": "Invalid Type"}),
            ("search_values", {"value": "FDA", "page_ids": "a1010001-p1"}),
            ("search_values", {"value": "FDA", "page_ids": [123]}),
            ("search_values", {"value": "FDA", "page_ids": [f"p{i}" for i in range(51)]}),
            (
                "get_page_records",
                {"page_ids": ["a1010001-p1"], "properties": [f"p{i}" for i in range(11)]},
            ),
            ("count_summary", {"group_by": "invalid"}),
            ("count_summary", {"group_by": "material", "top": 21}),
        ],
    )
    def test_invalid_calls_return_error_dict_and_never_raise(
        self, store: Store, tool_name: str, raw_args: object
    ) -> None:
        ev = Evidence()
        res = run_tool(store, "general", tool_name, raw_args, ev)  # type: ignore[arg-type]
        assert "error" in res
        assert ev.calls[-1]["ok"] is False

    def test_oversized_string_argument_never_raises(self, store: Store) -> None:
        res = run_tool(store, "general", "search_pages", {"text": "x" * 5000}, Evidence())
        assert isinstance(res, dict)
        assert res.get("total", 0) == 0

    def test_evidence_facts_never_contain_record_page_or_document_ids(
        self, real_store: Store
    ) -> None:
        ev = Evidence()
        run_tool(real_store, "general", "search_pages", {"customer": "Hearthstone"}, ev)
        run_tool(real_store, "general", "search_values", {"value": "FDA"}, ev)
        run_tool(real_store, "general", "get_page_records", {"page_ids": ["a1010001-p1"]}, ev)
        run_tool(real_store, "general", "suggest_similar", {"text": "Hearthston"}, ev)
        run_tool(real_store, "general", "count_summary", {"group_by": "customer"}, ev)

        forbidden_ids = (
            set(ev.pages.keys())
            | set(ev.records.keys())
            | {page.document_id for page in ev.pages.values()}
        )
        assert len(forbidden_ids) > 0
        for fact in ev.facts:
            assert fact not in forbidden_ids
            assert ":v" not in fact
            assert ":d" not in fact
