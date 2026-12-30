"""Shared pytest fixtures, synthetic NovaSeal corpus builder, and FakeModel test doubles."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from rag_demo.model import ToolCall, Turn
from rag_demo.store import Store, build_database

REPO_ROOT = Path(__file__).resolve().parent.parent
NOVASEAL_CONFIG = REPO_ROOT / "data" / "novaseal" / "corpus_config.json"

# Minimal valid 1x1 PNG and minimal valid single-page PDF for fast offline asset tests.
TINY_PNG = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
    b"\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)
TINY_PDF = (
    b"%PDF-1.4\n"
    b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
    b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
    b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >> endobj\n"
    b"xref\n0 4\n"
    b"0000000000 65535 f \n"
    b"0000000009 00000 n \n"
    b"0000000058 00000 n \n"
    b"0000000115 00000 n \n"
    b"trailer << /Size 4 /Root 1 0 R >>\n"
    b"startxref\n190\n%%EOF\n"
)


def _val(
    prop: str,
    value: str,
    *,
    unit: str = "",
    tolerance: str = "",
    conditions: str = "",
    status: str = "stated",
    note: str = "",
    product_code: str = "",
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "property": prop,
        "value": value,
        "unit": unit,
        "tolerance": tolerance,
        "conditions": conditions,
        "status": status,
        "note": note,
    }
    if product_code:
        item["product_code"] = product_code
    return item


def _write_page(
    base_dir: Path,
    selection_pages: list[dict[str, Any]],
    *,
    document_id: str,
    page_id: str,
    relative_path: str,
    physical_page: int,
    document: dict[str, Any],
    values: list[dict[str, Any]],
) -> None:
    pdf_path = base_dir / "pdfs" / relative_path
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    if not pdf_path.exists():
        pdf_path.write_bytes(TINY_PDF)

    img_name = f"{page_id}.png"
    img_path = base_dir / "renders" / img_name
    img_path.parent.mkdir(parents=True, exist_ok=True)
    img_path.write_bytes(TINY_PNG)

    extract_path = base_dir / "results" / "extractor" / "run1" / f"{page_id}.json"
    extract_path.parent.mkdir(parents=True, exist_ok=True)
    extract_path.write_text(
        json.dumps({"document": document, "values": values}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    selection_pages.append(
        {
            "page_id": page_id,
            "document_id": document_id,
            "relative_path": relative_path,
            "physical_page": physical_page,
            "image": img_name,
        }
    )


def build_synthetic_corpus(base_dir: Path) -> tuple[Path, dict[str, int]]:
    """Create a rich, 100% fictional NovaSeal Industrial synthetic corpus in base_dir."""
    selection_pages: list[dict[str, Any]] = []

    core_specs: list[dict[str, Any]] = [
        {
            "document_id": "a1010001",
            "page_id": "a1010001-p1",
            "relative_path": "ready/technical-sheets/NSB-210 [a1010001].pdf",
            "physical_page": 1,
            "document": {
                "product_code": "NSB-210",
                "product_title": "NovaFlex Silicone Bakery Belt",
                "material": "Silicone-Coated Fiberglass",
                "description": "High-temperature food-contact conveyor belt for baking lines",
                "date": "2025-04-12",
            },
            "values": [
                _val("Customer", "Hearthstone Bakery Co."),
                _val("Sales Rep", "Elena Vance"),
                _val("Food Grade", "F.D.A. Food Contact Compliant"),
                _val(
                    "Operating Temperature",
                    "140-180",
                    unit="°C",
                    conditions="Continuous baking line",
                ),
                _val("Application", "Hot bakery oven discharge and biscuit cooling line"),
                _val("Thickness", "1.8", unit="mm", tolerance="±0.1 mm"),
                _val("Width", "600", unit="mm"),
            ],
        },
        {
            "document_id": "a1010002",
            "page_id": "a1010002-p1",
            "relative_path": "ready/technical-sheets/NSB-145 [a1010002].pdf",
            "physical_page": 1,
            "document": {
                "product_code": "NSB-145",
                "product_title": "NovaClean PTFE Washdown Belt",
                "material": "PTFE Woven Belt",
                "description": "Non-stick sanitary conveyor belt for pastry and dough transfer",
                "date": "2025-05-03",
            },
            "values": [
                _val("Customer", "Hearthstone Bakery Co."),
                _val("Sales Rep", "Marcus Chen"),
                _val("Food Grade", "Sanitary Food-Grade PTFE"),
                _val("Operating Temperature", "125-150", unit="°C", conditions="Continuous duty"),
                _val("Application", "Hot bakery proofing and pastry transfer line"),
                _val("Thickness", "1.2", unit="mm", tolerance="±0.05 mm"),
            ],
        },
        {
            "document_id": "a1010003",
            "page_id": "a1010003-p1",
            "relative_path": "ready/technical-sheets/NSB-400F [a1010003].pdf",
            "physical_page": 1,
            "document": {
                "product_code": "NSB-400F",
                "product_title": "ThermoBake High-Temp Silicone Belt",
                "material": "Food-Grade Silicone",
                "description": "Tunnel oven silicone belt rated in Fahrenheit for bakeries",
                "date": "2025-06-18",
            },
            "values": [
                _val("Customer", "Golden Crust Mills"),
                _val("Sales Rep", "Elena Vance"),
                _val("Food Grade", "FDA 21 CFR 177.2600"),
                _val(
                    "Operating Temperature",
                    "-40 to 425",
                    unit="°F",
                    conditions="Peak oven exposure",
                ),
                _val("Application", "Hot bakery tunnel oven belt"),
                _val("Tensile Strength", "320", unit="N/mm"),
            ],
        },
        {
            "document_id": "a1010004",
            "page_id": "a1010004-p1",
            "relative_path": "ready/technical-sheets/NSB-085 [a1010004].pdf",
            "physical_page": 1,
            "document": {
                "product_code": "NSB-085",
                "product_title": "CoolLine PU Chilled Conveyor Belt",
                "material": "Polyurethane",
                "description": "Cold-room sanitary belt for chilled dairy packaging",
                "date": "2025-02-10",
            },
            "values": [
                _val("Customer", "FrostPeak Dairy"),
                _val("Sales Rep", "Priya Nair"),
                _val("Food Grade", "FDA Sanitary Grade"),
                _val(
                    "Operating Temperature", "-20 to 80", unit="°C", conditions="Chilled washdown"
                ),
                _val("Application", "Chilled dairy packaging conveyor"),
                _val("Thickness", "2.0", unit="mm"),
            ],
        },
        {
            "document_id": "b2020001",
            "page_id": "b2020001-p1",
            "relative_path": "ready/technical-sheets/NSG-704 [b2020001].pdf",
            "physical_page": 1,
            "document": {
                "product_code": "NSG-704",
                "product_title": "High-Pressure Spiral Flange Gasket",
                "material": "EPDM Rubber",
                "description": "Flange sealing gasket with conflicting compound and color entries",
                "date": "2025-01-20",
            },
            "values": [
                _val("Customer", "Redwood Chemical Works"),
                _val("Sales Rep", "Marcus Chen"),
                _val(
                    "Material",
                    "EPDM Rubber",
                    status="conflict",
                    note="Header table states EPDM Rubber",
                ),
                _val(
                    "Material",
                    "Viton Fluoroelastomer",
                    status="conflict",
                    note="Footer note states Viton Fluoroelastomer",
                ),
                _val("Color", "Black", status="conflict", note="Spec row states Black"),
                _val("Color", "Rust Brown", status="conflict", note="Label states Rust Brown"),
                _val("Thickness", "3.2", unit="mm", tolerance="±0.2 mm"),
                _val("Max Pressure", "40", unit="bar"),
            ],
        },
        {
            "document_id": "c3030001",
            "page_id": "c3030001-p1",
            "relative_path": "ready/product-drawings/8810400215-RevA [c3030001].pdf",
            "physical_page": 1,
            "document": {
                "product_code": "8810400215",
                "product_title": "Rotary Shaft Seal Ring 45x65x10 (Rev A)",
                "material": "PTFE Composite",
                "description": "Machined rotary shaft seal drawing, initial Rev A release",
                "elaboration_date": "14/03/2023",
                "drawing_date": "14/03/2023",
            },
            "values": [
                _val("Customer", "Summit Pumps Ltd."),
                _val("Sales Rep", "Elena Vance"),
                _val("Inner Diameter", "45", unit="mm", tolerance="±0.05 mm"),
                _val("Outer Diameter", "65", unit="mm"),
                _val("Width", "10", unit="mm"),
                _val("Max Shaft Speed", "12", unit="m/s"),
                _val("Revision", "Rev A"),
            ],
        },
        {
            "document_id": "c3030002",
            "page_id": "c3030002-p1",
            "relative_path": "ready/product-drawings/8810400215-RevB [c3030002].pdf",
            "physical_page": 1,
            "document": {
                "product_code": "8810400215",
                "product_title": "Rotary Shaft Seal Ring 45x65x10 (Rev B)",
                "material": "PTFE Composite",
                "description": "Updated rotary shaft seal drawing with tighter tolerance",
                "elaboration_date": "22/09/2025",
                "drawing_date": "22/09/2025",
            },
            "values": [
                _val("Customer", "Summit Pumps Ltd."),
                _val("Sales Rep", "Elena Vance"),
                _val("Inner Diameter", "45", unit="mm", tolerance="±0.02 mm"),
                _val("Outer Diameter", "65", unit="mm"),
                _val("Width", "10", unit="mm"),
                _val("Max Shaft Speed", "18", unit="m/s"),
                _val("Revision", "Rev B"),
            ],
        },
        {
            "document_id": "c3030003",
            "page_id": "c3030003-p1",
            "relative_path": "ready/product-drawings/8810400215-RevC-Proto [c3030003].pdf",
            "physical_page": 1,
            "document": {
                "product_code": "8810400215",
                "product_title": "Rotary Shaft Seal Ring 45x65x10 (Rev C Prototype)",
                "material": "PTFE Carbon-Filled",
                "description": "Internal engineering prototype revision with carbon compound",
                "elaboration_date": "10/01/2026",
                "drawing_date": "10/01/2026",
            },
            "values": [
                _val("Customer", "Summit Pumps Ltd."),
                _val("Sales Rep", "Devon Brooks"),
                _val("Inner Diameter", "45", unit="mm", tolerance="±0.01 mm"),
                _val("Max Shaft Speed", "24", unit="m/s"),
                _val("Revision", "Rev C Prototype"),
            ],
        },
        {
            "document_id": "d4040001",
            "page_id": "d4040001-p1",
            "relative_path": "ready/product-drawings/8890550099-AeroSeal [d4040001].pdf",
            "physical_page": 1,
            "document": {
                "product_code": "8890550099",
                "product_title": "Cryogenic Turbine Labyrinth Seal",
                "material": "Inconel 718 / Graphite",
                "description": "Restricted engineering drawing for cryogenic propulsion seal",
                "date": "2025-11-04",
            },
            "values": [
                _val("Customer", "Vanguard Propulsion Corp."),
                _val("Sales Rep", "Devon Brooks"),
                _val("Operating Temperature", "-196 to 540", unit="°C"),
                _val("Burst Pressure", "120", unit="bar"),
                _val("Clearance", "0.08", unit="mm", tolerance="±0.01 mm"),
            ],
        },
        {
            "document_id": "d4040002",
            "page_id": "d4040002-p1",
            "relative_path": "ready/technical-sheets/NSX-900-PRO [d4040002].pdf",
            "physical_page": 1,
            "document": {
                "product_code": "NSX-900-PRO",
                "product_title": "Prototype Aramid Expansion Joint",
                "material": "Para-Aramid Composite",
                "description": "Restricted pre-production expansion joint specification",
                "date": "2025-10-15",
            },
            "values": [
                _val("Customer", "Apex Defense Dynamics"),
                _val("Sales Rep", "Devon Brooks"),
                _val("Operating Temperature", "310", unit="°C"),
                _val("Max Pressure", "65", unit="bar"),
                _val("Axial Travel", "35", unit="mm"),
            ],
        },
        {
            "document_id": "e5050001",
            "page_id": "e5050001-p1",
            "relative_path": "ready/product-drawings/NSD-312-DRAFT [e5050001].pdf",
            "physical_page": 1,
            "document": {
                "product_code": "NSD-312",
                "product_title": "Filter Dust Sleeve 150x900 (Draft)",
                "material": "Aramid Felt",
                "description": "Preliminary shop drawing awaiting engineering sign-off",
                "date": "2025-07-08",
                "is_draft": True,
            },
            "values": [
                _val("Customer", "Northstar Cement Plant A"),
                _val("Sales Rep", "Marcus Chen"),
                _val("Diameter", "150", unit="mm", tolerance="±2 mm"),
                _val("Length", "900", unit="mm"),
                _val("Collar Type", "Snap-Band Steel Ring"),
            ],
        },
        {
            "document_id": "e5050002",
            "page_id": "e5050002-p1",
            "relative_path": "ready/forms/NSF-001-OrderForm [e5050002].pdf",
            "physical_page": 1,
            "document": {
                "product_code": "NSF-001",
                "product_title": "Custom Belt and Gasket Order Form",
                "material": "",
                "description": "Blank intake form for custom industrial orders",
                "is_blank_form": True,
            },
            "values": [
                _val("Customer Name", "", status="blank"),
                _val("Belt Width", "", status="blank"),
                _val("Target Temperature", "", status="blank"),
            ],
        },
        {
            "document_id": "f6060001",
            "page_id": "f6060001-p1",
            "relative_path": (
                "ready/catalogs-and-brochures/NovaSeal-Thermal-Catalog-2025 [f6060001].pdf"
            ),
            "physical_page": 1,
            "document": {
                "product_code": "NSC-500",
                "product_title": "Thermal Sleeve Series Catalog Excerpt",
                "material": "Silicone Fiberglass",
                "description": "Multi-product thermal sleeve overview covering NSC-500 and NSC-520",
                "date": "2025-03-01",
            },
            "values": [
                _val("Sales Rep", "Elena Vance"),
                _val("Operating Temperature", "260", unit="°C", product_code="NSC-500"),
                _val("Dielectric Strength", "10", unit="kV", product_code="NSC-500"),
                _val("Operating Temperature", "315", unit="°C", product_code="NSC-520"),
                _val("Flame Rating", "U.L. 94 V-0", product_code="NSC-520"),
            ],
        },
        {
            "document_id": "f6060001",
            "page_id": "f6060001-p2",
            "relative_path": (
                "ready/catalogs-and-brochures/NovaSeal-Thermal-Catalog-2025 [f6060001].pdf"
            ),
            "physical_page": 2,
            "document": {
                "product_code": "NSC-610",
                "product_title": "Braided Packing Series Catalog Excerpt",
                "material": "PTFE Graphite",
                "description": "Multi-product pump packing excerpt covering NSC-610 and NSC-620",
                "date": "2025-03-01",
            },
            "values": [
                _val("Sales Rep", "Marcus Chen"),
                _val("Operating Temperature", "-200 to 280", unit="°C", product_code="NSC-610"),
                _val("Max Shaft Speed", "20", unit="m/s", product_code="NSC-610"),
                _val("pH Range", "0-14", product_code="NSC-610"),
                _val("Operating Temperature", "-100 to 240", unit="°C", product_code="NSC-620"),
            ],
        },
        {
            "document_id": "g7070001",
            "page_id": "g7070001-p1",
            "relative_path": "ready/technical-sheets/NSM-440 [g7070001].pdf",
            "physical_page": 1,
            "document": {
                "product_code": "NSM-440",
                "product_title": "Kiln Dust Collector Bag",
                "material": "Aramid Felt 550",
                "description": "High-temperature kiln exhaust filter bag with heavy aramid felt",
                "date": "2025-08-19",
            },
            "values": [
                _val("Customer", "Northstar Cement Plant B"),
                _val("Sales Rep", "Elena Vance"),
                _val("Operating Temperature", "200", unit="°C"),
                _val("Air Permeability", "140", unit="L/dm2/min"),
                _val("Diameter", "160", unit="mm"),
                _val("Length", "2400", unit="mm"),
            ],
        },
        {
            "document_id": "g7070002",
            "page_id": "g7070002-p1",
            "relative_path": "ready/technical-sheets/NSV-820 [g7070002].pdf",
            "physical_page": 1,
            "document": {
                "product_code": "NSV-820",
                "product_title": "Pneumatic Rotary Actuator Seal Kit",
                "material": "Fluoroelastomer FKM",
                "description": "Replacement seal kit for pneumatic rotary actuators",
            },
            "values": [
                _val("Customer", "Kestrel Valve Systems"),
                _val("Sales Rep", "Priya Nair"),
                _val("Operating Temperature", "-20 to 200", unit="°C"),
                _val("Pressure Rating", "16", unit="bar"),
                _val("Cycle Life", "500000", unit="cycles"),
            ],
        },
        {
            "document_id": "h8080001",
            "page_id": "h8080001-p1",
            "relative_path": "ready/technical-sheets/NSP-330 [h8080001].pdf",
            "physical_page": 1,
            "document": {
                "product_code": "NSP-330",
                "product_title": "Joint Céramique Renforcée",
                "material": "Élastomère FKM",
                "description": "Heavy oil immersion sealing ring for rotary gearboxes",
                "date": "2025-07-01",
            },
            "values": [
                _val("Customer", "Étoile Métal S.A."),
                _val("Sales Rep", "René Moreau"),
                _val("Oil Resistance", "Continuous hot oil bath"),
                _val("Certification", "U.L. Listed Seal"),
            ],
        },
    ]

    for spec in core_specs:
        _write_page(base_dir, selection_pages, **spec)

    # 28 documents for the same customer and 25 distinct synthetic materials for pagination/top=20.
    for idx in range(1, 29):
        doc_id = f"aa0000{idx:02d}"
        mat_num = idx if idx <= 25 else 1
        _write_page(
            base_dir,
            selection_pages,
            document_id=doc_id,
            page_id=f"{doc_id}-p1",
            relative_path=f"ready/technical-sheets/NSP-{1000 + idx} [{doc_id}].pdf",
            physical_page=1,
            document={
                "product_code": f"NSP-{1000 + idx}",
                "product_title": f"Meridian Seal Series {idx:02d}",
                "material": f"Alloy Composite {mat_num:02d}",
                "description": f"Synthetic pagination test gasket #{idx:02d}",
                "date": "2025-05-15",
            },
            values=[
                _val("Customer", "Meridian Packaging Corp."),
                _val("Sales Rep", "Jordan Patel"),
                _val("Max Pressure", str(10 + idx), unit="bar"),
            ],
        )

    # Two 70-record pages to test MAX_RECORDS_PER_READ = 120 truncation across pages.
    for idx in (1, 2):
        doc_id = f"bb00000{idx}"
        heavy_values = [_val(f"Metric {n:02d}", str(n * 10), unit="kPa") for n in range(1, 71)]
        _write_page(
            base_dir,
            selection_pages,
            document_id=doc_id,
            page_id=f"{doc_id}-p1",
            relative_path=f"ready/technical-sheets/NSL-70{idx} [{doc_id}].pdf",
            physical_page=1,
            document={
                "product_code": f"NSL-70{idx}",
                "product_title": f"High Density Test Matrix {idx}",
                "material": "Composite Matrix",
                "description": "High record count fixture sheet for read cap testing",
                "date": "2025-06-01",
            },
            values=heavy_values,
        )

    # One document outside the 4 standard folders to verify Other doc_type and missing counts.
    _write_page(
        base_dir,
        selection_pages,
        document_id="cc000001",
        page_id="cc000001-p1",
        relative_path="ready/misc-archive/NSO-100 [cc000001].pdf",
        physical_page=1,
        document={
            "product_code": "NSO-100",
            "product_title": "Archived Reference Sheet",
            "material": "",
            "description": "Unclassified reference note without material or customer",
        },
        values=[_val("Notes", "Archive reference entry")],
    )

    selection_path = base_dir / "selection.json"
    selection_path.write_text(
        json.dumps({"root": "pdfs", "pages": selection_pages}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    config_path = base_dir / "corpus_config.json"
    config = {
        "label": "NovaSeal Synthetic Test Corpus",
        "sources": ["."],
        "selection_file": "selection.json",
        "extractor_dir": "results/extractor/run1",
        "renders_dir": "renders",
        "restricted_documents": ["c3030003", "d4040001", "d4040002"],
        "curation": {
            "g7070002-p1": {
                "older_version": (
                    "Curation note: superseded by the 2026 actuator seal revision pack "
                    "(no date printed on sheet)."
                )
            }
        },
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compute independent expected counts from the specs written above.
    doc_ids = {entry["document_id"] for entry in selection_pages}
    restricted = set(config["restricted_documents"])
    expected_counts = {
        "documents": len(doc_ids),
        "pages": len(selection_pages),
        "visible_general": sum(
            1 for entry in selection_pages if entry["document_id"] not in restricted
        ),
        "visible_engineering": len(selection_pages),
    }
    return config_path, expected_counts


def use(
    *calls: tuple[str, dict[str, Any] | str],
    cost: float = 0.0,
    seconds: float = 0.0,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    cached_tokens: int = 0,
) -> Turn:
    """Create a Turn requesting one or more tool calls."""
    tool_calls: list[ToolCall] = []
    for idx, (name, raw_args) in enumerate(calls, start=1):
        args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args)
        tool_calls.append(ToolCall(id=f"call_{idx}_{name}", name=name, arguments=args_str))
    message: dict[str, Any] = {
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
    return Turn(
        message=message,
        tool_calls=tuple(tool_calls),
        data=None,
        cost=cost,
        seconds=seconds,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
    )


def done(
    text: str,
    ids: Sequence[str] = (),
    status: str = "answered",
    *,
    cost: float = 0.0,
    seconds: float = 0.0,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    cached_tokens: int = 0,
) -> Turn:
    """Create a terminal Turn with a structured JSON answer payload."""
    data = {"status": status, "answer": text, "record_ids": list(ids)}
    return Turn(
        message={"role": "assistant", "content": json.dumps(data, ensure_ascii=False)},
        tool_calls=(),
        data=data,
        cost=cost,
        seconds=seconds,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
    )


StepItem = Turn | Callable[[list[dict[str, Any]], list[dict[str, Any]], bool], Turn]


class FakeModel:
    """Deterministic scripted model double recording every step call for inspection."""

    def __init__(self, steps: Sequence[StepItem], *, name: str = "fake/test-model") -> None:
        self.name = name
        self._steps: list[StepItem] = list(steps)
        self.calls: list[dict[str, Any]] = []

    def step(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        final: bool,
    ) -> Turn:
        self.calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tools": copy.deepcopy(tools),
                "final": final,
            }
        )
        if not self._steps:
            raise AssertionError(
                f"FakeModel ran out of scripted steps on call #{len(self.calls)} (final={final})."
            )
        next_step = self._steps.pop(0)
        if callable(next_step):
            return next_step(messages, tools, final)
        return next_step


@pytest.fixture(scope="session")
def real_db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the real NovaSeal corpus into an isolated temporary SQLite database."""
    db_path = tmp_path_factory.mktemp("real_novaseal_db") / "novaseal.sqlite"
    build_database(NOVASEAL_CONFIG, db_path)
    return db_path


@pytest.fixture(scope="session")
def real_store(real_db_path: Path) -> Store:
    """Read-only Store backed by the real NovaSeal Industrial corpus."""
    return Store(real_db_path)


@pytest.fixture(scope="session")
def synthetic_corpus_config(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, dict[str, int]]:
    """Build the extended synthetic corpus once per test session."""
    base_dir = tmp_path_factory.mktemp("synthetic_novaseal_corpus")
    return build_synthetic_corpus(base_dir)


@pytest.fixture(scope="session")
def synthetic_db_path(
    tmp_path_factory: pytest.TempPathFactory,
    synthetic_corpus_config: tuple[Path, dict[str, int]],
) -> Path:
    """Build the SQLite FTS5 store from the extended synthetic corpus."""
    config_path, _expected = synthetic_corpus_config
    db_path = tmp_path_factory.mktemp("synthetic_novaseal_db") / "synthetic.sqlite"
    build_database(config_path, db_path)
    return db_path


@pytest.fixture(scope="session")
def store(synthetic_db_path: Path) -> Store:
    """Read-only Store backed by the extended synthetic corpus."""
    return Store(synthetic_db_path)
