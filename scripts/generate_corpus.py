"""Generate the synthetic NovaSeal Industrial technical document corpus (JSON, PNGs, PDFs)."""

from __future__ import annotations

import json
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "novaseal"

PAGE_WIDTH = 1000
PAGE_HEIGHT = 1300
DETERMINISTIC_PDF_TIME = time.struct_time((2026, 1, 1, 0, 0, 0, 3, 1, 0))

DOC_TYPE_BADGES: dict[str, tuple[str, tuple[int, int, int]]] = {
    "technical-sheets": ("TECHNICAL SHEET", (15, 118, 110)),
    "product-drawings": ("PRODUCT DRAWING", (29, 78, 216)),
    "catalogs-and-brochures": ("CATALOG / BROCHURE", (67, 56, 202)),
    "forms": ("ORDER FORM", (180, 83, 9)),
}


@dataclass(frozen=True)
class ValueSpec:
    """Single extracted technical value on a synthetic page."""

    property: str
    value: str
    unit: str = ""
    tolerance: str = ""
    conditions: str = ""
    status: str = "stated"
    note: str = ""
    product_code: str = ""

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "property": self.property,
            "value": self.value,
            "unit": self.unit,
            "tolerance": self.tolerance,
            "conditions": self.conditions,
            "status": self.status,
            "note": self.note,
        }
        if self.product_code:
            payload["product_code"] = self.product_code
        return payload


@dataclass(frozen=True)
class PageSpec:
    """Single synthetic page definition for extraction JSON and visual rendering."""

    page_id: str
    physical_page: int
    product_code: str
    product_title: str
    material: str
    description: str
    values: tuple[ValueSpec, ...]
    date: str = ""
    elaboration_date: str = ""
    drawing_date: str = ""
    identity_note: str = ""
    is_draft: bool = False
    is_blank_form: bool = False
    schematic: str = ""


@dataclass(frozen=True)
class DocumentSpec:
    """Synthetic document containing one or more pages."""

    document_id: str
    folder: str
    file_name: str
    pages: tuple[PageSpec, ...]
    restricted: bool = False
    curation: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def relative_path(self) -> str:
        return f"ready/{self.folder}/{self.file_name}"


CORPUS_DOCUMENTS: tuple[DocumentSpec, ...] = (
    DocumentSpec(
        document_id="a1010001",
        folder="technical-sheets",
        file_name="NSB-210 [a1010001].pdf",
        pages=(
            PageSpec(
                page_id="a1010001-p1",
                physical_page=1,
                product_code="NSB-210",
                product_title="NovaFlex Silicone Bakery Belt",
                material="Silicone-Coated Fiberglass",
                description="High-temperature food-contact conveyor belt for baking lines",
                date="2025-04-12",
                values=(
                    ValueSpec("Customer", "Hearthstone Bakery Co."),
                    ValueSpec("Sales Rep", "Elena Vance"),
                    ValueSpec("Food Grade", "F.D.A. Food Contact Compliant"),
                    ValueSpec(
                        "Operating Temperature",
                        "140-180",
                        unit="°C",
                        conditions="Continuous baking line",
                    ),
                    ValueSpec(
                        "Application",
                        "Hot bakery oven discharge and biscuit cooling line",
                    ),
                    ValueSpec("Thickness", "1.8", unit="mm", tolerance="±0.1 mm"),
                    ValueSpec("Width", "600", unit="mm"),
                ),
            ),
        ),
    ),
    DocumentSpec(
        document_id="a1010002",
        folder="technical-sheets",
        file_name="NSB-145 [a1010002].pdf",
        pages=(
            PageSpec(
                page_id="a1010002-p1",
                physical_page=1,
                product_code="NSB-145",
                product_title="NovaClean PTFE Washdown Belt",
                material="PTFE Woven Belt",
                description="Non-stick sanitary conveyor belt for pastry and dough transfer",
                date="2025-05-03",
                values=(
                    ValueSpec("Customer", "Hearthstone Bakery Co."),
                    ValueSpec("Sales Rep", "Marcus Chen"),
                    ValueSpec("Food Grade", "Sanitary Food-Grade PTFE"),
                    ValueSpec(
                        "Operating Temperature",
                        "125-150",
                        unit="°C",
                        conditions="Continuous duty",
                    ),
                    ValueSpec("Application", "Hot bakery proofing and pastry transfer line"),
                    ValueSpec("Thickness", "1.2", unit="mm", tolerance="±0.05 mm"),
                ),
            ),
        ),
    ),
    DocumentSpec(
        document_id="a1010003",
        folder="technical-sheets",
        file_name="NSB-400F [a1010003].pdf",
        pages=(
            PageSpec(
                page_id="a1010003-p1",
                physical_page=1,
                product_code="NSB-400F",
                product_title="ThermoBake High-Temp Silicone Belt",
                material="Food-Grade Silicone",
                description="Tunnel oven silicone belt rated in Fahrenheit for industrial bakeries",
                date="2025-06-18",
                values=(
                    ValueSpec("Customer", "Golden Crust Mills"),
                    ValueSpec("Sales Rep", "Elena Vance"),
                    ValueSpec("Food Grade", "FDA 21 CFR 177.2600"),
                    ValueSpec(
                        "Operating Temperature",
                        "-40 to 425",
                        unit="°F",
                        conditions="Peak oven exposure",
                    ),
                    ValueSpec("Application", "Hot bakery tunnel oven belt"),
                    ValueSpec("Tensile Strength", "320", unit="N/mm"),
                ),
            ),
        ),
    ),
    DocumentSpec(
        document_id="a1010004",
        folder="technical-sheets",
        file_name="NSB-085 [a1010004].pdf",
        pages=(
            PageSpec(
                page_id="a1010004-p1",
                physical_page=1,
                product_code="NSB-085",
                product_title="CoolLine PU Chilled Conveyor Belt",
                material="Polyurethane",
                description="Cold-room sanitary belt for chilled dairy packaging",
                date="2025-02-10",
                values=(
                    ValueSpec("Customer", "FrostPeak Dairy"),
                    ValueSpec("Sales Rep", "Priya Nair"),
                    ValueSpec("Food Grade", "FDA Sanitary Grade"),
                    ValueSpec(
                        "Operating Temperature",
                        "-20 to 80",
                        unit="°C",
                        conditions="Chilled washdown",
                    ),
                    ValueSpec("Application", "Chilled dairy packaging conveyor"),
                    ValueSpec("Thickness", "2.0", unit="mm"),
                ),
            ),
        ),
    ),
    DocumentSpec(
        document_id="b2020001",
        folder="technical-sheets",
        file_name="NSG-704 [b2020001].pdf",
        pages=(
            PageSpec(
                page_id="b2020001-p1",
                physical_page=1,
                product_code="NSG-704",
                product_title="High-Pressure Spiral Flange Gasket",
                material="EPDM Rubber",
                description=(
                    "Flange sealing gasket with conflicting compound and color entries on the "
                    "source sheet"
                ),
                date="2025-01-20",
                values=(
                    ValueSpec("Customer", "Redwood Chemical Works"),
                    ValueSpec("Sales Rep", "Marcus Chen"),
                    ValueSpec(
                        "Material",
                        "EPDM Rubber",
                        status="conflict",
                        note="Header table states EPDM Rubber",
                    ),
                    ValueSpec(
                        "Material",
                        "Viton Fluoroelastomer",
                        status="conflict",
                        note="Footer note states Viton Fluoroelastomer",
                    ),
                    ValueSpec(
                        "Color",
                        "Black",
                        status="conflict",
                        note="Spec row states Black",
                    ),
                    ValueSpec(
                        "Color",
                        "Rust Brown",
                        status="conflict",
                        note="Packaging label states Rust Brown",
                    ),
                    ValueSpec("Thickness", "3.2", unit="mm", tolerance="±0.2 mm"),
                    ValueSpec("Max Pressure", "40", unit="bar"),
                ),
            ),
        ),
    ),
    DocumentSpec(
        document_id="c3030001",
        folder="product-drawings",
        file_name="8810400215-RevA [c3030001].pdf",
        pages=(
            PageSpec(
                page_id="c3030001-p1",
                physical_page=1,
                product_code="8810400215",
                product_title="Rotary Shaft Seal Ring 45x65x10 (Rev A)",
                material="PTFE Composite",
                description="Machined rotary shaft seal drawing, initial Rev A release",
                elaboration_date="14/03/2023",
                drawing_date="14/03/2023",
                schematic="ring",
                values=(
                    ValueSpec("Customer", "Summit Pumps Ltd."),
                    ValueSpec("Sales Rep", "Elena Vance"),
                    ValueSpec("Inner Diameter", "45", unit="mm", tolerance="±0.05 mm"),
                    ValueSpec("Outer Diameter", "65", unit="mm"),
                    ValueSpec("Width", "10", unit="mm"),
                    ValueSpec("Max Shaft Speed", "12", unit="m/s"),
                    ValueSpec("Revision", "Rev A"),
                ),
            ),
        ),
    ),
    DocumentSpec(
        document_id="c3030002",
        folder="product-drawings",
        file_name="8810400215-RevB [c3030002].pdf",
        pages=(
            PageSpec(
                page_id="c3030002-p1",
                physical_page=1,
                product_code="8810400215",
                product_title="Rotary Shaft Seal Ring 45x65x10 (Rev B)",
                material="PTFE Composite",
                description=(
                    "Updated rotary shaft seal drawing with tighter tolerance and higher speed "
                    "rating"
                ),
                elaboration_date="22/09/2025",
                drawing_date="22/09/2025",
                schematic="ring",
                values=(
                    ValueSpec("Customer", "Summit Pumps Ltd."),
                    ValueSpec("Sales Rep", "Elena Vance"),
                    ValueSpec("Inner Diameter", "45", unit="mm", tolerance="±0.02 mm"),
                    ValueSpec("Outer Diameter", "65", unit="mm"),
                    ValueSpec("Width", "10", unit="mm"),
                    ValueSpec("Max Shaft Speed", "18", unit="m/s"),
                    ValueSpec("Revision", "Rev B"),
                    ValueSpec("Revision Note", "Updated lip profile for higher shaft speed"),
                ),
            ),
        ),
    ),
    DocumentSpec(
        document_id="c3030003",
        folder="product-drawings",
        file_name="8810400215-RevC-Proto [c3030003].pdf",
        restricted=True,
        pages=(
            PageSpec(
                page_id="c3030003-p1",
                physical_page=1,
                product_code="8810400215",
                product_title="Rotary Shaft Seal Ring 45x65x10 (Rev C Prototype)",
                material="PTFE Carbon-Filled",
                description="Internal engineering prototype revision with carbon-filled compound",
                elaboration_date="10/01/2026",
                drawing_date="10/01/2026",
                schematic="ring",
                values=(
                    ValueSpec("Customer", "Summit Pumps Ltd."),
                    ValueSpec("Sales Rep", "Devon Brooks"),
                    ValueSpec("Inner Diameter", "45", unit="mm", tolerance="±0.01 mm"),
                    ValueSpec("Max Shaft Speed", "24", unit="m/s"),
                    ValueSpec("Revision", "Rev C Prototype"),
                ),
            ),
        ),
    ),
    DocumentSpec(
        document_id="d4040001",
        folder="product-drawings",
        file_name="8890550099-AeroSeal [d4040001].pdf",
        restricted=True,
        pages=(
            PageSpec(
                page_id="d4040001-p1",
                physical_page=1,
                product_code="8890550099",
                product_title="Cryogenic Turbine Labyrinth Seal",
                material="Inconel 718 / Graphite",
                description="Restricted engineering drawing for cryogenic propulsion seal",
                date="2025-11-04",
                schematic="ring",
                values=(
                    ValueSpec("Customer", "Vanguard Propulsion Corp."),
                    ValueSpec("Sales Rep", "Devon Brooks"),
                    ValueSpec("Operating Temperature", "-196 to 540", unit="°C"),
                    ValueSpec("Burst Pressure", "120", unit="bar"),
                    ValueSpec("Clearance", "0.08", unit="mm", tolerance="±0.01 mm"),
                ),
            ),
        ),
    ),
    DocumentSpec(
        document_id="d4040002",
        folder="technical-sheets",
        file_name="NSX-900-PRO [d4040002].pdf",
        restricted=True,
        pages=(
            PageSpec(
                page_id="d4040002-p1",
                physical_page=1,
                product_code="NSX-900-PRO",
                product_title="Prototype Aramid Expansion Joint",
                material="Para-Aramid Composite",
                description="Restricted pre-production expansion joint specification",
                date="2025-10-15",
                values=(
                    ValueSpec("Customer", "Apex Defense Dynamics"),
                    ValueSpec("Sales Rep", "Devon Brooks"),
                    ValueSpec("Operating Temperature", "310", unit="°C"),
                    ValueSpec("Max Pressure", "65", unit="bar"),
                    ValueSpec("Axial Travel", "35", unit="mm"),
                ),
            ),
        ),
    ),
    DocumentSpec(
        document_id="e5050001",
        folder="product-drawings",
        file_name="NSD-312-DRAFT [e5050001].pdf",
        pages=(
            PageSpec(
                page_id="e5050001-p1",
                physical_page=1,
                product_code="NSD-312",
                product_title="Filter Dust Sleeve 150x900 (Draft)",
                material="Aramid Felt",
                description="Preliminary shop drawing awaiting engineering sign-off",
                date="2025-07-08",
                is_draft=True,
                schematic="sleeve",
                values=(
                    ValueSpec("Customer", "Northstar Cement Plant A"),
                    ValueSpec("Sales Rep", "Marcus Chen"),
                    ValueSpec("Diameter", "150", unit="mm", tolerance="±2 mm"),
                    ValueSpec("Length", "900", unit="mm"),
                    ValueSpec("Collar Type", "Snap-Band Steel Ring"),
                ),
            ),
        ),
    ),
    DocumentSpec(
        document_id="e5050002",
        folder="forms",
        file_name="NSF-001-OrderForm [e5050002].pdf",
        pages=(
            PageSpec(
                page_id="e5050002-p1",
                physical_page=1,
                product_code="NSF-001",
                product_title="Custom Belt and Gasket Order Form",
                material="",
                description="Blank intake form for custom industrial orders",
                is_blank_form=True,
                values=(
                    ValueSpec("Customer Name", "", status="blank"),
                    ValueSpec("Belt Width", "", status="blank"),
                    ValueSpec("Target Temperature", "", status="blank"),
                ),
            ),
        ),
    ),
    DocumentSpec(
        document_id="f6060001",
        folder="catalogs-and-brochures",
        file_name="NovaSeal-Thermal-Catalog-2025 [f6060001].pdf",
        pages=(
            PageSpec(
                page_id="f6060001-p1",
                physical_page=1,
                product_code="NSC-500",
                product_title="Thermal Sleeve Series Catalog Excerpt",
                material="Silicone Fiberglass",
                description="Multi-product thermal sleeve overview covering NSC-500 and NSC-520",
                date="2025-03-01",
                values=(
                    ValueSpec("Sales Rep", "Elena Vance"),
                    ValueSpec("Operating Temperature", "260", unit="°C", product_code="NSC-500"),
                    ValueSpec("Dielectric Strength", "10", unit="kV", product_code="NSC-500"),
                    ValueSpec("Operating Temperature", "315", unit="°C", product_code="NSC-520"),
                    ValueSpec("Flame Rating", "UL 94 V-0", product_code="NSC-520"),
                ),
            ),
            PageSpec(
                page_id="f6060001-p2",
                physical_page=2,
                product_code="NSC-610",
                product_title="Braided Packing Series Catalog Excerpt",
                material="PTFE Graphite",
                description="Multi-product pump packing excerpt covering NSC-610 and NSC-620",
                date="2025-03-01",
                values=(
                    ValueSpec("Sales Rep", "Marcus Chen"),
                    ValueSpec(
                        "Operating Temperature",
                        "-200 to 280",
                        unit="°C",
                        product_code="NSC-610",
                    ),
                    ValueSpec("Max Shaft Speed", "20", unit="m/s", product_code="NSC-610"),
                    ValueSpec("pH Range", "0-14", product_code="NSC-610"),
                    ValueSpec(
                        "Operating Temperature",
                        "-100 to 240",
                        unit="°C",
                        product_code="NSC-620",
                    ),
                ),
            ),
        ),
    ),
    DocumentSpec(
        document_id="g7070001",
        folder="technical-sheets",
        file_name="NSM-440 [g7070001].pdf",
        pages=(
            PageSpec(
                page_id="g7070001-p1",
                physical_page=1,
                product_code="NSM-440",
                product_title="Kiln Dust Collector Bag",
                material="Aramid Felt 550",
                description="High-temperature kiln exhaust filter bag with heavy aramid felt",
                date="2025-08-19",
                values=(
                    ValueSpec("Customer", "Northstar Cement Plant B"),
                    ValueSpec("Sales Rep", "Elena Vance"),
                    ValueSpec("Operating Temperature", "200", unit="°C"),
                    ValueSpec("Air Permeability", "140", unit="L/dm2/min"),
                    ValueSpec("Diameter", "160", unit="mm"),
                    ValueSpec("Length", "2400", unit="mm"),
                ),
            ),
        ),
    ),
    DocumentSpec(
        document_id="g7070002",
        folder="technical-sheets",
        file_name="NSV-820 [g7070002].pdf",
        curation={
            "g7070002-p1": {
                "older_version": (
                    "Curation note: superseded by the 2026 actuator seal revision pack "
                    "(no date printed on sheet)."
                )
            }
        },
        pages=(
            PageSpec(
                page_id="g7070002-p1",
                physical_page=1,
                product_code="NSV-820",
                product_title="Pneumatic Rotary Actuator Seal Kit",
                material="Fluoroelastomer FKM",
                description="Replacement seal kit for pneumatic rotary actuators",
                values=(
                    ValueSpec("Customer", "Kestrel Valve Systems"),
                    ValueSpec("Sales Rep", "Priya Nair"),
                    ValueSpec("Operating Temperature", "-20 to 200", unit="°C"),
                    ValueSpec("Pressure Rating", "16", unit="bar"),
                    ValueSpec("Cycle Life", "500000", unit="cycles"),
                ),
            ),
        ),
    ),
)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def _draw_bold(
    draw: ImageDraw.ImageDraw,
    pos: tuple[int, int],
    text: str,
    size: int,
    fill: tuple[int, int, int],
) -> None:
    if size >= 24:
        draw.text(pos, text, font=_font(size), fill=fill, stroke_width=1, stroke_fill=fill)
    else:
        draw.text(pos, text, font=_font(size), fill=fill)


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    size: int,
    fill: tuple[int, int, int],
    *,
    bold: bool = False,
) -> None:
    font = _font(size)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    text_w = right - left
    text_h = bottom - top
    x = box[0] + (box[2] - box[0] - text_w) // 2 - left
    y = box[1] + (box[3] - box[1] - text_h) // 2 - top
    if bold and size >= 22:
        draw.text((x, y), text, font=font, fill=fill, stroke_width=1, stroke_fill=fill)
    else:
        draw.text((x, y), text, font=font, fill=fill)


def _draw_schematic(draw: ImageDraw.ImageDraw, kind: str, top: int) -> int:
    """Draw a clean minimalist engineering schematic box and return the new y cursor."""
    box_left, box_right = 50, PAGE_WIDTH - 50
    box_bottom = top + 205
    draw.rounded_rectangle(
        (box_left, top, box_right, box_bottom),
        radius=8,
        fill=(248, 250, 252),
        outline=(203, 213, 225),
        width=2,
    )
    _draw_bold(
        draw, (box_left + 18, top + 12), "ENGINEERING SCHEMATIC (NOT TO SCALE)", 14, (71, 85, 105)
    )

    if kind == "ring":
        cx, cy = 240, top + 115
        draw.ellipse((cx - 68, cy - 68, cx + 68, cy + 68), outline=(15, 41, 66), width=3)
        draw.ellipse((cx - 42, cy - 42, cx + 42, cy + 42), outline=(29, 78, 216), width=2)
        draw.line((cx - 84, cy, cx + 84, cy), fill=(148, 163, 184), width=1)
        draw.line((cx, cy - 80, cx, cy + 80), fill=(148, 163, 184), width=1)
        draw.text((cx + 80, cy - 46), "OD Profile", font=_font(14), fill=(51, 65, 85))
        draw.text((cx + 80, cy - 22), "ID Bore", font=_font(14), fill=(29, 78, 216))

        # Cross-section view on right
        sx, sy = 560, top + 58
        draw.rectangle(
            (sx, sy, sx + 170, sy + 110), fill=(226, 232, 240), outline=(15, 41, 66), width=2
        )
        draw.rectangle(
            (sx + 25, sy + 26, sx + 145, sy + 84),
            fill=(255, 255, 255),
            outline=(29, 78, 216),
            width=2,
        )
        draw.line((sx, sy + 126, sx + 170, sy + 126), fill=(15, 41, 66), width=2)
        draw.text((sx + 28, sy + 130), "SECTION A-A (WIDTH)", font=_font(13), fill=(51, 65, 85))
    elif kind == "sleeve":
        sx, sy = 150, top + 64
        draw.rectangle(
            (sx, sy, sx + 480, sy + 88), fill=(241, 245, 249), outline=(15, 41, 66), width=3
        )
        draw.rectangle(
            (sx, sy - 6, sx + 32, sy + 94), fill=(203, 213, 225), outline=(29, 78, 216), width=2
        )
        draw.line((sx, sy + 114, sx + 480, sy + 114), fill=(51, 65, 85), width=2)
        draw.text((sx + 185, sy + 118), "LENGTH (L)", font=_font(14), fill=(51, 65, 85))
        draw.line((sx + 510, sy, sx + 510, sy + 88), fill=(29, 78, 216), width=2)
        draw.text((sx + 524, sy + 34), "DIAMETER (D)", font=_font(14), fill=(29, 78, 216))
        draw.text(
            (sx + 44, sy + 34), "SNAP-BAND COLLAR & FILTER BODY", font=_font(15), fill=(71, 85, 105)
        )

    return box_bottom + 24


def render_page_image(doc: DocumentSpec, page: PageSpec, total_pages: int) -> Image.Image:
    """Render a crisp 1000x1300 engineering sheet PNG for the given synthetic page."""
    img = Image.new("RGBA", (PAGE_WIDTH, PAGE_HEIGHT), (255, 255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Subtle page frame
    draw.rectangle((16, 16, PAGE_WIDTH - 16, PAGE_HEIGHT - 16), outline=(203, 213, 225), width=2)

    # Top header banner
    draw.rectangle((16, 16, PAGE_WIDTH - 16, 128), fill=(15, 41, 66))
    draw.rectangle((16, 124, PAGE_WIDTH - 16, 130), fill=(20, 184, 166))
    _draw_bold(draw, (50, 38), "NOVASEAL INDUSTRIAL", 30, (255, 255, 255))
    draw.text(
        (50, 82),
        "Engineered Sealing, Belting & Thermal Protection Systems",
        font=_font(16),
        fill=(203, 213, 225),
    )

    badge_text, badge_color = DOC_TYPE_BADGES.get(doc.folder, ("DOCUMENT", (71, 85, 105)))
    badge_box = (PAGE_WIDTH - 295, 42, PAGE_WIDTH - 46, 94)
    draw.rounded_rectangle(badge_box, radius=6, fill=badge_color)
    _draw_centered_text(draw, badge_box, badge_text, 17, (255, 255, 255))

    y = 148

    # Restricted banner if applicable
    if doc.restricted:
        banner_box = (50, y, PAGE_WIDTH - 50, y + 46)
        draw.rounded_rectangle(
            banner_box,
            radius=6,
            fill=(254, 226, 226),
            outline=(185, 28, 28),
            width=2,
        )
        _draw_centered_text(
            draw,
            banner_box,
            "RESTRICTED - ENGINEERING ACCESS ONLY",
            19,
            (153, 27, 27),
        )
        y += 62

    # Draft banner if applicable
    if page.is_draft:
        banner_box = (50, y, PAGE_WIDTH - 50, y + 42)
        draw.rounded_rectangle(
            banner_box,
            radius=6,
            fill=(254, 243, 199),
            outline=(217, 119, 6),
            width=2,
        )
        _draw_centered_text(
            draw,
            banner_box,
            "PRELIMINARY DRAFT - AWAITING ENGINEERING SIGN-OFF",
            17,
            (146, 64, 14),
        )
        y += 58

    # Identity header card + right-side engineering title block
    meta_box_bottom = y + 168
    draw.rounded_rectangle(
        (50, y, 650, meta_box_bottom),
        radius=8,
        fill=(248, 250, 252),
        outline=(226, 232, 240),
        width=2,
    )
    draw.text((68, y + 14), "PART / DOCUMENT CODE", font=_font(13), fill=(100, 116, 139))
    _draw_bold(draw, (68, y + 32), page.product_code, 28, (15, 41, 66))
    _draw_bold(draw, (68, y + 70), page.product_title, 19, (30, 41, 59))
    desc_lines = textwrap.wrap(page.description, width=62)[:3]
    for idx, line in enumerate(desc_lines):
        draw.text((68, y + 102 + idx * 20), line, font=_font(15), fill=(71, 85, 105))

    # Right-hand title block (Document ID, Page, Date, Material)
    draw.rounded_rectangle(
        (670, y, PAGE_WIDTH - 50, meta_box_bottom),
        radius=8,
        fill=(255, 255, 255),
        outline=(148, 163, 184),
        width=2,
    )
    date_label = page.date or page.drawing_date or page.elaboration_date or "Unprinted"
    meta_rows = [
        ("DOC ID", doc.document_id),
        ("PAGE", f"{page.physical_page} of {total_pages}"),
        ("DATE", date_label),
        ("MATERIAL", page.material or "(Not Specified)"),
    ]
    row_h = 42
    for idx, (label, val) in enumerate(meta_rows):
        ry = y + idx * row_h
        if idx > 0:
            draw.line((670, ry, PAGE_WIDTH - 50, ry), fill=(203, 213, 225), width=1)
        draw.text((682, ry + 5), label, font=_font(11), fill=(100, 116, 139))
        short_val = val if len(val) <= 27 else val[:24] + "..."
        draw.text((682, ry + 20), short_val, font=_font(14), fill=(15, 23, 42))

    y = meta_box_bottom + 24

    # Optional schematic for drawings
    if page.schematic:
        y = _draw_schematic(draw, page.schematic, y)

    if page.is_blank_form:
        _draw_bold(draw, (50, y), "CUSTOMER ORDER INTAKE FIELDS (BLANK FORM)", 18, (15, 41, 66))
        y += 34
        draw.text(
            (50, y),
            "Material Family:   [  ] Silicone   [  ] PTFE   [  ] Polyurethane   [  ] Elastomer",
            font=_font(16),
            fill=(51, 65, 85),
        )
        y += 40
        for item in page.values:
            draw.text((50, y), f"{item.property}:", font=_font(17), fill=(15, 23, 42))
            draw.rounded_rectangle(
                (270, y - 6, PAGE_WIDTH - 50, y + 36),
                radius=4,
                fill=(255, 255, 255),
                outline=(148, 163, 184),
                width=2,
            )
            draw.text(
                (284, y + 6),
                "(leave blank until order confirmation)",
                font=_font(14),
                fill=(148, 163, 184),
            )
            y += 64

        y += 30
        draw.rounded_rectangle(
            (50, y, PAGE_WIDTH - 50, y + 130),
            radius=6,
            fill=(248, 250, 252),
            outline=(203, 213, 225),
            width=2,
        )
        _draw_bold(draw, (70, y + 16), "APPROVAL & SIGN-OFF", 15, (71, 85, 105))
        draw.line((70, y + 92, 430, y + 92), fill=(100, 116, 139), width=1)
        draw.text(
            (70, y + 98), "Customer Authorized Signature", font=_font(13), fill=(100, 116, 139)
        )
        draw.line((520, y + 92, 880, y + 92), fill=(100, 116, 139), width=1)
        draw.text((520, y + 98), "Date (YYYY-MM-DD)", font=_font(13), fill=(100, 116, 139))
    else:
        _draw_bold(
            draw, (50, y), "TECHNICAL SPECIFICATIONS & EXTRACTED ATTRIBUTES", 18, (15, 41, 66)
        )
        y += 32

        # Table header
        col_x = (50, 195, 445, 700, PAGE_WIDTH - 50)
        draw.rectangle((col_x[0], y, col_x[4], y + 38), fill=(15, 41, 66))
        headers = ("Item Code", "Property", "Stated Value", "Tolerance / Conditions")
        for idx, title in enumerate(headers):
            draw.text((col_x[idx] + 12, y + 10), title, font=_font(15), fill=(255, 255, 255))
        y += 38

        conflict_items: list[ValueSpec] = []
        for idx, item in enumerate(page.values):
            item_code = item.product_code or page.product_code
            val_display = f"{item.value} {item.unit}".strip() if item.unit else item.value
            detail_parts = [p for p in (item.tolerance, item.conditions, item.note) if p]
            detail_text = " | ".join(detail_parts) if detail_parts else "-"

            val_lines = textwrap.wrap(val_display, width=26) or [""]
            det_lines = textwrap.wrap(detail_text, width=27) or ["-"]
            prop_lines = textwrap.wrap(item.property, width=25) or [""]
            line_count = max(len(val_lines), len(det_lines), len(prop_lines))
            row_height = max(40, 16 + line_count * 20)

            is_conflict = item.status == "conflict"
            if is_conflict:
                conflict_items.append(item)
                bg = (254, 242, 242)
                fg = (153, 27, 27)
            else:
                bg = (248, 250, 252) if idx % 2 == 1 else (255, 255, 255)
                fg = (15, 23, 42)

            draw.rectangle(
                (col_x[0], y, col_x[4], y + row_height), fill=bg, outline=(226, 232, 240)
            )
            for cx in col_x[1:-1]:
                draw.line((cx, y, cx, y + row_height), fill=(226, 232, 240), width=1)

            draw.text((col_x[0] + 12, y + 10), item_code, font=_font(14), fill=fg)
            for li, line in enumerate(prop_lines):
                draw.text((col_x[1] + 12, y + 10 + li * 20), line, font=_font(14), fill=fg)
            for li, line in enumerate(val_lines):
                draw.text((col_x[2] + 12, y + 10 + li * 20), line, font=_font(14), fill=fg)
            for li, line in enumerate(det_lines):
                draw.text((col_x[3] + 12, y + 10 + li * 20), line, font=_font(13), fill=fg)
            y += row_height

        # Prominent red conflict callout box
        if conflict_items:
            y += 26
            box_height = 54 + len(conflict_items) * 28
            draw.rounded_rectangle(
                (50, y, PAGE_WIDTH - 50, y + box_height),
                radius=8,
                fill=(254, 242, 242),
                outline=(185, 28, 28),
                width=3,
            )
            _draw_bold(
                draw,
                (70, y + 14),
                "SOURCE CONFLICT NOTICE - VERIFY BEFORE MANUFACTURING",
                16,
                (153, 27, 27),
            )
            cy = y + 44
            for c_item in conflict_items:
                line = f"- {c_item.property}: {c_item.value} ({c_item.note})"
                draw.text((74, cy), line, font=_font(14), fill=(127, 29, 29))
                cy += 26

    # Footer bar
    draw.line(
        (50, PAGE_HEIGHT - 74, PAGE_WIDTH - 50, PAGE_HEIGHT - 74), fill=(203, 213, 225), width=1
    )
    draw.text(
        (50, PAGE_HEIGHT - 58),
        f"NovaSeal Industrial (Synthetic Portfolio Data)  |  {doc.file_name}",
        font=_font(13),
        fill=(100, 116, 139),
    )
    draw.text(
        (PAGE_WIDTH - 150, PAGE_HEIGHT - 58),
        f"Page {page.physical_page} of {total_pages}",
        font=_font(13),
        fill=(100, 116, 139),
    )

    # Diagonal translucent DRAFT watermark
    if page.is_draft:
        overlay = Image.new("RGBA", (PAGE_WIDTH, PAGE_HEIGHT), (0, 0, 0, 0))
        stamp = Image.new("RGBA", (900, 260), (0, 0, 0, 0))
        sdraw = ImageDraw.Draw(stamp)
        sdraw.text(
            (180, 40),
            "DRAFT",
            font=_font(170),
            fill=(220, 38, 38, 68),
        )
        rotated = stamp.rotate(34, expand=True)
        ox = (PAGE_WIDTH - rotated.width) // 2
        oy = (PAGE_HEIGHT - rotated.height) // 2
        overlay.alpha_composite(rotated, (ox, oy))
        img = Image.alpha_composite(img, overlay)

    return img.convert("RGB")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def generate_corpus(output_dir: Path = DATA_DIR) -> dict[str, int]:
    """Generate all NovaSeal Industrial JSON, PNG, PDF, selection, and config artifacts."""
    renders_dir = output_dir / "renders"
    extractor_dir = output_dir / "results" / "extractor" / "run1"
    pdfs_root = output_dir / "pdfs"

    renders_dir.mkdir(parents=True, exist_ok=True)
    extractor_dir.mkdir(parents=True, exist_ok=True)

    selection_pages: list[dict[str, Any]] = []
    restricted_documents: list[str] = []
    curation: dict[str, dict[str, Any]] = {}

    pdf_count = 0
    page_count = 0

    for doc in CORPUS_DOCUMENTS:
        if doc.restricted:
            restricted_documents.append(doc.document_id)
        for page_id, note_map in doc.curation.items():
            curation[page_id] = dict(note_map)

        rendered_pages: list[Image.Image] = []
        total_pages = len(doc.pages)

        for page in doc.pages:
            page_count += 1
            selection_pages.append(
                {
                    "page_id": page.page_id,
                    "document_id": doc.document_id,
                    "relative_path": doc.relative_path,
                    "physical_page": page.physical_page,
                    "image": f"{page.page_id}.png",
                }
            )

            document_payload: dict[str, Any] = {
                "product_code": page.product_code,
                "product_title": page.product_title,
                "material": page.material,
                "description": page.description,
                "identity_note": page.identity_note,
                "is_draft": page.is_draft,
                "is_blank_form": page.is_blank_form,
            }
            if page.date:
                document_payload["date"] = page.date
            if page.elaboration_date:
                document_payload["elaboration_date"] = page.elaboration_date
            if page.drawing_date:
                document_payload["drawing_date"] = page.drawing_date

            extract_payload = {
                "page_id": page.page_id,
                "document_id": doc.document_id,
                "physical_page": page.physical_page,
                "document": document_payload,
                "values": [val.to_json() for val in page.values],
            }
            _write_json(extractor_dir / f"{page.page_id}.json", extract_payload)

            rendered = render_page_image(doc, page, total_pages)
            rendered.save(renders_dir / f"{page.page_id}.png", format="PNG", optimize=True)
            rendered_pages.append(rendered)

        pdf_path = pdfs_root / doc.relative_path
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        rendered_pages[0].save(
            pdf_path,
            format="PDF",
            resolution=150.0,
            save_all=True,
            append_images=rendered_pages[1:],
            author="NovaSeal Industrial",
            producer="NovaSeal Synthetic Corpus Generator",
            creationDate=DETERMINISTIC_PDF_TIME,
            modDate=DETERMINISTIC_PDF_TIME,
        )
        pdf_count += 1

    _write_json(
        output_dir / "selection.json",
        {
            "root": "pdfs",
            "pages": selection_pages,
        },
    )

    _write_json(
        output_dir / "corpus_config.json",
        {
            "label": "NovaSeal Industrial Technical Corpus",
            "sources": ["."],
            "selection_file": "selection.json",
            "extractor_dir": "results/extractor/run1",
            "renders_dir": "renders",
            "restricted_documents": restricted_documents,
            "curation": curation,
        },
    )

    return {
        "documents": pdf_count,
        "pages": page_count,
        "restricted_documents": len(restricted_documents),
    }


def main() -> None:
    counts = generate_corpus()
    print(
        f"Generated NovaSeal corpus in {DATA_DIR.relative_to(REPO_ROOT)}: "
        f"{counts['documents']} PDFs, {counts['pages']} pages "
        f"({counts['restricted_documents']} restricted documents)."
    )


if __name__ == "__main__":
    main()
