"""Synthetic labelled PDFs for benchmarking, generated in code.

A minimal PDF writer (FlateDecode content streams, Helvetica, Tj text)
plus a small labelled dataset: multi-page documents where each question
has a known answer sentence on a known page, early pages act as keyword
distractors, and some questions are unanswerable from the corpus.

Synthetic data measures the pipeline (extraction, ranking, citation,
abstention), not real-world document difficulty. Numbers from it must
not be read as accuracy on arbitrary PDFs.
"""
from __future__ import annotations

import textwrap
import zlib
from dataclasses import dataclass


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_pdf(pages: list[str], compress: bool = True) -> bytes:
    """Build a minimal multi-page text-layer PDF from page strings."""
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)  # 1-based object number

    # Reserve: 1=Catalog, 2=Pages, 3=Font; page/content objects follow.
    objects = [b"", b"", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    page_nums = []
    for page_text in pages:
        lines: list[str] = []
        for paragraph in page_text.split("\n"):
            lines.extend(textwrap.wrap(paragraph, width=88) or [""])
        stream_lines = ["BT /F1 11 Tf 56 760 Td 15 TL"]
        for i, line in enumerate(lines):
            if i:
                stream_lines.append("T*")
            stream_lines.append(f"({_escape(line)}) Tj")
        stream_lines.append("ET")
        raw = "\n".join(stream_lines).encode("latin-1")
        if compress:
            data = zlib.compress(raw)
            stream = (b"<< /Length " + str(len(data)).encode()
                      + b" /Filter /FlateDecode >>\nstream\n" + data
                      + b"\nendstream")
        else:
            stream = (b"<< /Length " + str(len(raw)).encode()
                      + b" >>\nstream\n" + raw + b"\nendstream")
        content_num = add(stream)
        page_num = add(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_num} 0 R "
            f"/Resources << /Font << /F1 3 0 R >> >> >>".encode()
        )
        page_nums.append(page_num)
    kids = " ".join(f"{n} 0 R" for n in page_nums)
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_nums)} >>".encode()

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{i} 0 obj\n".encode())
        out.extend(body)
        out.extend(b"\nendobj\n")
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    out.extend(b"0000000000 65535 f \n")
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode())
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode()
    )
    return bytes(out)


@dataclass
class LabelledQuestion:
    question: str
    expected: str | None  # substring the answer must contain; None = unanswerable
    doc: str | None
    page: int | None


# Each document: page 1 is a keyword distractor, facts sit on later pages.
_DOCUMENTS: dict[str, list[str]] = {
    "harbor-guide.pdf": [
        "The harbor guide explains ferry schedules, ticket offices, and "
        "lighthouse visits for visitors. Ferry passengers should arrive "
        "early and check the harbor notice board before boarding.",
        "The harbor ferry to Larkspur Island departs at 06:40 from Pier 9 "
        "every weekday. The ferry crossing to Larkspur Island takes "
        "thirty five minutes in calm weather.",
        "Waterfront cafes near the harbor serve breakfast from early "
        "morning. Cyclists can rent bicycles beside the marina office "
        "and follow the coastal path north.",
        "The harbor lighthouse museum ticket costs 14 dollars for adults. "
        "The lighthouse museum opens at 09:00 and the last entry is one "
        "hour before closing.",
    ],
    "orchard-manual.pdf": [
        "This orchard manual covers apple pruning, irrigation, and harvest "
        "planning for small growers. Orchard rows should be checked "
        "weekly during the growing season.",
        "Drip irrigation lines in the orchard run for 90 minutes each "
        "morning in July. The irrigation pump draws water from the "
        "storage tank beside the barn.",
        "Apple trees are pruned in late winter before buds open. "
        "Pruning cuts should be made just above an outward facing bud "
        "to encourage open growth.",
        "The orchard harvest crew picks Gala apples starting September 12 "
        "this year. Gala apples are stored in the cold room at two "
        "degrees until packing.",
    ],
    "railway-notes.pdf": [
        "These railway notes describe signal boxes, platform safety, and "
        "timetable changes on the valley line. Railway staff review the "
        "notes before each timetable change.",
        "The valley railway signal box at Milltown controls 18 signals. "
        "Milltown signal box was rebuilt after the flood and reopened "
        "with new lever frames.",
        "Platform surfaces are inspected every month for cracks and "
        "drainage problems. Loose platform edging stones are marked "
        "with yellow paint until repaired.",
        "The last valley railway train to Northgate leaves at 23:15 on "
        "Fridays. The Northgate train stops at Milltown and Ashford "
        "before reaching the terminus.",
    ],
    "bakery-handbook.pdf": [
        "The bakery handbook explains sourdough starter care, oven "
        "temperatures, and flour storage. Bakery staff feed the starter "
        "before mixing the morning dough.",
        "Sourdough loaves bake at 240 degrees for the first twenty "
        "minutes. The bakery oven is preheated with the Dutch oven "
        "inside so the crust forms quickly.",
        "Flour is stored in sealed bins away from the oven heat. "
        "Wholemeal flour is milled weekly and labelled with the "
        "milling date on each bin.",
        "The bakery sells cardamom buns only on Saturday mornings. "
        "Cardamom buns are glazed with syrup while still warm from "
        "the oven tray.",
    ],
    "observatory-log.pdf": [
        "The observatory log records telescope maintenance, dome "
        "repairs, and public viewing nights. Observatory volunteers "
        "check the dome shutters before every session.",
        "The main observatory telescope mirror was recoated in March "
        "this year. The telescope mirror coating improved faint star "
        "visibility during spring observations.",
        "Public viewing nights run on the first Friday of each month. "
        "Visitors queue beside the dome stairs and guides explain "
        "constellation charts.",
        "The observatory weather station recorded 62 millimetres of "
        "rain in November. The weather station anemometer was replaced "
        "after storm damage in October.",
    ],
    "pottery-studio.pdf": [
        "The pottery studio guide covers clay storage, wheel "
        "maintenance, and kiln firing schedules. Studio members clean "
        "their wheels after every throwing session.",
        "Stoneware clay in the pottery studio is wedged for ten "
        "minutes before throwing. Wedged clay is stored in damp "
        "boxes to keep an even moisture level.",
        "Glaze buckets are stirred before dipping and sieved monthly. "
        "Test tiles for every new glaze batch are fired beside the "
        "kiln door.",
        "The pottery kiln fires stoneware to cone 6 over eleven hours. "
        "Kiln firing logs record temperature readings every thirty "
        "minutes during the schedule.",
    ],
    "wetland-survey.pdf": [
        "This wetland survey summarises reed beds, bird counts, and "
        "water level monitoring at the reserve. Survey volunteers "
        "walk the boardwalk transects each month.",
        "Surveyors counted 143 nesting lapwings in the wetland reserve "
        "this spring. Lapwing nests were marked with small flags so "
        "machinery could avoid them.",
        "Reed beds are cut in rotation over winter to keep open water. "
        "Cut reed is stacked on the bank and removed before spring "
        "growth begins.",
        "Water level gauges in the wetland are read every Monday "
        "morning. The gauges showed the highest water level after "
        "February storms flooded the lower meadow.",
    ],
    "clocktower-history.pdf": [
        "This clocktower history describes the bell chamber, clock "
        "mechanism, and restoration appeals. The clocktower is open "
        "to visitors on heritage weekends.",
        "The clocktower bell weighs 820 kilograms and was cast in "
        "1894. The bell is rung by hand for weddings and civic "
        "ceremonies in the square.",
        "Restoration of the clock mechanism replaced worn brass gears. "
        "Volunteers wind the clock weights every Sunday afternoon "
        "through the tower hatch.",
        "The clocktower stairs contain 127 stone steps to the bell "
        "chamber. Visitors climb the narrow stairs in single file "
        "behind a guide.",
    ],
}

_QUESTIONS: list[LabelledQuestion] = [
    LabelledQuestion("What time does the harbor ferry to Larkspur Island depart from Pier 9?",
                     "06:40", "harbor-guide.pdf", 2),
    LabelledQuestion("How much does the harbor lighthouse museum ticket cost for adults?",
                     "14 dollars", "harbor-guide.pdf", 4),
    LabelledQuestion("How long do drip irrigation lines in the orchard run each morning in July?",
                     "90 minutes", "orchard-manual.pdf", 2),
    LabelledQuestion("When does the orchard harvest crew pick Gala apples this year?",
                     "September 12", "orchard-manual.pdf", 4),
    LabelledQuestion("How many signals does the valley railway signal box at Milltown control?",
                     "18 signals", "railway-notes.pdf", 2),
    LabelledQuestion("When does the last valley railway train to Northgate leave on Fridays?",
                     "23:15", "railway-notes.pdf", 4),
    LabelledQuestion("At what temperature do sourdough loaves bake in the bakery oven?",
                     "240 degrees", "bakery-handbook.pdf", 2),
    LabelledQuestion("When does the bakery sell cardamom buns?",
                     "Saturday", "bakery-handbook.pdf", 4),
    LabelledQuestion("When was the main observatory telescope mirror recoated?",
                     "March", "observatory-log.pdf", 2),
    LabelledQuestion("How much rain did the observatory weather station record in November?",
                     "62 millimetres", "observatory-log.pdf", 4),
    LabelledQuestion("How long is stoneware clay wedged in the pottery studio before throwing?",
                     "ten minutes", "pottery-studio.pdf", 2),
    LabelledQuestion("To what cone does the pottery kiln fire stoneware?",
                     "cone 6", "pottery-studio.pdf", 4),
    LabelledQuestion("How many nesting lapwings did surveyors count in the wetland reserve?",
                     "143", "wetland-survey.pdf", 2),
    LabelledQuestion("When are water level gauges in the wetland read?",
                     "Monday", "wetland-survey.pdf", 4),
    LabelledQuestion("How much does the clocktower bell weigh?",
                     "820 kilograms", "clocktower-history.pdf", 2),
    LabelledQuestion("How many stone steps do the clocktower stairs contain?",
                     "127", "clocktower-history.pdf", 4),
    # Unanswerable: plausible attributes absent from the corpus.
    LabelledQuestion("What is the harbor ferry captain's home telephone number?",
                     None, None, None),
    LabelledQuestion("What salary does the orchard harvest manager earn each month?",
                     None, None, None),
    LabelledQuestion("Which hotel do valley railway drivers stay in overnight?",
                     None, None, None),
    LabelledQuestion("What brand of coffee does the bakery cafe serve to customers?",
                     None, None, None),
    LabelledQuestion("What telescope did the observatory founder buy in childhood?",
                     None, None, None),
    LabelledQuestion("How much does pottery studio membership cost per year?",
                     None, None, None),
    LabelledQuestion("Which airline flies over the wetland reserve to the capital?",
                     None, None, None),
    LabelledQuestion("Who painted the portrait hanging inside the clocktower office?",
                     None, None, None),
]


def build_dataset() -> tuple[dict[str, bytes], list[LabelledQuestion]]:
    """Return {doc name: PDF bytes} and the labelled questions."""
    docs = {name: make_pdf(pages) for name, pages in _DOCUMENTS.items()}
    return docs, list(_QUESTIONS)


def document_pages() -> dict[str, list[str]]:
    return {name: list(pages) for name, pages in _DOCUMENTS.items()}
