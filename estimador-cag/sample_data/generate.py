"""Generate sample attachments for manual testing in the Streamlit app.

Run from the project root: .venv/bin/python sample_data/generate.py
"""

import sys
import textwrap
from pathlib import Path

from docx import Document

sys.path.insert(0, str(Path(__file__).parent))
from transcript import CONVERSATION, HEADER, TITLE  # noqa: E402

OUT = Path(__file__).parent

REQUIREMENTS = [
    "Project: GymBook, a mobile app to book classes at a gym chain.",
    "Requirement: integrate with Salesforce CRM to sync members.",
    "Requirement: single sign-on (SSO) with the company identity provider.",
    "Requirement: payments with Stripe and push notifications with Firebase.",
    "Team: 4 people. Target launch in 4 months.",
]


LINES_PER_PAGE = 46


def build_pdf(lines: list[str]) -> bytes:
    """Minimal multi-page PDF with a text layer (one line per row, ASCII only)."""
    pages = [lines[i : i + LINES_PER_PAGE] for i in range(0, len(lines), LINES_PER_PAGE)] or [[]]
    n = len(pages)
    # Object ids: 1 catalog, 2 pages, 3 font, then (page, content) pairs.
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [" + b" ".join(b"%d 0 R" % (4 + 2 * i) for i in range(n)) + b"] /Count %d >>" % n,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, page_lines in enumerate(pages):
        ops = ["BT /F1 10 Tf 50 750 Td 15 TL"]
        for line in page_lines:
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ops.append(f"({escaped}) Tj T*")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1")
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents %d 0 R "
            b"/Resources << /Font << /F1 3 0 R >> >> >>" % (5 + 2 * i)
        )
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objects) + 1, xref)
    return out


def main() -> None:
    (OUT / "requirements.pdf").write_bytes(build_pdf(REQUIREMENTS))

    doc = Document()
    doc.add_heading("GymBook - extra requirements", level=1)
    for line in REQUIREMENTS[1:]:
        doc.add_paragraph(line)
    doc.save(str(OUT / "requirements.docx"))

    # Long multi-speaker meeting transcript (several PDF pages / DOCX paragraphs).
    pdf_lines = [TITLE, "", *HEADER, ""]
    for speaker, text in CONVERSATION:
        wrapped = textwrap.wrap(f"{speaker}: {text}", width=100, subsequent_indent="    ")
        pdf_lines.extend(wrapped + [""])
    (OUT / "meeting_transcript.pdf").write_bytes(build_pdf(pdf_lines))

    doc = Document()
    doc.add_heading(TITLE, level=1)
    for line in HEADER:
        doc.add_paragraph(line)
    for speaker, text in CONVERSATION:
        paragraph = doc.add_paragraph()
        paragraph.add_run(f"{speaker}: ").bold = True
        paragraph.add_run(text)
    doc.save(str(OUT / "meeting_transcript.docx"))

    (OUT / "unsupported.txt").write_text("Plain text files are not accepted by the app.\n")
    print("Generated files in", OUT)


if __name__ == "__main__":
    main()
