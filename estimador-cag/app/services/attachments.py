"""Text extraction for uploaded attachments (PDF and Word documents)."""

from io import BytesIO

from docx import Document
from fastapi import UploadFile
from pypdf import PdfReader

PDF_TYPES = {"application/pdf"}
DOCX_TYPES = {"application/vnd.openxmlformats-officedocument.wordprocessingml.document"}
ALLOWED_EXTENSIONS = {".pdf", ".docx"}


class UnsupportedAttachmentError(ValueError):
    """Raised when an attachment is not a PDF or .docx file."""


def _kind(upload: UploadFile) -> str:
    name = (upload.filename or "").lower()
    if name.endswith(".pdf") or upload.content_type in PDF_TYPES:
        return "pdf"
    if name.endswith(".docx") or upload.content_type in DOCX_TYPES:
        return "docx"
    raise UnsupportedAttachmentError(
        f"Unsupported attachment '{upload.filename}': only PDF and .docx files are accepted."
    )


async def extract_text(upload: UploadFile) -> str:
    kind = _kind(upload)
    data = await upload.read()
    if kind == "pdf":
        reader = PdfReader(BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    document = Document(BytesIO(data))
    return "\n".join(p.text for p in document.paragraphs)


async def merge_transcription(transcription: str, uploads: list[UploadFile]) -> str:
    """Append the extracted text of each attachment to the transcription."""
    merged = transcription
    for upload in uploads:
        text = await extract_text(upload)
        merged += f'\n\n<attachment name="{upload.filename}">\n{text}\n</attachment>'
    return merged
