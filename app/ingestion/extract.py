"""Text extraction for uploads: TXT/MD natively; PDF via pypdf, DOCX via
python-docx, XLSX via openpyxl when those light libraries are installed
(they are pinned in requirements.txt). Extraction failures raise
ValueError with a user-facing message; nothing is silently indexed."""
from __future__ import annotations

import io
import re

ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx", ".xlsx"}


def sanitize_filename(name: str) -> str:
    name = (name or "upload").replace("\\", "/").split("/")[-1]
    name = re.sub(r"[^\w.\-؀-ۿ ]+", "_", name).strip()
    return name[:180] or "upload"


def extract_text(filename: str, data: bytes) -> str:
    lower = filename.lower()
    if lower.endswith((".txt", ".md")):
        return data.decode("utf-8", errors="strict")
    if lower.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ValueError("PDF extraction library (pypdf) is not installed") from exc
        reader = PdfReader(io.BytesIO(data))
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            pages.append(f"## صفحه {i}\n\n{page.extract_text() or ''}")
        text = "\n\n".join(pages).strip()
        if not text:
            raise ValueError("no extractable text in PDF (scanned PDFs need OCR, out of scope)")
        return text
    if lower.endswith(".docx"):
        try:
            import docx
        except ImportError as exc:
            raise ValueError("DOCX extraction library (python-docx) is not installed") from exc
        document = docx.Document(io.BytesIO(data))
        lines = []
        for para in document.paragraphs:
            if para.style and para.style.name.startswith("Heading"):
                lines.append(f"## {para.text}")
            elif para.text.strip():
                lines.append(para.text)
        for table in document.tables:
            for row in table.rows:
                lines.append(" | ".join(cell.text for cell in row.cells))
        return "\n\n".join(lines)
    if lower.endswith(".xlsx"):
        try:
            import openpyxl
        except ImportError as exc:
            raise ValueError("XLSX extraction library (openpyxl) is not installed") from exc
        workbook = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        lines = []
        for sheet in workbook.worksheets:
            lines.append(f"## برگه {sheet.title}")
            for row in sheet.iter_rows(values_only=True):
                cells = [str(c) for c in row if c is not None]
                if cells:
                    lines.append(" | ".join(cells))
        return "\n\n".join(lines)
    raise ValueError(f"unsupported file type: {filename}")
