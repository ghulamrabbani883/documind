
import io
import logging
from pathlib import Path

from docx import Document as DocxDocument
from langchain_core.documents import Document
from pypdf import PdfReader

logger = logging.getLogger(__name__)


def load_pdf(
    content: bytes,
    filename: str,
    document_id: str,
) -> list[Document]:
    """
    Extract text from a PDF.

    Each PDF page becomes a separate LangChain Document
    to preserve page-level citation metadata.
    """
    reader = PdfReader(io.BytesIO(content))

    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs are not supported.")

    documents: list[Document] = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if not text.strip():
            continue

        documents.append(
            Document(
                page_content=text.strip(),
                metadata={
                    "source": filename,
                    "document_id": document_id,
                    "file_type": "pdf",
                    "page": page_number,
                },
            )
        )

    if not documents:
        raise ValueError(
            "No extractable text found in the PDF. "
            "It may be an image-only or scanned document."
        )

    logger.info(
        "Extracted %d pages from PDF: %s",
        len(documents),
        filename,
    )

    return documents


def load_docx(
    content: bytes,
    filename: str,
    document_id: str,
) -> list[Document]:
    """Extract paragraphs and tables from a DOCX document."""
    doc = DocxDocument(io.BytesIO(content))

    text_parts: list[str] = []

    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()

        if text:
            text_parts.append(text)

    # Extract table contents as well.
    for table in doc.tables:
        for row in table.rows:
            cells = [
                cell.text.strip()
                for cell in row.cells
                if cell.text.strip()
            ]

            if cells:
                text_parts.append(" | ".join(cells))

    extracted_text = "\n\n".join(text_parts).strip()

    if not extracted_text:
        raise ValueError("No extractable text found in the DOCX document.")

    logger.info("Extracted DOCX document: %s", filename)

    return [
        Document(
            page_content=extracted_text,
            metadata={
                "source": filename,
                "document_id": document_id,
                "file_type": "docx",
            },
        )
    ]


def load_txt(
    content: bytes,
    filename: str,
    document_id: str,
) -> list[Document]:
    """Extract text from a TXT document."""
    try:
        extracted_text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            extracted_text = content.decode("cp1252")
        except UnicodeDecodeError as exc:
            raise ValueError(
                "Unable to decode TXT file. "
                "Please upload a UTF-8 or Windows-1252 encoded file."
            ) from exc

    extracted_text = extracted_text.strip()

    if not extracted_text:
        raise ValueError("No text found in the TXT document.")

    logger.info("Extracted TXT document: %s", filename)

    return [
        Document(
            page_content=extracted_text,
            metadata={
                "source": filename,
                "document_id": document_id,
                "file_type": "txt",
            },
        )
    ]


def load_document(
    content: bytes,
    filename: str,
    document_id: str,
) -> list[Document]:
    """
    Select the appropriate document loader based on file extension.

    Returns a list of LangChain Document objects.
    """
    extension = Path(filename).suffix.lower()

    loaders = {
        ".pdf": load_pdf,
        ".docx": load_docx,
        ".txt": load_txt,
    }

    loader = loaders.get(extension)

    if loader is None:
        raise ValueError(f"Unsupported document format: {extension}")

    logger.info("Loading document: %s", filename)

    return loader(content, filename, document_id)
