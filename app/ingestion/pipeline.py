from pathlib import Path

from app.ingestion.metadata import build_document_metadata
from app.ingestion.pdf_loader import load_pdf
from app.ingestion.section_detector import detect_headings


def ingest_pdf(
    pdf_path: Path,
    document_id: str,
) -> list[dict]:

    metadata = build_document_metadata(
        pdf_path,
        document_id,
    )

    pages = load_pdf(
        pdf_path,
        document_id,
    )

    records = []

    current_section = None

    for page in pages:

        detected_section, detected_subsection = (
            detect_headings(page.text)
        )

        # A primary section persists until
        # another primary section is encountered.
        if detected_section:
            current_section = detected_section

        # Text record
        if page.text:

            records.append(
                {
                    **metadata,
                    "page_number": page.page_number,
                    "content": page.text,
                    "content_type": "text",
                    "section": current_section,
                    "subsection": detected_subsection,
                }
            )

        # Table records
        for table_index, table in enumerate(
            page.tables
        ):

            records.append(
                {
                    **metadata,
                    "page_number": page.page_number,
                    "content": table,
                    "content_type": "table",
                    "table_index": table_index,
                    "section": current_section,
                    "subsection": detected_subsection,
                }
            )

    return records