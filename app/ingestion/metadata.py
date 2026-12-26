from pathlib import Path


def build_document_metadata(
    pdf_path: Path,
    document_id: str,
) -> dict:

    parts = pdf_path.stem.split("_")

    company = parts[0]

    year = None

    for part in parts:

        if part.isdigit() and len(part) == 4:
            year = int(part)
            break

    return {
        "document_id": document_id,
        "source": pdf_path.name,
        "company": company,
        "year": year,
        "document_type": "annual_report",
    }