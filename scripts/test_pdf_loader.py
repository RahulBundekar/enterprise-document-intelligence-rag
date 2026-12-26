from pathlib import Path

from app.ingestion.pdf_loader import load_pdf


BASE_DIR = Path(__file__).resolve().parents[1]

PDF_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "nvidia"
    / "nvidia_2025_annual_report.pdf"
)


documents = load_pdf(
    PDF_PATH,
    document_id="nvidia_2025_annual_report",
)


print(f"Pages extracted: {len(documents)}")


for document in documents[:3]:

    print("\n" + "=" * 80)

    print(f"Document ID: {document.document_id}")
    print(f"Source: {document.source}")
    print(f"Page: {document.page_number}")

    print(f"\nTables found: {len(document.tables)}")

    print("\nText preview:")
    print(document.text[:500])


# Find page 66
page_66 = next(
    (
        document
        for document in documents
        if document.page_number == 66
    ),
    None,
)


if page_66:

    print("\n" + "=" * 80)
    print("PAGE 66 TABLE EXTRACTION")
    print("=" * 80)

    print(f"Tables found: {len(page_66.tables)}")

    for table_number, table in enumerate(
        page_66.tables,
        start=1,
    ):

        print(
            f"\n--- TABLE {table_number} ---"
        )

        for row in table[:10]:
            print(row)