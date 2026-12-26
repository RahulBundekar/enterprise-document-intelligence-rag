from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass
class PageDocument:
    document_id: str
    source: str
    page_number: int
    text: str
    tables: list[list[list[str]]]


def load_pdf(
    pdf_path: Path,
    document_id: str,
) -> list[PageDocument]:

    documents = []

    pdf = pymupdf.open(pdf_path)

    try:
        for page_index, page in enumerate(pdf):

            text = page.get_text("text").strip()

            tables = []

            try:
                table_finder = page.find_tables()

                for table in table_finder.tables:

                    table_data = table.extract()

                    if not table_data:
                        continue

                    # Remove completely empty rows.
                    non_empty_rows = [
                        row
                        for row in table_data
                        if any(
                            cell is not None
                            and str(cell).strip()
                            for cell in row
                        )
                    ]

                    if len(non_empty_rows) < 2:
                        continue


                    # Count how many cells contain actual content
                    # in each row.
                    meaningful_cell_counts = []

                    for row in non_empty_rows:

                        count = sum(
                            1
                            for cell in row
                            if cell is not None
                            and str(cell).strip()
                        )

                        meaningful_cell_counts.append(count)


                    # A real table should normally have multiple
                    # meaningful cells across multiple rows.
                    rows_with_multiple_cells = sum(
                        count >= 2
                        for count in meaningful_cell_counts
                    )


                    if rows_with_multiple_cells < 2:
                        continue


                    tables.append(non_empty_rows)

            except Exception as exc:

                print(
                    f"Warning: table extraction failed "
                    f"on page {page_index + 1}: {exc}"
                )

            if not text and not tables:
                continue

            documents.append(
                PageDocument(
                    document_id=document_id,
                    source=pdf_path.name,
                    page_number=page_index + 1,
                    text=text,
                    tables=tables,
                )
            )

    finally:
        pdf.close()

    return documents