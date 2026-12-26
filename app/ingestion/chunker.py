from app.ingestion.models import DocumentChunk


def estimate_tokens(text: str) -> int:
    """
    Rough token estimate.

    This is not a real tokenizer.
    For our first version, approximately 1 token ~= 4 characters.
    """
    return max(1, len(text) // 4)


def split_text(
    text: str,
    max_chars: int = 4000,
    overlap_chars: int = 500,
) -> list[str]:

    if overlap_chars >= max_chars:
        raise ValueError(
            "overlap_chars must be smaller than max_chars"
        )

    paragraphs = [
        paragraph.strip()
        for paragraph in text.split("\n\n")
        if paragraph.strip()
    ]

    chunks = []
    current = ""

    for paragraph in paragraphs:

        if len(current) + len(paragraph) + 2 <= max_chars:

            if current:
                current += "\n\n"

            current += paragraph

        else:

            if current:
                chunks.append(current)

            if len(paragraph) > max_chars:

                start = 0

                while start < len(paragraph):

                    end = start + max_chars

                    chunk = paragraph[start:end].strip()

                    if chunk:
                        chunks.append(chunk)

                    start = end - overlap_chars

                current = ""

            else:
                current = paragraph

    if current:
        chunks.append(current)

    return chunks


def table_to_text(table: list[list[str]]) -> str:
    """
    Convert an extracted table into searchable text.

    Example:

    Revenue | 130,497 | 60,922
    Cost of revenue | 16,621 | 11,000
    """

    rows = []

    for row in table:

        cells = []

        for cell in row:

            if cell is None:
                cell = ""

            cells.append(str(cell).strip())

        rows.append(" | ".join(cells))

    return "\n".join(rows)


def create_chunks(
    records: list[dict],
    max_chars: int = 4000,
    overlap_chars: int = 500,
) -> list[DocumentChunk]:

    chunks = []

    for record in records:

        content_type = record["content_type"]

        # -------------------------
        # TEXT
        # -------------------------

        if content_type == "text":

            text = record["content"].strip()

            if not text:
                continue

            text_chunks = split_text(
                text,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
            )

            for chunk_index, content in enumerate(
                text_chunks
            ):

                chunk_id = (
                    f"{record['document_id']}"
                    f"_page_{record['page_number']}"
                    f"_text_{chunk_index}"
                )

                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        document_id=record["document_id"],
                        source=record["source"],
                        company=record.get("company"),
                        year=record.get("year"),
                        document_type=record.get(
                            "document_type",
                            "unknown",
                        ),
                        page_number=record["page_number"],
                        content=content,
                        content_type="text",
                        section=record.get("section"),
                        subsection=record.get("subsection"),
                    )
                )

        # -------------------------
        # TABLE
        # -------------------------

        elif content_type == "table":

            table_text = table_to_text(
                record["content"]
            )

            if not table_text.strip():
                continue

            table_index = record.get(
                "table_index",
                0,
            )

            chunk_id = (
                f"{record['document_id']}"
                f"_page_{record['page_number']}"
                f"_table_{table_index}"
            )

            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=record["document_id"],
                    source=record["source"],
                    company=record.get("company"),
                    year=record.get("year"),
                    document_type=record.get(
                        "document_type",
                        "unknown",
                    ),
                    page_number=record["page_number"],
                    content=table_text,
                    content_type="table",
                    section=record.get("section"),
                    subsection=record.get("subsection"),
                    metadata={
                        "table_index": table_index,
                    },
                )
            )

    return chunks