from pathlib import Path

from app.ingestion.chunker import create_chunks
from app.ingestion.pipeline import ingest_pdf


BASE_DIR = Path(__file__).resolve().parents[1]

PDF_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "nvidia"
    / "nvidia_2025_annual_report.pdf"
)


records = ingest_pdf(
    PDF_PATH,
    document_id="nvidia_2025_annual_report",
)


chunks = create_chunks(records)


text_chunks = [
    chunk
    for chunk in chunks
    if chunk.content_type == "text"
]

table_chunks = [
    chunk
    for chunk in chunks
    if chunk.content_type == "table"
]


print(f"Records: {len(records)}")
print(f"Text chunks: {len(text_chunks)}")
print(f"Table chunks: {len(table_chunks)}")
print(f"Total chunks: {len(chunks)}")


print("\n" + "=" * 80)
print("FIRST TEXT CHUNK")
print("=" * 80)

if text_chunks:

    chunk = text_chunks[0]

    print(f"Chunk ID: {chunk.chunk_id}")
    print(f"Page: {chunk.page_number}")
    print(f"Content type: {chunk.content_type}")
    print(f"Company: {chunk.company}")
    print(f"Year: {chunk.year}")
    print(f"Section: {chunk.section}")
    print(f"Subsection: {chunk.subsection}")

    print("\nContent:")
    print(chunk.content[:1000])


print("\n" + "=" * 80)
print("FIRST TABLE CHUNK")
print("=" * 80)

if table_chunks:

    chunk = table_chunks[0]

    print(f"Chunk ID: {chunk.chunk_id}")
    print(f"Page: {chunk.page_number}")
    print(f"Content type: {chunk.content_type}")
    print(f"Company: {chunk.company}")
    print(f"Year: {chunk.year}")
    print(f"Section: {chunk.section}")
    print(f"Subsection: {chunk.subsection}")

    print("\nTable:")
    print(chunk.content[:2000])

    print("\n" + "=" * 80)
    print("SECTION SUMMARY")
    print("=" * 80)

    sections = {}

    for chunk in chunks:

        section = chunk.section or "None"

        if section not in sections:
            sections[section] = 0

        sections[section] += 1


    for section, count in sections.items():

        print(f"{count:3} chunks | {section}")


    print("\n" + "=" * 80)
    print("SUBSECTION SUMMARY")
    print("=" * 80)

    subsections = {}

    for chunk in chunks:

        subsection = chunk.subsection or "None"

        if subsection not in subsections:
            subsections[subsection] = 0

        subsections[subsection] += 1


    for subsection, count in subsections.items():

        print(f"{count:3} chunks | {subsection}")