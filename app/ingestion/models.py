from dataclasses import dataclass, field


@dataclass
class DocumentChunk:
    chunk_id: str
    document_id: str
    source: str

    company: str | None
    year: int | None
    document_type: str

    page_number: int

    content: str

    content_type: str = "text"

    section: str | None = None
    subsection: str | None = None

    metadata: dict = field(default_factory=dict)