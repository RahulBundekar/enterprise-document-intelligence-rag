import json
from pathlib import Path

from app.ingestion.pipeline import ingest_pdf


BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = BASE_DIR / "data" / "raw"

PROCESSED_DIR = BASE_DIR / "data" / "processed"


def save_jsonl(
    records: list[dict],
    output_path: Path,
) -> None:

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )


def main() -> None:

    pdf_files = list(
        RAW_DIR.glob("**/*.pdf")
    )

    print(
        f"Found {len(pdf_files)} PDF files."
    )

    for pdf_path in pdf_files:

        document_id = pdf_path.stem

        print(
            f"\nProcessing: {pdf_path.name}"
        )

        records = ingest_pdf(
            pdf_path,
            document_id,
        )

        output_path = (
            PROCESSED_DIR
            / f"{document_id}.jsonl"
        )

        save_jsonl(
            records,
            output_path,
        )

        print(
            f"Saved {len(records)} pages "
            f"to {output_path}"
        )


if __name__ == "__main__":
    main()