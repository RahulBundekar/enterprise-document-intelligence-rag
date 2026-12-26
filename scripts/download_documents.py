from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"

DOCUMENTS = [
    {
        "company" : "nvidia",
        "year" : 2025,
        "filename" : "nvidia_2025_annual_report.pdf",
        "url": (
            "https://s201.q4cdn.com/141608511/files/"
            "doc_financials/2025/annual/"
            "NVIDIA-2025-Annual-Report.pdf"
        ),
    },
]

def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)

    print(f"Downloading: {destination.name}")

    response = requests.get(
        url,
        timeout=60,
        headers={
            "User-Agent": (
                "EnterpriseDocumentIntelligence/"
                "1.0 research@example.com"
            )
        },
    )

    response.raise_for_status()

    destination.write_bytes(response.content)

    print(
        f"Downloaded {destination.name} "
        f"({len(response.content) / 1024 / 1024:.2f} MB)"
    )

def main() -> None:
    for document in DOCUMENTS:
        company_dir = RAW_DIR / document["company"]

        destination = company_dir / document["filename"]

        if destination.exists():
            print(f"Already exists: {destination}")
            continue

        download_file(
            document["url"],
            destination,
        )

if __name__ == "__main__":
    main()