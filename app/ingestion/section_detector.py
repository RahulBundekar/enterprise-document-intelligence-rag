import re


PRIMARY_ITEM_PATTERN = re.compile(
    r"^ITEM\s+\d+[A-Z]?(\.\s*.*)?$",
    flags=re.IGNORECASE,
)

PRIMARY_PART_PATTERN = re.compile(
    r"^PART\s+[IVX]+$",
    flags=re.IGNORECASE,
)


SECONDARY_HEADINGS = {
    "BUSINESS",
    "BUSINESS OVERVIEW",
    "RISK FACTORS",
    "PROPERTIES",
    "LEGAL PROCEEDINGS",
    "EXECUTIVE COMPENSATION",
    "FINANCIAL STATEMENTS",
    "SUPPLEMENTARY DATA",
    "OTHER INFORMATION",
    "FORM 10-K SUMMARY",
    "CONSOLIDATED STATEMENTS OF INCOME",
    "CONSOLIDATED STATEMENTS OF COMPREHENSIVE INCOME",
    "CONSOLIDATED STATEMENTS OF SHAREHOLDERS' EQUITY",
    "CONSOLIDATED STATEMENTS OF CASH FLOWS",
    "NOTES TO THE CONSOLIDATED FINANCIAL STATEMENTS",
}


def detect_headings(
    text: str,
) -> tuple[str | None, str | None]:
    """
    Detect primary and secondary headings from a page.

    Returns:
        primary_section, subsection
    """

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    primary_section = None
    subsection = None

    for line in lines:

        # -----------------------------------------------------
        # Primary SEC section
        # -----------------------------------------------------

        if PRIMARY_PART_PATTERN.match(line):
            primary_section = line
            continue

        if PRIMARY_ITEM_PATTERN.match(line):
            primary_section = line
            continue

        # -----------------------------------------------------
        # Secondary heading
        # -----------------------------------------------------

        if line.upper() in SECONDARY_HEADINGS:
            subsection = line

    return primary_section, subsection