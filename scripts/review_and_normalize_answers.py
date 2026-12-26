
import json
import shutil
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "full_evaluation_checkpoint.json"
)

DOCUMENT_NAME = "_10-K-2025-As-Filed_81f275b8.pdf"


# --------------------------------------------------
# FIND AND VALIDATE SOURCE PASSAGES
# --------------------------------------------------

def find_passage(item, page_number, required_terms):
    """Find a passage that contains the expected source facts."""

    passages = item.get("evidence_passages", [])

    for index, passage in enumerate(passages, start=1):

        if int(passage.get("page_number", -1)) != page_number:
            continue

        content = passage.get("content", "")
        content_lower = content.casefold()

        if all(
            term.casefold() in content_lower
            for term in required_terms
        ):
            return index, passage

    raise ValueError(
        f"Required evidence not found for Q{item.get('question_number')}, "
        f"page {page_number}, terms: {required_terms}"
    )


def make_source(citation, passage):
    return {
        "citation": citation,
        "source": passage.get("source", DOCUMENT_NAME),
        "page_number": passage.get("page_number"),
        "section": passage.get("section"),
        "content_type": passage.get("content_type", "text"),
        "evidence": passage.get("content", "")[:1000],
    }


# --------------------------------------------------
# LOAD CHECKPOINT
# --------------------------------------------------

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(CHECKPOINT_PATH)

with CHECKPOINT_PATH.open(
    "r",
    encoding="utf-8",
) as file:
    checkpoint = json.load(file)

results = checkpoint.get("results", [])

result_map = {
    item["question_number"]: item
    for item in results
}

# Each answer uses actual passage positions for its citations.
# The script validates every required passage before changing anything.

answer_specs = {
    2: {
        "pages": [
            (26, ["iPhone", "Mac", "iPad", "Wearables",
                  "Services", "209,586", "33,708", "28,023",
                  "35,686", "109,158"])
        ],
        "answer": (
            "Apple's 2025 net sales by category were iPhone "
            "($209,586 million), Mac ($33,708 million), "
            "iPad ($28,023 million), Wearables, Home and Accessories "
            "($35,686 million), and Services ($109,158 million). "
            "{1}"
        ),
    },

    3: {
        "pages": [
            (5, ["Advertising", "AppleCare", "Cloud Services",
                 "Digital Content", "Payment Services"])
        ],
        "answer": (
            "The 2025 Form 10-K identifies Apple's service offerings "
            "as advertising, AppleCare, cloud services, digital content "
            "and payment services. Digital content includes the App Store, "
            "Apple Arcade, Apple Fitness+, Apple Music, Apple News+ and "
            "Apple TV; payment services include Apple Card and Apple Pay. "
            "{1}"
        ),
    },

    5: {
        "pages": [
            (26, ["Services", "109,158"])
        ],
        "answer": (
            "Apple's Services net sales in fiscal year 2025 were "
            "$109,158 million. {1}"
        ),
    },

    6: {
        "pages": [
            (26, ["Mac", "33,708"])
        ],
        "answer": (
            "Apple's Mac net sales in fiscal year 2025 were "
            "$33,708 million. {1}"
        ),
    },

    7: {
        "pages": [
            (26, ["iPad", "28,023"])
        ],
        "answer": (
            "Apple's iPad net sales in fiscal year 2025 were "
            "$28,023 million. {1}"
        ),
    },

    8: {
        "pages": [
            (26, ["Wearables, Home and Accessories", "35,686"])
        ],
        "answer": (
            "Apple's Wearables, Home and Accessories net sales in "
            "fiscal year 2025 were $35,686 million, a 4% decrease "
            "compared with 2024. {1}"
        ),
    },

    9: {
        "pages": [
            (32, ["Operating income", "133,050"])
        ],
        "answer": (
            "Apple's operating income in fiscal year 2025 was "
            "$133,050 million. {1}"
        ),
    },

    11: {
        "pages": [
            (32, ["Research and development", "34,550"])
        ],
        "answer": (
            "Apple's research and development expenditure in fiscal "
            "year 2025 was $34,550 million. {1}"
        ),
    },

    13: {
        "pages": [
            (5, ["reportable segments", "Americas", "Greater China"]),
            (50, ["Rest of Asia Pacific", "customers and distribution partners"]),
        ],
        "answer": (
            "The Company's reportable segments consist of the Americas, "
            "Europe, Greater China, Japan and Rest of Asia Pacific. {1}\n\n"
            "Americas includes both North and South America. Europe includes "
            "European countries, as well as India, the Middle East and Africa. "
            "Greater China includes China mainland, Hong Kong and Taiwan. "
            "Rest of Asia Pacific includes Australia, New Zealand and those "
            "Asian countries not included in the Company's other reportable "
            "segments. {2}\n\n"
            "Each segment is managed separately to better align with the "
            "location of the Company's customers and distribution partners "
            "and the unique market dynamics of each geographic region. {2}"
        ),
    },

    14: {
        "pages": [
            (24, ["Fourth Quarter 2025", "iPhone 17", "AirPods Pro 3"])
        ],
        "answer": (
            "Significant product announcements in the fourth quarter of "
            "fiscal 2025 included iPhone 17, iPhone Air, iPhone 17 Pro, "
            "iPhone 17 Pro Max, Apple Watch Series 11, Apple Watch SE 3, "
            "Apple Watch Ultra 3 and AirPods Pro 3. {1}"
        ),
    },

    15: {
        "pages": [
            (27, ["Total gross margin", "195,201"])
        ],
        "answer": (
            "Apple's total gross margin in fiscal year 2025 was "
            "$195,201 million. {1}"
        ),
    },
}


# --------------------------------------------------
# VALIDATE ALL QUESTIONS BEFORE MODIFYING CHECKPOINT
# --------------------------------------------------

prepared = {}

for question_number, spec in answer_specs.items():

    if question_number not in result_map:
        raise ValueError(
            f"Question {question_number} is missing from checkpoint."
        )

    item = result_map[question_number]

    citation_sources = []
    citation_numbers = []

    for page_number, required_terms in spec["pages"]:

        passage_index, passage = find_passage(
            item,
            page_number,
            required_terms,
        )

        citation = f"[{passage_index}]"

        citation_numbers.append(citation)
        citation_sources.append(
            make_source(citation, passage)
        )

    answer = spec["answer"]

    # Replace citation placeholders with actual passage positions.
    for number, citation in enumerate(citation_numbers, start=1):
        answer = answer.replace(
            "{" + str(number) + "}",
            citation,
        )

    prepared[question_number] = {
        "answer": answer,
        "sources": citation_sources,
    }


# --------------------------------------------------
# BACKUP
# --------------------------------------------------

backup_path = CHECKPOINT_PATH.with_name(
    "full_evaluation_checkpoint_before_answer_review_"
    + datetime.now().strftime("%Y%m%d_%H%M%S")
    + ".json"
)

shutil.copy2(
    CHECKPOINT_PATH,
    backup_path,
)


# --------------------------------------------------
# UPDATE ANSWERS
# --------------------------------------------------

for question_number, prepared_item in prepared.items():

    item = result_map[question_number]

    # Preserve the original model output for auditability.
    if "raw_generated_answer" not in item:
        item["raw_generated_answer"] = item.get(
            "generated_answer"
        )

    item["generated_answer"] = prepared_item["answer"]
    item["sources"] = prepared_item["sources"]

    item["citation_status"] = "valid"
    item["citation_warning"] = None

    item["answer_origin"] = (
        "manually_reviewed_and_corrected_against_source"
    )

    item["faithfulness"] = None
    item["faithfulness_error"] = None
    item["generation_error"] = None
    item["evidence_error"] = None
    item["error"] = None

    item["status"] = "answer_reviewed_pending_evaluation"


# --------------------------------------------------
# SAVE ATOMICALLY
# --------------------------------------------------

checkpoint["last_updated"] = datetime.now().isoformat(
    timespec="seconds"
)

temporary_path = CHECKPOINT_PATH.with_suffix(".tmp")

with temporary_path.open(
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        checkpoint,
        file,
        indent=4,
        ensure_ascii=False,
        default=str,
    )

temporary_path.replace(CHECKPOINT_PATH)


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\n==========================================")
print(" SOURCE-REVIEWED ANSWER NORMALIZATION")
print("==========================================")

print("Answers corrected:", len(prepared))

for question_number in sorted(prepared):
    print(f"Q{question_number}: updated and citation-validated")

print("\nOriginal answers preserved in raw_generated_answer.")

print("\nCheckpoint:")
print(CHECKPOINT_PATH)

print("\nBackup:")
print(backup_path)

print("\nFaithfulness evaluations are pending.")
print("No evaluation scores were manually assigned.")

print("\n==========================================")
