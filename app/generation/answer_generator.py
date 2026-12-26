import re
import httpx

from app.core.config import settings
from app.retrieval.search import DocumentRetriever


OLLAMA_URL = "http://localhost:11434/api/chat"


class AnswerGenerator:
    """Generate answers grounded in retrieved document passages."""

    def __init__(self, retriever=None):
        # Reuse an existing retriever when one is supplied.
        self.retriever = retriever or DocumentRetriever()

        if settings.llm_provider.lower() != "ollama":
            raise ValueError(
                "This implementation currently supports Ollama only."
            )

        if not settings.llm_model.strip():
            raise ValueError(
                "LLM_MODEL is empty. Set it in your .env file."
            )

        self.model = settings.llm_model

    def answer(
        self,
        question: str,
        limit: int = 5,
        document_id: str | None = None,
        passages: list[dict] | None = None,
    ) -> dict:
        """
        Generate an answer.

        If passages are supplied, reuse them instead of retrieving again.
        This is useful for evaluation pipelines.
        """

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        # Retrieve only if evidence was not supplied by the caller.
        if passages is None:
            passages = self.retriever.retrieve(
                query=question.strip(),
                limit=limit,
                document_id=document_id,
            )

        if not passages:
            return {
                "question": question,
                "answer": (
                    "The indexed documents do not contain sufficient "
                    "information to answer this question."
                ),
                "sources": [],
                "model": self.model,
            }

        # Build numbered evidence context.
        context_parts = []

        for index, passage in enumerate(passages, start=1):
            context_parts.append(
                f"[{index}]\n"
                f"Source: {passage.get('source')}\n"
                f"Page: {passage.get('page_number')}\n"
                f"Section: {passage.get('section') or 'Unknown'}\n"
                f"Content:\n{passage.get('content', '')}"
            )

        context = "\n\n".join(context_parts)

        system_prompt = """
You are an enterprise document intelligence assistant.

Answer the user's question using ONLY the retrieved passages.

STRICT EVIDENCE RULES:

1. Every factual statement must be directly supported by evidence.
2. Do not use external knowledge.
3. Do not invent financial figures, percentages, dates or names.
4. Every factual statement must have a relevant citation.
5. Use only citation labels supplied in the context.
6. A citation must directly support the statement it follows.
7. Do not cite passages merely because they mention the same company.
8. Do not infer missing information.
9. Include all relevant numerical figures and their units.
10. Check every arithmetic calculation before presenting it.
11. Do not include an arithmetic calculation unless the evidence
    supports its inputs and the calculation is correct.
12. If the evidence is insufficient, respond exactly:
    "The indexed documents do not contain sufficient information
    to answer this question."
13. Keep answers concise.
14. Do not invent sources or citation numbers.

When reporting financial amounts, preserve the units used
in the source document.

CITATION FORMAT:
- Cite evidence using exactly [1], [2], etc.
- Every factual paragraph must have a citation.
- Use only the numbered passages supplied.
- Do not combine multiple citation numbers inside one bracket.
"""

        user_prompt = f"""
Question:
{question}

Retrieved document passages:
{context}

Write a concise, grounded answer with inline citations.
Check all numerical statements and calculations.
"""

        try:
            response = httpx.post(
                OLLAMA_URL,
                json={
                    "model": self.model,
                    "stream": False,
                    "keep_alive": "30m",
                    "messages": [
                        {
                            "role": "system",
                            "content": system_prompt,
                        },
                        {
                            "role": "user",
                            "content": user_prompt,
                        },
                    ],
                    "options": {
                        "temperature": 0,
                    },
                },
                timeout=httpx.Timeout(
                    connect=10.0,
                    read=600.0,
                    write=30.0,
                    pool=30.0,
                ),
            )

            response.raise_for_status()
            result = response.json()

        except httpx.ConnectError as exc:
            raise RuntimeError(
                f"Cannot connect to Ollama at {OLLAMA_URL}. "
                "Make sure Ollama is running."
            ) from exc

        except httpx.TimeoutException as exc:
            raise RuntimeError(
                "Ollama answer generation timed out."
            ) from exc

        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Ollama returned HTTP {exc.response.status_code}: "
                f"{exc.response.text}"
            ) from exc

        generated_answer = (
            result.get("message", {}).get("content", "").strip()
        )

        if not generated_answer:
            raise RuntimeError("Ollama returned an empty answer.")


        # Extract citations, including common citation formats.
        citation_pattern = re.compile(
            r"\[\s*(?:source\s*)?(\d+(?:\s*[,;]\s*\d+)*)\s*\]"
            r"|【\s*(\d+(?:\s*[,;]\s*\d+)*)\s*】",
            re.IGNORECASE,
        )

        all_citation_numbers = set()

        for match in citation_pattern.finditer(generated_answer):
            group = match.group(1) or match.group(2)

            for number in re.split(r"[,;]", group):
                all_citation_numbers.add(int(number.strip()))

        valid_numbers = set(range(1, len(passages) + 1))

        citation_numbers = all_citation_numbers & valid_numbers
        invalid_citations = all_citation_numbers - valid_numbers

        # Detect genuine abstentions separately from missing citations.
        abstention_phrases = [
            "do not contain sufficient information",
            "not enough information",
            "cannot determine",
            "insufficient evidence",
            "cannot answer",
            "could not find relevant evidence",
            "could not be verified",
            "cannot provide a reliable answer",
        ]

        is_abstention = any(
            phrase in generated_answer.lower()
            for phrase in abstention_phrases
        )

        citation_warning = None

        if invalid_citations and citation_numbers:
            citation_status = "partial"
            citation_warning = (
                "Some citation references are invalid: "
                + ", ".join(map(str, sorted(invalid_citations)))
            )

        elif invalid_citations:
            citation_status = "invalid"
            citation_warning = (
                "The answer contains invalid citation references: "
                + ", ".join(map(str, sorted(invalid_citations)))
            )

        elif citation_numbers:
            citation_status = "valid"

        elif is_abstention:
            citation_status = "not_applicable"

        else:
            citation_status = "missing"
            citation_warning = (
                "The model returned an answer without inline citations. "
                "The answer is unverified and should not be treated "
                "as a fully grounded response."
            )

        # Keep only sources explicitly cited with valid passage numbers.
        sources = [
            {
                "citation": f"[{index}]",
                "source": passage.get("source"),
                "page_number": passage.get("page_number"),
                "section": passage.get("section"),
                "content_type": passage.get("content_type"),
                "evidence": passage.get("content", "")[:500],
            }
            for index, passage in enumerate(passages, start=1)
            if index in citation_numbers
        ]


        return {
            "question": question,
            "answer": generated_answer,
            "sources": sources,
            "model": self.model,
            "citation_status": citation_status,
            "citation_warning": citation_warning,
        }