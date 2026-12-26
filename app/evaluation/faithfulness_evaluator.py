import re
import json
import requests

from app.core.config import settings


class FaithfulnessEvaluator:
    """
    Evaluates factual claims against retrieved document passages.

    Verdicts:
        supported
        unsupported
        insufficient_evidence

    An abstention is handled separately and is not scored.
    """

    ABSTENTION_PHRASES = [
        "do not contain sufficient information",
        "not enough information",
        "cannot determine",
        "insufficient evidence",
        "cannot answer",
        "could not find relevant evidence",
        "could not be verified",
        "cannot provide a reliable answer",
    ]

    def __init__(self):
        self.model = settings.evaluator_model or settings.llm_model
        self.ollama_url = "http://localhost:11434/api/chat"

        if settings.llm_provider.lower() != "ollama":
            raise ValueError(
                "FaithfulnessEvaluator currently supports Ollama only."
            )

        if not self.model:
            raise ValueError(
                "LLM_MODEL is missing from your .env file."
            )

    @staticmethod
    def _extract_financial_amounts(text: str) -> set[str]:
        pattern = (
            r"(?:[$₹€£]\s*)\d[\d,]*(?:\.\d+)?"
            r"|\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b"
        )

        matches = re.findall(pattern, text)

        return {
            re.sub(r"[^\d.]", "", value)
            for value in matches
        }

    @staticmethod
    def _normalize_for_matching(text: str) -> str:
        """Normalize text for case-insensitive exact phrase matching."""

        return re.sub(
            r"[^a-z0-9]",
            "",
            text.casefold(),
        )

    def _is_abstention(self, answer: str) -> bool:
        answer_lower = answer.lower()

        return any(
            phrase in answer_lower
            for phrase in self.ABSTENTION_PHRASES
        )

    def _extract_claims(self, answer: str) -> list[str]:
        """Extract factual statements and combine related list items."""

        # Remove the References section.
        answer = re.split(
            r"(?im)^\s*references\s*:\s*$",
            answer,
            maxsplit=1,
        )[0]

        # Remove citation markers.
        answer = re.sub(
            r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]",
            "",
            answer,
        )

        lines = answer.splitlines()

        claims = []
        normal_lines = []
        list_items = []

        def add_normal_claims(text):
            """Split ordinary prose into factual sentences."""

            sentences = re.split(
                r"(?<=[.!?])\s+",
                text.strip(),
            )

            for sentence in sentences:
                sentence = " ".join(sentence.split())

                if (
                    sentence
                    and re.search(r"[A-Za-z]", sentence)
                ):
                    claims.append(sentence)

        def clean_list_item(item):
            """Remove irrelevant page-reference annotations."""

            item = re.sub(
                r"\s*\((?=[^)]*\b(section|item|page)\b)[^)]*\)",
                "",
                item,
                flags=re.IGNORECASE,
            )

            return " ".join(item.split()).strip(" ,;")

        def flush_normal_lines():
            if normal_lines:
                text = " ".join(normal_lines).strip()
                add_normal_claims(text)
                normal_lines.clear()

        def flush_list():
            if not list_items:
                return

            prefix = " ".join(normal_lines).strip()

            if prefix.endswith(":"):
                prefix = prefix[:-1].strip()
                normal_lines.clear()
            else:
                prefix = ""
                flush_normal_lines()

            cleaned_items = [
                clean_list_item(item)
                for item in list_items
            ]

            cleaned_items = [
                item for item in cleaned_items if item
            ]

            if cleaned_items:
                for item in cleaned_items:

                    individual_claim = item.strip()

                    if not individual_claim.endswith((".", "!", "?")):
                        individual_claim += "."

                    claims.append(individual_claim)

            list_items.clear()

        for line in lines:

            line = line.strip()

            if not line:
                if list_items:
                    flush_list()
                continue

            match = re.match(
                r"^(?:\d+[.)]\s+|[-*•+]\s+)(.+)$",
                line,
            )

            if match:
                list_items.append(match.group(1).strip())

            else:
                if list_items:
                    flush_list()

                normal_lines.append(line)

        # Flush remaining content.
        if list_items:
            flush_list()

        flush_normal_lines()

        # Remove duplicates while preserving order.
        unique_claims = []
        seen = set()

        for claim in claims:
            normalized = claim.casefold()

            if normalized not in seen:
                seen.add(normalized)
                unique_claims.append(claim)

        return unique_claims

    def _build_evidence(self, passages: list[dict]) -> str:
        evidence_parts = []

        for index, passage in enumerate(passages, start=1):
            evidence_index = passage.get("_evidence_index", index)
            content = passage.get("content", "")

            # Limit each passage to control prompt size.
            content = content[:1000]

            evidence_parts.append(
                f"""
    [{evidence_index}]
    Page: {passage.get('page_number', 'Unknown')}
    Section: {passage.get('section', 'Unknown')}
    Content:
    {content}
    """
            )

        return "\n".join(evidence_parts)
    def _empty_report(
        self,
        question: str,
        status: str,
    ) -> dict:
        return {
            "question": question,
            "status": status,
            "total_claims": 0,
            "supported_claims": 0,
            "unsupported_claims": 0,
            "insufficient_evidence_claims": 0,
            "faithfulness_score": None,
            "claims": [],
        }

    def evaluate(
        self,
        question: str,
        generated_answer: str,
        passages: list[dict],
    ) -> dict:

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not generated_answer or not generated_answer.strip():
            raise ValueError("Generated answer cannot be empty.")

        # An abstention is not a factual claim.
        if self._is_abstention(generated_answer):
            report = self._empty_report(
                question=question,
                status="abstained",
            )
            report["abstention_message"] = generated_answer
            return report

        if not passages:
            return self._empty_report(
                question=question,
                status="no_evidence",
            )

        claims_to_evaluate = self._extract_claims(generated_answer)

        if not claims_to_evaluate:
            return self._empty_report(
                question=question,
                status="no_claims_detected",
            )

        # Prefer passages explicitly cited by the generated answer.
        # Only use the top two passages when no valid citations exist.

        citation_groups = re.findall(
            r"\[(\d+(?:\s*,\s*\d+)*)\]",
            generated_answer,
        )

        cited_indices = set()

        for group in citation_groups:
            for value in group.split(","):
                index = int(value.strip()) - 1

                if 0 <= index < len(passages):
                    cited_indices.add(index)

        # Always include the top two retrieved passages.
        # Also include every passage explicitly cited by the answer.

        selected_indices = (
            cited_indices
            | set(range(min(2, len(passages))))
        )

        selected_passages = []

        for index in sorted(selected_indices):
            passage = dict(passages[index])
            passage["_evidence_index"] = index + 1
            selected_passages.append(passage)

        evidence = self._build_evidence(selected_passages)

        available_evidence_indices = {
            index + 1 for index in selected_indices
        }

        system_prompt = """
You are a strict document-grounded faithfulness evaluator.

Evaluate each supplied claim using ONLY the numbered evidence.

For every input claim:
1. Return exactly one verdict.
2. Use supported only when the evidence directly supports it.
3. Use unsupported when evidence contradicts the claim or
   does not support it.
4. Use insufficient_evidence when evidence is ambiguous.
5. Return only evidence passage numbers that actually exist.
6. Return an empty evidence_indices array when no passage
   supports the claim.

IMPORTANT:
- Do not rewrite or combine claims.
- Do not create additional claims.
- Do not repeat the evidence as claims.
- Do not write explanations or reasons.
- Return one result per input claim in the same order.
- Output JSON only.
"""

        claims_text = "\n".join(
            f"{index}. {claim}"
            for index, claim in enumerate(
                claims_to_evaluate,
                start=1,
            )
        )


        user_prompt = f"""
QUESTION:
{question}

CLAIMS TO EVALUATE:
{claims_text}

RETRIEVED EVIDENCE:
{evidence}

Return exactly one compact verdict for each supplied claim.
Do not include any explanation.
"""

        # Allow only evidence indices actually supplied to Ollama.
        output_schema = {
            "type": "object",
            "properties": {
                "claims": {
                    "type": "array",
                    "minItems": len(claims_to_evaluate),
                    "maxItems": len(claims_to_evaluate),
                    "items": {
                        "type": "object",
                        "properties": {
                            "verdict": {
                                "type": "string",
                                "enum": [
                                    "supported",
                                    "unsupported",
                                    "insufficient_evidence",
                                ],
                            },
                            "evidence_index": {
                                "type": "integer",
                                "enum": sorted(
                                    {0, *available_evidence_indices}
                                ),
                            },
                        },
                        "required": [
                            "verdict",
                            "evidence_index",
                        ],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["claims"],
            "additionalProperties": False,
        }

        payload = {
            "model": self.model,
            "stream": False,
            "keep_alive": "30m",
            "format": output_schema,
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
                "num_ctx": 2048,
                "num_predict": 512,
            },
        }


        try:
            response = requests.post(
                self.ollama_url,
                json=payload,
                timeout=(10, 600),
            )

            response.raise_for_status()

            response_data = response.json()

            model_output = (
                response_data
                .get("message", {})
                .get("content", "")
            )

            if not model_output:
                raise RuntimeError(
                    f"Ollama returned empty content: {response_data}"
                )

            try:
                evaluation = json.loads(model_output)

            except json.JSONDecodeError as error:

                print("\nINVALID OLLAMA JSON RESPONSE")
                print("JSON parsing error:", error)
                print("Raw model output:")
                print(model_output)

                raise RuntimeError(
                    f"Ollama returned invalid or truncated JSON: {error}"
                ) from error

        except requests.exceptions.RequestException as error:
            raise RuntimeError(
                f"Could not connect to Ollama: {error}"
            ) from error

        claim_results = evaluation.get("claims")

        if not isinstance(claim_results, list):
            raise ValueError("Evaluation response does not contain a valid claims list.")

        valid_verdicts = {
            "supported",
            "unsupported",
            "insufficient_evidence",
        }

        validated_claims = []

        if len(claim_results) != len(claims_to_evaluate):
            print(
                f"[WARNING] Expected {len(claims_to_evaluate)} "
                f"verdicts, received {len(claim_results)}. "
                "Extra verdicts will be ignored."
            )

        for claim_index, claim_text in enumerate(claims_to_evaluate):

            item = (
                claim_results[claim_index]
                if claim_index < len(claim_results)
                else {}
            )

            if not isinstance(item, dict):
                item = {}

            verdict = item.get("verdict")

            if verdict not in valid_verdicts:
                verdict = "insufficient_evidence"

            raw_index = item.get("evidence_index", 0)

            valid_indices = []

            if (
                isinstance(raw_index, int)
                and not isinstance(raw_index, bool)
                and raw_index in available_evidence_indices
                and raw_index != 0
            ):
                valid_indices.append(raw_index)

            reason = str(item.get("reason", "")).strip()

            # Build evidence from passages cited by the evaluator.
            cited_evidence = " ".join(
                str(passage.get("content", ""))
                for passage in selected_passages
                if passage.get("_evidence_index") in valid_indices
            )

            # Deterministic exact-text verification.
            normalized_claim = self._normalize_for_matching(
                claim_text
            )

            normalized_evidence = self._normalize_for_matching(
                cited_evidence
            )

            if (
                normalized_claim
                and normalized_claim in normalized_evidence
            ):
                verdict = "supported"
                reason = (
                    "The complete claim matches text in the cited "
                    "document evidence. Verified using deterministic "
                    "exact-text matching."
                )

            # A supported claim must have supporting evidence.
            if verdict == "supported" and not valid_indices:
                verdict = "insufficient_evidence"

            # Independently verify explicit financial amounts.
            claim_amounts = self._extract_financial_amounts(claim_text)

            if claim_amounts and valid_indices:

                cited_evidence = " ".join(
                    str(passage.get("content", ""))
                    for passage in selected_passages
                    if passage.get("_evidence_index") in valid_indices
                )

                evidence_amounts = self._extract_financial_amounts(
                    cited_evidence
                )

                missing_amounts = claim_amounts - evidence_amounts

                if missing_amounts:
                    verdict = "unsupported"
                    reason = (
                        "The claimed financial amount does not appear "
                        "in the cited evidence. Numerical verification failed."
                    )

            validated_claims.append({
                "claim": claim_text,
                "verdict": verdict,
                "evidence_indices": valid_indices,
                "reason": reason,
            })

        total_claims = len(validated_claims)

        if total_claims == 0:
            return self._empty_report(
                question=question,
                status="no_claims_detected",
            )

        supported_count = sum(
            claim["verdict"] == "supported"
            for claim in validated_claims
        )

        unsupported_count = sum(
            claim["verdict"] == "unsupported"
            for claim in validated_claims
        )

        insufficient_count = sum(
            claim["verdict"] == "insufficient_evidence"
            for claim in validated_claims
        )

        faithfulness_score = supported_count / total_claims

        return {
            "question": question,
            "status": "evaluated",
            "total_claims": total_claims,
            "supported_claims": supported_count,
            "unsupported_claims": unsupported_count,
            "insufficient_evidence_claims": insufficient_count,
            "faithfulness_score": round(
                faithfulness_score, 4
            ),
            "claims": validated_claims,
        }
