import json
import re
from collections.abc import Callable
from typing import Any, ClassVar, Protocol
from urllib.error import URLError
from urllib.request import Request, urlopen

from multi_agent_biomedical_research_assistant.state import (
    BiomedicalResearchState,
)


class EvidenceValidator(Protocol):
    """Interface for validating analysis claims against retrieved evidence."""

    def __call__(
        self,
        evidence_analysis: str,
        retrieved_evidence: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Validate source support and contradictions."""
        ...


class BatchError(RuntimeError):
    """Model output for one batch was unusable."""


class OllamaEvidenceValidator:
    """Validate generated evidence claims using a local Ollama model."""

    VALID_VERDICTS: ClassVar[frozenset[str]] = frozenset(
        {
            "supported",
            "unsupported",
            "contradicted",
        }
    )

    BATCH_SIZE: ClassVar[int] = 8
    NUM_CTX: ClassVar[int] = 12288
    NUM_PREDICT: ClassVar[int] = 4096

    def __init__(
        self,
        model: str = "qwen3.5:2b-q4_K_M",
        timeout: float = 600.0,
    ) -> None:
        if not model.strip():
            raise ValueError("Ollama model name must not be empty.")

        if timeout <= 0:
            raise ValueError("Ollama timeout must be positive.")

        self.model = model
        self.timeout = timeout

    @staticmethod
    def _normalize_text(value: str) -> str:
        return re.sub(r"\s+", " ", value).strip()

    PMID_PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"\[PMID:\s*(\d+)\s*\]")

    @classmethod
    def _extract_claim_candidates(
        cls,
        evidence_analysis: str,
    ) -> list[dict[str, Any]]:
        """Extract exact statement fragments with stable IDs and their PMID context."""
        candidates: list[dict[str, Any]] = []
        section_pmids: list[str] = []
        parent_field = ""
        synthesis = False

        sentence_boundary = re.compile(
            r"(?<=[.!?])(?<!\bvs\.)(?<!e\.g\.)(?<!i\.e\.)\s+(?=[A-Z0-9*#-])"
        )

        for line in evidence_analysis.splitlines():
            text = line.strip()

            if not text:
                continue

            line_pmids = cls.PMID_PATTERN.findall(text)
            remainder = cls.PMID_PATTERN.sub("", text)
            remainder = re.sub(r"[#*_|:\-\d.()\s]|PMID", "", remainder)

            if line_pmids and not remainder:
                section_pmids = line_pmids
                continue

            heading = re.match(r"(#{1,6})\s", text)

            if heading:
                if len(heading.group(1)) <= 2:
                    title = text.casefold()
                    synthesis = "synthesis" in title or "overall" in title

                if line_pmids:
                    section_pmids = line_pmids
                elif len(heading.group(1)) <= 2:
                    section_pmids = []
                continue

            text = re.sub(
                r"^(?:[-*+]\s+|\d+[.)]\s+)",
                "",
                text,
            )

            label_match = re.match(r"^\*\*([^*]+?):?\*\*:?\s*", text)
            field = label_match.group(1).strip(" :") if label_match else ""

            if not line.startswith((" ", "\t")):
                parent_field = field
            else:
                field = field or parent_field

            if field.casefold() == "relevance":
                continue

            text = re.sub(
                r"^\*\*[^*]+:\*\*\s*",
                "",
                text,
            )

            if not text or set(text) <= {"-", "|", " ", ":"}:
                continue

            for segment in sentence_boundary.split(text):
                claim = segment.strip()
                bare = claim.strip("*'\" .").casefold()

                value = re.sub(r"^\*\*[^*]+\*\*:?", "", claim).strip(" *:.").casefold()
                placeholders = ("not reported", "not explicitly stated")

                if not value or bare.startswith("not reported") or value.startswith(placeholders):
                    continue

                candidates.append(
                    {
                        "claim_id": f"C{len(candidates) + 1:03d}",
                        "text": claim,
                        "field": field,
                        "pmids": cls.PMID_PATTERN.findall(claim) or section_pmids,
                        "synthesis": synthesis,
                    }
                )

        return candidates

    def _validate_result(
        self,
        result: dict[str, Any],
        evidence_analysis: str,
        retrieved_evidence: list[dict[str, Any]],
    ) -> None:
        claim_checks = result.get("claim_checks")

        if not isinstance(claim_checks, list) or not claim_checks:
            raise RuntimeError("Validation response contains no claim checks.")

        source_abstracts = {
            str(article["pmid"]): str(article["abstract"])
            for article in retrieved_evidence
            if article.get("pmid") is not None and isinstance(article.get("abstract"), str)
        }

        normalized_analysis = self._normalize_text(evidence_analysis)

        for index, check in enumerate(claim_checks):
            if not isinstance(check, dict):
                raise TypeError(f"Invalid claim check at index {index}.")

            claim = check.get("claim")
            verdict = check.get("verdict")
            reason = check.get("reason")
            source_quotes = check.get("source_quotes")

            if not isinstance(claim, str) or not claim.strip():
                raise RuntimeError(f"Claim check {index} contains an empty claim.")

            if self._normalize_text(claim) not in normalized_analysis:
                raise RuntimeError(f"Claim check {index} does not match the analysis output.")

            if verdict not in self.VALID_VERDICTS:
                raise RuntimeError(f"Claim check {index} has an invalid verdict.")

            if not isinstance(reason, str) or not reason.strip():
                raise RuntimeError(f"Claim check {index} has no validation reason.")

            if not isinstance(source_quotes, list):
                raise TypeError(f"Claim check {index} has invalid source quotes.")

            if verdict == "unsupported" and source_quotes:
                raise RuntimeError(f"Unsupported claim {index} must not contain source quotes.")

            if verdict in {"supported", "contradicted"} and not source_quotes:
                raise RuntimeError(f"Claim check {index} requires source evidence.")

            for quote_index, source_quote in enumerate(source_quotes):
                if not isinstance(source_quote, dict):
                    raise TypeError(f"Invalid source quote in claim check {index}.")

                pmid = source_quote.get("pmid")
                quote = source_quote.get("quote")

                if not isinstance(pmid, str) or pmid not in source_abstracts:
                    raise RuntimeError(f"Claim check {index} references an unknown PMID.")

                if not isinstance(quote, str) or not quote.strip():
                    raise RuntimeError(f"Claim check {index} contains an empty source quote.")

                normalized_quote = self._normalize_text(quote)
                normalized_abstract = self._normalize_text(source_abstracts[pmid])

                if normalized_quote not in normalized_abstract:
                    raise RuntimeError(
                        f"Source quote {quote_index} in claim check "
                        f"{index} does not match PMID {pmid}'s abstract."
                    )

    def _build_prompt(
        self,
        batch: list[dict[str, Any]],
        evidence: list[dict[str, Any]],
    ) -> str:
        return (
            "You are the Fact-checking / Validation Agent in a biomedical "
            "research workflow.\n"
            "Your task is to validate the Evidence Analysis using only the "
            "supplied biomedical abstracts.\n"
            "The Evidence Analysis is the source of claims to validate.\n"
            "The biomedical abstracts are the sources of evidence.\n\n"
            "CLAIM SELECTION - HIGHEST PRIORITY:\n"
            "1. Return exactly one check for EVERY supplied claim candidate.\n"
            "2. Every candidate has a unique claim_id and exact text "
            "copied from the Evidence Analysis.\n"
            "3. Return the claim_id of each candidate. If a candidate lists "
            "pmids, quote only from those abstracts.\n"
            "4. Never write, paraphrase, reconstruct, or modify claim text.\n"
            "5. Never invent a claim or combine separate candidates.\n"
            "6. Never create or modify claim identifiers.\n\n"
            "CLAIM VERDICT RULES:\n"
            "7. Assign exactly one verdict to every claim: supported, "
            "unsupported, or contradicted.\n"
            "8. Use supported only when the relevant abstract directly "
            "supports the complete claim.\n"
            "9. Use unsupported when the supplied abstracts do not "
            "provide sufficient evidence for the claim.\n"
            "10. Use contradicted when the relevant abstract contains "
            "evidence that directly conflicts with the claim.\n"
            "11. Never transfer a finding, population, outcome, or numerical "
            "result from one PMID to another.\n"
            "12. Validate each claim against the abstract belonging "
            "to its actual PMID.\n"
            "13. Do not assume a comparator, study design, randomization, "
            "or limitation that the abstract does not report.\n"
            "14. Preserve population differences, subgroup distinctions, "
            "and study-specific findings.\n"
            "15. Do not treat association as causation.\n\n"
            "SOURCE QUOTATION RULES:\n"
            "16. Every source quotation must be an exact, contiguous "
            "substring of the abstract identified by its PMID.\n"
            "17. Copy quotations directly from the supplied abstract.\n"
            "18. Preserve all original numerical values, positive or "
            "negative signs, decimal points, confidence intervals, "
            "units, and symbols.\n"
            "19. Never paraphrase, reconstruct, correct, or modify "
            "a source quotation.\n"
            "20. Never combine separate abstract passages into "
            "one quotation.\n"
            "21. Every quotation must retain the actual PMID of "
            "the abstract from which it was copied.\n"
            "22. For unsupported claims, return an empty source_quotes list.\n"
            "23. For supported claims, provide at least one exact quotation "
            "that directly supports the complete claim.\n"
            "24. For contradicted claims, provide exact quotations that "
            "demonstrate the contradiction.\n"
            "25. Never invent quotations, PMIDs, findings, numerical "
            "values, confidence intervals, or explanations.\n\n"
            "EVIDENCE REVIEW REQUIREMENTS:\n"
            "26. Verify population and study characteristics.\n"
            "27. Verify study design and comparator when reported.\n"
            "28. Verify cardiovascular and other reported outcomes.\n"
            "29. Verify numerical findings, effect estimates, confidence "
            "intervals, and statistical interpretation.\n"
            "30. Verify author-reported limitations separately from "
            "your own assumptions.\n"
            "31. Never use external knowledge or information outside "
            "the supplied abstracts.\n"
            "32. Do not make clinical diagnoses or treatment recommendations.\n\n"
            "OUTPUT REQUIREMENTS:\n"
            "Return only one valid JSON object.\n"
            "Do not include Markdown fences, introductory text, "
            "or explanations outside the JSON object.\n"
            "Use exactly the following JSON structure:\n"
            "{\n"
            '  "claim_checks": [\n'
            "    {\n"
            '      "claim_id": "C001",\n'
            '      "verdict": "supported",\n'
            '      "source_quotes": [\n'
            "        {\n"
            '          "pmid": "12345678",\n'
            '          "quote": "Exact contiguous quotation copied from the abstract"\n'
            "        }\n"
            "      ],\n"
            '      "reason": "Brief explanation of how the abstract supports or conflicts with the claim"\n'
            "    }\n"
            "  ]\n"
            "}\n\n"
            "FINAL CONSISTENCY CHECK BEFORE RETURNING JSON:\n"
            "1. Every claim_id must exist in the supplied claim candidates.\n"
            "2. Never return claim text; return claim_id only.\n"
            "3. Every source quotation must exist verbatim in the abstract "
            "identified by its PMID.\n"
            "4. Every PMID must be one of the supplied retrieved PMIDs.\n"
            "5. Every verdict must follow the verdict rules above.\n"
            "6. Never modify any source quotation. Return the complete "
            "claim_checks array as valid JSON.\n\n"
            "Retrieved biomedical evidence:\n"
            f"{json.dumps(evidence, ensure_ascii=False)}\n\n"
            "Evidence Analysis claim candidates:\n"
            f"{json.dumps(batch, ensure_ascii=False)}"
        )

    def _request_checks(
        self,
        batch: list[dict[str, Any]],
        retrieved_evidence: list[dict[str, Any]],
    ) -> list[Any]:
        """Call Ollama once. Raise BatchError when the output is unusable."""
        wanted = {pmid for claim in batch for pmid in claim["pmids"]}
        evidence = retrieved_evidence

        if all(claim["pmids"] for claim in batch):
            evidence = [a for a in retrieved_evidence if str(a.get("pmid")) in wanted]
            evidence = evidence or retrieved_evidence

        payload = {
            "model": self.model,
            "prompt": self._build_prompt(batch, evidence),
            "stream": False,
            "think": False,
            "format": "json",
            "options": {
                "temperature": 0,
                "num_ctx": self.NUM_CTX,
                "num_predict": self.NUM_PREDICT,
            },
        }

        request = Request(
            "http://127.0.0.1:11434/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                ollama_result = json.load(response)

        except (URLError, TimeoutError) as exc:
            raise RuntimeError("Ollama evidence validation request failed.") from exc

        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RuntimeError("Ollama returned an invalid response.") from exc

        if not isinstance(ollama_result, dict):
            raise TypeError("Ollama returned an invalid response object.")

        if ollama_result.get("done_reason") == "length":
            raise BatchError(
                "Validation output was truncated "
                f"(prompt_tokens={ollama_result.get('prompt_eval_count')}, "
                f"output_tokens={ollama_result.get('eval_count')})."
            )

        validation_text = ollama_result.get("response")

        if not isinstance(validation_text, str) or not validation_text.strip():
            raise BatchError("Ollama returned an empty validation response.")

        try:
            validation_result = json.loads(validation_text)
        except json.JSONDecodeError as exc:
            raise BatchError("Ollama returned invalid validation JSON.") from exc

        claim_checks = (
            validation_result.get("claim_checks") if isinstance(validation_result, dict) else None
        )

        if not isinstance(claim_checks, list) or not claim_checks:
            raise BatchError("Validation response contains no claim checks.")

        return claim_checks

    def _batches(
        self,
        candidates: list[dict[str, Any]],
    ) -> list[list[dict[str, Any]]]:
        """Split claims so that one batch never mixes different studies."""
        groups: dict[tuple[str, ...], list[dict[str, Any]]] = {}

        for claim in candidates:
            groups.setdefault(tuple(claim["pmids"]), []).append(claim)

        return [
            group[start : start + self.BATCH_SIZE]
            for group in groups.values()
            for start in range(0, len(group), self.BATCH_SIZE)
        ]

    def _check_batch(
        self,
        batch: list[dict[str, Any]],
        evidence_analysis: str,
        retrieved_evidence: list[dict[str, Any]],
    ) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
        """Return (accepted checks, errors), both keyed by claim ID."""
        claims = {claim["claim_id"]: claim for claim in batch}

        try:
            claim_checks = self._request_checks(batch, retrieved_evidence)
        except BatchError as exc:
            return {}, dict.fromkeys(claims, str(exc))

        accepted: dict[str, dict[str, Any]] = {}
        errors: dict[str, str] = {}
        stray_error = "The model returned no check for this claim."
        seen: set[str] = set()

        for index, check in enumerate(claim_checks):
            claim_id = check.get("claim_id") if isinstance(check, dict) else None

            if not isinstance(claim_id, str) or claim_id not in claims:
                stray_error = f"Claim check {index} references an unknown claim ID."
                continue

            if claim_id in seen:
                errors[claim_id] = f"Claim ID {claim_id} was returned more than once."
                accepted.pop(claim_id, None)
                continue

            seen.add(claim_id)

            if "claim" in check:
                errors[claim_id] = f"Claim check {index} must return claim_id, not claim text."
                continue

            normalized = {key: value for key, value in check.items() if key != "claim_id"}
            normalized["claim"] = claims[claim_id]["text"]

            try:
                self._validate_result(
                    {"claim_checks": [normalized]},
                    evidence_analysis,
                    retrieved_evidence,
                )
                allowed = set(claims[claim_id]["pmids"])
                used = {quote["pmid"] for quote in normalized["source_quotes"]}

                if allowed and not used <= allowed:
                    raise RuntimeError("A source quote comes from a different PMID than the claim.")
            except (RuntimeError, TypeError) as exc:
                errors[claim_id] = str(exc)
                continue

            accepted[claim_id] = normalized

        for claim_id in claims:
            if claim_id not in accepted:
                errors.setdefault(claim_id, stray_error)

        return accepted, errors

    def __call__(
        self,
        evidence_analysis: str,
        retrieved_evidence: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not evidence_analysis.strip():
            raise ValueError("Evidence analysis must not be empty.")

        if not retrieved_evidence:
            raise ValueError("Retrieved evidence must not be empty.")

        candidates = self._extract_claim_candidates(evidence_analysis)

        if not candidates:
            raise ValueError("No claim candidates were extracted.")

        print(f"[Fact-checking / Validation Agent] Using Ollama model: {self.model}")

        accepted: dict[str, dict[str, Any]] = {}
        errors: dict[str, str] = {}

        start = 0

        for batch in self._batches(candidates):
            print(
                f"[Fact-checking / Validation Agent] Claims {start + 1}-{start + len(batch)} "
                f"of {len(candidates)}",
                flush=True,
            )
            start += len(batch)
            passed, failed = self._check_batch(batch, evidence_analysis, retrieved_evidence)
            accepted.update(passed)

            # One retry per failed claim, alone: smallest possible output.
            for claim in batch:
                claim_id = claim["claim_id"]

                if claim_id not in failed:
                    continue

                passed, still_failed = self._check_batch(
                    [claim], evidence_analysis, retrieved_evidence
                )
                accepted.update(passed)
                errors.update(still_failed)

            # Nothing usable at all means a systemic problem: stop early.
            if not accepted:
                raise RuntimeError(f"No claim could be validated. {next(iter(errors.values()))}")

        # Fail closed: an unverifiable claim is never reported as supported.
        claim_checks = []

        for claim in candidates:
            check = accepted.get(claim["claim_id"]) or {
                "claim": claim["text"],
                "verdict": "unsupported",
                "source_quotes": [],
                "reason": f"Not verified automatically: {errors[claim['claim_id']]}",
                "auto_rejected": True,
            }

            if claim["synthesis"]:
                check["synthesis"] = True

            claim_checks.append(check)

        result: dict[str, Any] = {"claim_checks": claim_checks}

        if errors:
            result["unverified_count"] = len(errors)

        return result


def create_validation_node(
    validator: EvidenceValidator,
) -> Callable[[BiomedicalResearchState], dict[str, object]]:
    """Create a LangGraph-compatible Fact-checking / Validation Agent node."""

    def validation_node(
        state: BiomedicalResearchState,
    ) -> dict[str, object]:
        evidence_analysis = state.get("evidence_analysis", "").strip()

        if not evidence_analysis:
            raise ValueError("Evidence analysis is required for validation.")

        retrieved_evidence = state.get("retrieved_evidence", [])

        if not retrieved_evidence:
            raise ValueError("Retrieved evidence is required for validation.")

        validation_result = validator(
            evidence_analysis,
            retrieved_evidence,
        )

        return {"validation_result": validation_result}

    return validation_node
