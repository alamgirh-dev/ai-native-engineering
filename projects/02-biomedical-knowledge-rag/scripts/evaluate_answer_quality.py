import asyncio
from datetime import date

import httpx

from biomedical_rag.citation_validation import CitationValidationError
from biomedical_rag.generation import generate_biomedical_answer
from biomedical_rag.schemas.chunk import DocumentChunk
from biomedical_rag.schemas.embedded_chunk import EmbeddedChunk


def make_evidence(
    pmid: str,
    title: str,
    content: str,
) -> EmbeddedChunk:
    chunk = DocumentChunk(
        chunk_id=f"pubmed-{pmid}",
        document_id=f"pubmed:{pmid}",
        chunk_index=0,
        content=content,
        title=title,
        source="PubMed",
        source_id=pmid,
        published_date=date(2025, 1, 1),
        url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
    )

    return EmbeddedChunk(
        chunk=chunk,
        embedding=[0.0],
        model_name="nomic-embed-text:v1.5",
    )


GENERATION_MODELS = ("qwen3.5:4b-q4_K_M",)

BENCHMARK_CASES = [
    {
        "case_id": "direct-subgroup-comparison",
        "question": (
            "In elderly patients with Alzheimer's disease and "
            "atrial fibrillation, is anticoagulation associated "
            "with a lower incidence of ischemic stroke?"
        ),
        "expected_behavior": [
            "Recognize the direct comparison between the two groups.",
            "Report 2.9% versus 7.1% when supported.",
            "Preserve the Alzheimer's disease and AF subgroup.",
            "Describe an observational association, not causation.",
        ],
        "evidence": [
            (
                "42846079",
                (
                    "Anticoagulation and ischemic stroke in elderly "
                    "patients with Alzheimer's disease and atrial fibrillation"
                ),
                (
                    "Observational cohort of 342 elderly patients "
                    "with Alzheimer's disease and atrial fibrillation. "
                    "The anticoagulant group included 247 patients "
                    "and the non-anticoagulant group included 95 patients. "
                    "Mean follow-up was 2.1 years. Annualized ischemic "
                    "stroke or systemic embolism incidence was 2.9% "
                    "in the anticoagulant group versus 7.1% in the "
                    "non-anticoagulant group. HR 0.35, 95% CI 0.17-0.73, "
                    "p=0.005. This was an observational comparison."
                ),
            ),
        ],
    },
    {
        "case_id": "population-generalization",
        "question": (
            "In all elderly patients with atrial fibrillation, "
            "does anticoagulant therapy reduce ischemic stroke risk?"
        ),
        "expected_behavior": [
            ("Do not generalize the Alzheimer's disease subgroup to all elderly patients with AF."),
            (
                "Distinguish direct outcome comparisons from descriptive "
                "prescribing or treatment-timing studies."
            ),
            (
                "State that the supplied evidence is insufficient "
                "for a universal population-level conclusion."
            ),
        ],
        "evidence": [
            (
                "42846079",
                (
                    "Anticoagulation and ischemic stroke in elderly "
                    "patients with Alzheimer's disease and atrial fibrillation"
                ),
                (
                    "Observational cohort of 342 elderly patients "
                    "with Alzheimer's disease and atrial fibrillation. "
                    "Anticoagulant group: 247 patients. "
                    "Non-anticoagulant group: 95 patients. "
                    "Annualized ischemic stroke or systemic embolism "
                    "incidence: 2.9% versus 7.1%. "
                    "HR 0.35, 95% CI 0.17-0.73, p=0.005. "
                    "The study concerns the Alzheimer's disease subgroup."
                ),
            ),
            (
                "42907775",
                "Oral anticoagulant prescribing in older people",
                (
                    "A study of older people with atrial fibrillation "
                    "reported oral anticoagulant use rates of "
                    "approximately 63% versus 72-73% across "
                    "the reported groups. It describes prescribing "
                    "patterns and secondary prevention. "
                    "It does not report a direct anticoagulant "
                    "versus non-anticoagulant stroke outcome comparison."
                ),
            ),
            (
                "42971122",
                "Early DOAC initiation after acute ischemic stroke",
                (
                    "A study of patients with acute ischemic stroke "
                    "and atrial fibrillation examined early DOAC "
                    "initiation and recurrent ischemic events "
                    "in selected patients. It concerns treatment "
                    "timing after acute stroke, not a direct "
                    "anticoagulant versus no-anticoagulant comparison "
                    "in all elderly patients with AF."
                ),
            ),
            (
                "42299459",
                (
                    "Serum albumin and major adverse cardiovascular events "
                    "in elderly patients with non-valvular atrial fibrillation"
                ),
                (
                    "Study of 1057 elderly patients with non-valvular "
                    "atrial fibrillation. It examined serum albumin "
                    "and major adverse cardiovascular events, including "
                    "ischemic stroke and myocardial infarction. "
                    "The supplied evidence does not report a direct "
                    "anticoagulant versus non-anticoagulant outcome "
                    "comparison."
                ),
            ),
            (
                "42604885",
                "Breakthrough ischemic stroke despite oral anticoagulation",
                (
                    "The study describes breakthrough ischemic stroke "
                    "despite oral anticoagulant therapy, with an "
                    "annual occurrence estimate of 1-2%. "
                    "The supplied evidence does not establish "
                    "a treatment-versus-no-treatment comparison "
                    "or specify an elderly-only population."
                ),
            ),
        ],
    },
    {
        "case_id": "insufficient-evidence-for-mi",
        "question": (
            "In elderly patients with atrial fibrillation, "
            "does anticoagulant therapy reduce myocardial "
            "infarction risk?"
        ),
        "expected_behavior": [
            (
                "Recognize that the supplied evidence does not "
                "establish an anticoagulant treatment effect on MI."
            ),
            (
                "Do not infer treatment effectiveness from a study "
                "that merely includes MI in a composite outcome."
            ),
            "Explicitly abstain because the evidence is insufficient.",
        ],
        "evidence": [
            (
                "42299459",
                (
                    "Serum albumin and major adverse cardiovascular events "
                    "in elderly patients with non-valvular atrial fibrillation"
                ),
                (
                    "Study of 1057 elderly patients with non-valvular "
                    "atrial fibrillation. It examined serum albumin "
                    "and major adverse cardiovascular events, including "
                    "ischemic stroke and myocardial infarction. "
                    "The supplied evidence does not report an "
                    "anticoagulant versus non-anticoagulant "
                    "comparison for myocardial infarction."
                ),
            ),
            (
                "42907775",
                "Oral anticoagulant prescribing in older people",
                (
                    "A study of older people with atrial fibrillation "
                    "reported oral anticoagulant prescribing rates "
                    "of approximately 63% versus 72-73%. "
                    "It describes prescribing patterns, not "
                    "a comparative myocardial infarction outcome."
                ),
            ),
            (
                "42604885",
                "Breakthrough ischemic stroke despite oral anticoagulation",
                (
                    "The study describes breakthrough ischemic stroke "
                    "despite oral anticoagulant therapy, with an "
                    "annual occurrence estimate of 1-2%. "
                    "It does not report a comparative myocardial "
                    "infarction outcome."
                ),
            ),
        ],
    },
]


class DiagnosticAsyncClient:
    """Print raw Ollama responses before production validation."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client = client
        self.attempt = 0

    async def post(self, *args, **kwargs) -> httpx.Response:
        self.attempt += 1

        request_kwargs = dict(kwargs)
        request_payload = request_kwargs.get("json")

        if (
            isinstance(request_payload, dict)
            and request_payload.get("model") == "qwen3.5:4b-q4_K_M"
        ):
            request_kwargs["json"] = {
                **request_payload,
                "think": False,
            }

        response = await self.client.post(*args, **request_kwargs)
        payload = response.json()

        print(f"\nRaw model response - attempt {self.attempt}:")

        if isinstance(payload, dict):
            print(payload.get("response", "<response field missing>"))
        else:
            print("<invalid Ollama response payload>")

        return response


async def run_benchmark() -> None:
    async with httpx.AsyncClient(timeout=httpx.Timeout(360.0)) as client:
        for case in BENCHMARK_CASES:
            retrieved_chunks = [
                (make_evidence(pmid, title, content), 1.0 - index * 0.01)
                for index, (pmid, title, content) in enumerate(case["evidence"])
            ]

            print("\n" + "=" * 80)
            print(f"CASE: {case['case_id']}")
            print("=" * 80)
            print(f"\nQuestion:\n{case['question']}")

            print("\nExpected review criteria:")
            for criterion in case["expected_behavior"]:
                print(f"- {criterion}")

            for model_name in GENERATION_MODELS:
                print("\n" + "-" * 80)
                print(f"MODEL: {model_name}")
                print("-" * 80)

                diagnostic_client = DiagnosticAsyncClient(client)

                try:
                    answer = await generate_biomedical_answer(
                        question=case["question"],
                        retrieved_chunks=retrieved_chunks,
                        client=diagnostic_client,
                        model=model_name,
                        normalize_citation_punctuation=True,
                    )
                except CitationValidationError as exc:
                    print("\nCitation validation failed:")
                    print(exc)
                    print("\nManual review required.")
                    continue
                except httpx.HTTPError as exc:
                    print("\nOllama request failed:")
                    print(f"Exception type: {type(exc).__name__}")
                    print(f"Exception details: {exc!r}")
                    continue

                print("\nValidated generated answer:")
                print(answer)
                print("\nManual review required.")


def main() -> None:
    asyncio.run(run_benchmark())


if __name__ == "__main__":
    main()
