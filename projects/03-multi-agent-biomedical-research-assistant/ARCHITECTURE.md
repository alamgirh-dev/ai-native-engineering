# Architecture

## Diagram

```mermaid
flowchart TD
    U[CLI or FastAPI] --> Q[Query Planning]
    Q --> R[Retrieval]
    R --> A[Evidence Analysis]
    A --> V[Validation]
    V --> S[Summarization]
    S --> F[Final answer with PMID citations]

    O[(Ollama, local)] -.-> Q
    O -.-> A
    O -.-> V
    P[(PubMed)] -.-> R
    C[(SQLite checkpoints)] -.- Q
    C -.- R
    C -.- A
    C -.- V
    C -.- S
```

## Shared state and handoff

All agents read and write one `BiomedicalResearchState` (`state.py`):
`question`, `subtasks`, `retrieved_evidence`, `evidence_analysis`,
`validation_result`, `summary`, `final_answer`, and `workflow_trace`.

Each node returns only the fields it produces.

## Decisions

| Topic | Decision | Reason |
|---|---|---|
| Graph | Fixed sequence, no conditional routing | Each agent needs the previous agent's output |
| Parallelism | PubMed searches in parallel; model agents sequential | Network calls are independent; one CPU cannot usefully run models in parallel |
| Summarization and Final Agent | One combined node without a new model call | Avoids adding another model-generated step after validation |
| Checkpoints | LangGraph `SqliteSaver`, one thread per run ID | Local storage; no checkpoint server |
| Failure recovery | Resume by run ID; PubMed retries 429/5xx; failed claims are retried alone | Avoids repeating slow model work when possible |
| Traceability | `completed` entry per agent; `failed` entry with the error; CLI saves raw model responses | Shows where and why a run stopped |
| Fail-closed checks | No abstracts stops the run; only validator-supported claims are presented as evidence-supported findings | Reduces unsupported findings, but does not guarantee that a claim is true |

## Validation boundary

The validator checks claims against retrieved abstracts and requires a quote found in the cited abstract for a supported verdict. Quote presence does not prove that the quote entails the claim. The validator can miss support that is present or accept a quote that does not fully support a claim.

Cross-study synthesis is based on model-generated evidence analysis. It may still contain errors in study counts, designs, outcomes, or comparison groups, even when individual claims have been checked. Treat validator labels as review aids, not proof; a qualified person should verify important claims against the cited abstracts.

## Responsible use

- Uses public PubMed abstracts only; do not enter patient data.
- Does not provide diagnosis or treatment advice and does not trigger clinical actions.
- Shows citations and limitations in the answer.
- Requires qualified human review before relying on research claims.