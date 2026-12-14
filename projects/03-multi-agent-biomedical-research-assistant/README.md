# Multi-Agent Biomedical Research Assistant

Phase 3 of the 90-Day AI-Native Software Engineering roadmap: a LangGraph workflow that answers biomedical research questions using public PubMed abstracts and a small local model.

> **Research and learning project only.** This is not a clinical tool. Do not use its output for diagnosis or treatment. Do not enter patient data.

## Workflow

Query Planning → Retrieval → Evidence Analysis → Validation → Summarization

| Agent | What it does | Uses |
|---|---|---|
| Query Planning | Creates three PubMed queries; uses fixed templates if the model's plan is rejected | Ollama |
| Retrieval | Searches PubMed (up to three results per query, in parallel) and fetches abstracts | PubMed E-utilities |
| Evidence Analysis | Writes a per-study analysis and removes citations to PMIDs that were not retrieved | Ollama |
| Validation | Checks claims against retrieved abstracts; a supported claim requires a quote found in the cited abstract | Ollama |
| Summarization | Builds the final answer with citations and limitations | Python |

See [ARCHITECTURE.md](ARCHITECTURE.md) for the workflow diagram and design decisions.

## Requirements

- Python 3.13
- [Ollama](https://ollama.com) running locally
- Internet access to PubMed
- Developed for a CPU-only laptop (Intel i5-6300U, 16 GB RAM, Windows 10)

## Setup (Windows PowerShell)

Run commands from the project folder.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
ollama pull qwen3.5:2b-q4_K_M
```

No API key is needed. To try another model, set `$env:OLLAMA_MODEL` (see `.env.example`; `.env` files are not loaded automatically).

## Run

```powershell
python scripts\run_live_workflow.py
python scripts\run_live_workflow.py --question "Among adults with cardiovascular conditions, what cardiovascular outcomes are reported?"
```

A run can take a long time on a CPU. The query planner and its fallback templates were written for cardiovascular questions; other topics may fail at planning.

Each run writes a JSON record under `artifacts/live_runs/` containing the final state, workflow trace, and raw Ollama responses.

### Resume a failed run

State is checkpointed after every completed agent in `artifacts/checkpoints.sqlite`.

```powershell
python scripts\run_live_workflow.py --resume <RUN_ID>
```

- Completed Evidence Analysis is reused.
- A run that failed at planning or retrieval starts again from planning.
- A failed Validation repeats the whole validation stage, not single batches.

## API

```powershell
python -m uvicorn multi_agent_biomedical_research_assistant.api:app
```

Interactive documentation: <http://127.0.0.1:8000/docs>

| Endpoint | Body | Responses |
|---|---|---|
| `GET /health` | — | `200` with status and model name; does not check Ollama |
| `POST /research` | `{"question": "..."}` or `{"run_id": "..."}` to resume | `200` completed, `409` busy, `422` bad request, `502` an agent failed |

Example request:

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/research `
  -ContentType "application/json" `
  -TimeoutSec 7200 `
  -Body '{"question":"Among adults with cardiovascular conditions, what cardiovascular outcomes are reported?"}'
```

The response contains `run_id`, `status`, `failed_agent`, `error`, `workflow_trace`, `retrieved_pmids`, `summary`, and `final_answer`. The request stays open for the whole run. The API has no authentication; keep it on localhost.

## Tests and checks

```powershell
python -m pytest -q
ruff check .
ruff format --check .
python -m compileall -q src scripts tests
```

The tests use fake Ollama and PubMed responses. They check software behavior, **not** the accuracy of the model. The recorded test run passed 67 tests; Ruff and formatting checks passed for the checked Python files.

## Model limitations

Default model: `qwen3.5:2b-q4_K_M`, chosen for speed on weak hardware, not accuracy. The workflow uses retrieved abstracts only, and the model may produce unsupported or overstated synthesis, confuse study designs or populations, and misattribute outcomes or comparison groups.

| Model | Observed problem | What the code does | What remains |
|---|---|---|---|
| `qwen3.5:2b` | With no abstracts, invented five studies with numbers | Stops the run if nothing is retrieved; removes unknown PMIDs | A false statement under a real PMID is not caught here |
| `qwen3.5:2b` | Copied `query 1:` labels into queries, giving zero PubMed results | Strips labels; retries with templates | Other malformed queries are possible |
| `qwen3.5:2b` | Invented `p<0.05` in a short test | Nothing specific | Check every number against the abstract |
| `qwen2.5:3b` | Invented PMIDs, miscalculated a percentage, and reversed a finding's direction | Removes unknown PMIDs | Wrong numbers and reversed findings can pass |
| `qwen3.5:4b` | Marked false claims supported and true claims unsupported; took about an hour to validate 59 claims | Quote check; smaller per-study batches | Verdicts are not reliable |
| `qwen3.5:2b-q4_K_M` | In a live run, the validator marked numerical results for PMID 43163599 as not verified even though they appear in the retrieved abstract | Checks for quotes in retrieved abstracts | A validator verdict can be wrong; manually compare claims with the source |
| `qwen3.5:2b-q4_K_M` | Misattributed comparison groups and outcomes for PMID 42430222; the synthesis also called the target-trial emulation an interventional study and referred to four studies as three | Validates individual claims against retrieved abstracts | Cross-study reasoning and study classifications require human review |

The live run's validator reported 28 supported and 27 unsupported claims among 55 checks. Its run metadata also reported `unverified_count: 2`. These are validator results, not a measure of scientific accuracy.

- **“Supported” does not mean correct.** It means the validator chose “supported” and found its quote in the cited abstract. The code cannot determine whether that quote proves the claim.
- **Open the cited PMID and verify every number, outcome, and comparison group** before relying on a claim.
- “Not verified” means the validator did not verify the claim; it does not establish that the claim is false.
- Cross-study synthesis is model-written and needs human review.
- Abstract-only retrieval may omit details available in the full article.
- This tool is for research assistance, not clinical advice.

Details: [PHASE3_MODEL_EVALUATION_AND_LIMITATIONS.md](PHASE3_MODEL_EVALUATION_AND_LIMITATIONS.md)

## Other limitations

- Only abstracts are read, at most nine per run, with no ranking of study quality.
- Retrieval is keyword search; there is no vector store or re-ranking.
- Only one run can execute at a time; there are no background jobs.

## Status

Phase 3 implementation and live end-to-end workflow execution are complete.

The recorded live run used `qwen3.5:2b-q4_K_M` (run ID `20261214_230404`). All five agents completed, four PubMed abstracts were retrieved, and the run took 1,830.89 seconds. The run record is `artifacts/live_runs/run_20261214_230404_233435.json`.

This confirms that the workflow ran end to end. It does **not** mean the generated research synthesis is scientifically verified; review its claims against the cited abstracts before relying on them.