# Security Notes
## Phase 6 — Backend Multi-Agent RAG Platform

## 1. Deployment Boundary

- The application is deployed locally using Docker Desktop Linux containers.
- The API is bound to `127.0.0.1:8001`.
- PostgreSQL is accessible through the internal Docker Compose network.
- The PostgreSQL port is not published to the host.
- No public cloud deployment is configured.
- The application does not require model fine-tuning or paid model APIs.

## 2. Configuration and Secrets

- `.env` contains environment-specific configuration.
- `.env` is excluded from Git by the repository ignore configuration.
- Do not commit `.env`, credentials, tokens, or private configuration.
- The Compose database password is a local-development credential only.
- Replace local credentials and use an appropriate secret-management mechanism before any production deployment.

## 3. Database Protection

- PostgreSQL data is stored in a persistent Docker volume.
- Database access is restricted to the Compose network.
- Database credentials are required for application connections.
- The database volume must not be deleted during routine deployment or troubleshooting.

## 4. API Exposure

- The API is intentionally accessible only through the local machine.
- Host binding uses `127.0.0.1:8001`.
- No public internet exposure is intended.
- Do not change the binding to `0.0.0.0` without first implementing and reviewing the required security controls.

## 5. Biomedical and Research Data

- Use public, synthetic, or appropriately authorized/de-identified data.
- Do not place identifiable patient information into test documents.
- Generated output must retain source attribution and evidence limitations.
- The platform is a research-support system, not an autonomous clinical decision system.
- Human review is required before using outputs in high-impact or patient-care workflows.

## 6. AI and Evidence Limitations

- LLM-generated analysis can contain unsupported statements.
- A deterministic evidence-integrity PASS does not establish semantic correctness.
- Retrieval results must be checked against their original sources.
- Insufficient evidence should not be interpreted as proof of a claim.
- Model output requires appropriate human review.

A live verification sample showed that a directly stated claim could be classified as unsupported by the semantic validation stage while deterministic integrity checks returned PASS. This is a known evaluation limitation.

## 7. Security Implementation Gaps

The following controls are not claimed as implemented or verified:

- API authentication and authorization.
- User-level access control.
- Fine-grained document permissions.
- Formal prompt-injection testing.
- Formal data-leakage testing.
- Production secret management.
- External security assessment.
- Production deployment hardening.

These gaps must be addressed before exposing the system to external users or production workloads.

## 8. Security Verification Summary

| Control | Current Status |
|---|---|
| Local-only API binding | Verified |
| Database internal network | Configured |
| Persistent database volume | Configured |
| `.env` excluded from Git | Verified previously |
| Authentication/authorization | Not implemented |
| Production secret management | Not implemented |
| Prompt-injection evaluation | Not verified |
| Clinical human oversight | Required operational constraint |

## 9. Final Security Assessment

The current deployment is intended for local development and controlled research demonstrations.

It must not be represented as a production-secured, authenticated, or clinically validated platform.