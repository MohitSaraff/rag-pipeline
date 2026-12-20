# Security Compliance and Data Governance

## Encryption Standards

Acme Cloud enforces defense-in-depth encryption for all customer documents, embeddings, and query logs:

- **In Transit**: TLS 1.3 is mandatory for all external ingress and mTLS (SPIFFE/SPIRE) is enforced for internal service-to-service traffic.
- **At Rest**: Customer documents and PostgreSQL volumes are encrypted with **AES-256-GCM** using AWS KMS envelope encryption. Data Encryption Keys (DEKs) are rotated automatically every **180 days**.

## SOC 2 Type II and Audit Retention

Acme Cloud maintains annual **SOC 2 Type II** and **ISO 27001** certifications audited by independent assessors.

- Immutable security audit logs (authentication events, document ingestion, deletion, and admin exports) are stored in write-once S3 buckets for **7 years** (2,555 days) to satisfy enterprise compliance contracts.
- Personally Identifiable Information (PII) must be redacted before query logs are shipped to observability backends. Raw document chunks are never emitted in application logs or OpenTelemetry span attributes.

## Secret Management

Application secrets and third-party LLM API keys (`OPENAI_API_KEY`, `COHERE_API_KEY`) are stored exclusively in HashiCorp Vault and injected at runtime via Kubernetes External Secrets Operator. Committing plaintext secrets to Git triggers a hard block via `gitleaks` pre-commit and CI hooks.
