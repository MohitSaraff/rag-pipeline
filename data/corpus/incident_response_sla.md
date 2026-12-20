# Incident Response and SLA Handbook

## Severity Classification and Response Times

On-call engineers classify production incidents into four severity tiers based on customer blast radius:

- **SEV-1 (Critical Outage)**: Complete service unavailability or data loss affecting more than 25% of tenants. On-call acknowledgement SLA is **5 minutes** via PagerDuty, with status page updates every **15 minutes**.
- **SEV-2 (Major Degradation)**: Core API latency above SLO or partial regional outage affecting 5%–25% of tenants. Acknowledgement SLA is **15 minutes**, with updates every **30 minutes**.
- **SEV-3 (Minor Issue)**: Non-critical feature impairment or single-tenant bug with a documented workaround. Acknowledgement SLA is **4 business hours**.
- **SEV-4 (Low / Cosmetic)**: UI glitch or documentation defect tracked in the normal sprint backlog.

## Service Level Objectives (SLOs)

The RAG search platform maintains the following monthly production SLOs:
- **Availability**: 99.95% uptime (maximum 21.6 minutes of unscheduled downtime per 30-day window).
- **Latency**: P95 query latency under **300ms** and P99 query latency under **650ms** excluding external LLM token streaming time.
- **Ingestion Freshness**: 99% of uploaded documents searchable within **30 seconds** of `/ingest` returning HTTP 200.

## Postmortem Policy

Every SEV-1 and SEV-2 incident requires a blameless postmortem published in Notion within **48 hours** of resolution. Postmortems must include a UTC timeline, root cause analysis using the 5 Whys, detection gap assessment, and at least two prioritized corrective action items with assigned owners and due dates.
