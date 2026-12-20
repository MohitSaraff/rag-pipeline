# Production Deployment Runbook

## Canary Rollout Strategy

Acme Cloud services deploy to production using automated progressive canary rollouts managed by Argo Rollouts. Direct pushes to 100% production traffic are prohibited except for emergency SEV-1 security hotfixes approved by the VP of Engineering.

1. **Stage 1 (5% traffic)**: Enable feature flag `FF_CANARY_5PCT` and hold for **15 minutes** while Prometheus monitors error rate and latency.
2. **Stage 2 (25% traffic)**: Promote automatically if 5xx error rate remains below **0.2%** and P99 latency stays within 15% of the baseline. Hold for **20 minutes**.
3. **Stage 3 (100% traffic)**: Complete rollout and retain the previous ReplicaSet scaled to zero for 24 hours to allow instant rollback.

## Automated Rollback Triggers

The deployment controller aborts and rolls back immediately without human intervention if any of the following thresholds breach for two consecutive 60-second scrape windows:

- HTTP 5xx error rate exceeds **0.5%** on canary pods.
- P99 endpoint latency exceeds **450ms** on `/query` or **200ms** on `/health`.
- Container OOMKilled events exceed 1 pod within 5 minutes.
- Readiness probe failures occur on more than 20% of newly scheduled replicas.

## Manual Emergency Rollback

To manually revert a release, run:
```bash
kubectl argo rollouts undo rag-api -n production
```
After rollback completes, post the commit SHA, Grafana dashboard snapshot, and incident ticket ID in `#prod-deployments` within 10 minutes.
