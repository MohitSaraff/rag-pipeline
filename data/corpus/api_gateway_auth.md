# Acme Cloud API Authentication and Rate Limits

## OAuth2 and API Key Authentication

All production requests to the Acme Cloud API (`https://api.acmecloud.internal/v2`) must authenticate using either a short-lived OAuth2 Bearer JWT or a scoped service API key passed in the `Authorization: Bearer <token>` header.

- OAuth2 access tokens expire after **15 minutes** and must be refreshed using the `/oauth/token` endpoint with PKCE enabled.
- Service API keys use the prefix `ak_live_` for production and `ak_test_` for staging.
- API keys must be rotated every **90 days**. Keys older than 90 days trigger warning header `X-Key-Rotation-Due: true` for 14 days before automatic revocation.

## Token Scopes

Every token is issued with least-privilege scopes:
- `docs:read` — read-only access to indexed knowledge bases and search endpoints.
- `docs:write` — upload, re-index, or delete documents via `/ingest`.
- `admin:audit` — export security audit logs and inspect tenant rate-limit quotas.

## Rate Limiting and Error Codes

Requests are metered using a distributed Redis sliding-window limiter keyed by `tenant_id` and `api_key_id`:

- **Standard tier**: 120 requests per minute with a burst allowance of 30 requests per 10 seconds.
- **Enterprise tier**: 1,200 requests per minute with dedicated burst queues.
- When a client exceeds its quota, the gateway returns HTTP **429 Too Many Requests** with error code `ERR_RATE_429` and a `Retry-After` header indicating seconds until the next slot opens.
- Clients must implement exponential backoff with full jitter starting at 250ms, capped at 16 seconds, for up to 5 retry attempts.
