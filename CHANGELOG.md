# Changelog

## 0.1.0 — 2026-03-28

Initial release.

- `PrivacyLLM` — wrap any LangChain LLM with automatic PII sanitization and rehydration
- `AsyncPrivacyLLM` — async version for async LangChain operations
- `PrivacyCallbackHandler` — monitor PII detection events across chain executions (stats tracking, entity counts, latency)
- Custom entity type filtering
- Configurable auto-rehydration (on by default)
