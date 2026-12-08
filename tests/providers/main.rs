//! Live provider harness: Native, Ollama, Mistral, Anthropic and OpenAI-compatible.
//!
//! Every test talks to the REAL backend - nothing is mocked. A backend with no
//! configuration is skipped (loudly) unless `ERH_TEST_REQUIRE_ALL` is set, in
//! which case it fails. See `TESTING.md` and `scripts/test-providers.sh`.
//!
//! * `query_suite`    - one contract through `Query`, per backend (what Ullabella uses)
//! * `provider_suite` - the `LlmProvider` trait contract for Ollama/Mistral/Anthropic/OpenAI
//! * `errors`         - typed, panic-free failures (no keys needed)
//! * `coexistence`    - all five in one build and one process

mod common;
mod coexistence;
mod errors;
mod provider_suite;
mod query_suite;
