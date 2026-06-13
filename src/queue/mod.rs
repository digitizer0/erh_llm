//! Queue system for managing LLM model access
//!
//! This module provides a provider-agnostic query queue system that ensures
//! proper resource management for LLM models, particularly for native providers
//! that have strict GPU/CPU resource constraints.
//!
//! Note: QueueManager is properly exported and available for use.

#[cfg(feature = "native")]
pub mod native_queue;
pub mod queue_manager;
pub mod query_router;
pub mod rate_limited_queue;
pub mod types;
pub mod operation;

#[cfg(test)]
pub mod tests;

#[cfg(feature = "native")]
pub use native_queue::NativeQueue;
#[cfg(feature = "native")]
pub use native_queue::NativeQueueConfig;
#[cfg(feature = "native")]
pub use native_queue::QueueableOperation;
pub use queue_manager::QueueManager;
pub use query_router::QueryRouter;
pub use rate_limited_queue::{RateLimitedQueue, RateLimitConfig};
pub use types::*;
pub use operation::LlmQueryOperation;
