//! Queue system for managing LLM model access
//!
//! This module provides a provider-agnostic query queue system that ensures
//! proper resource management for LLM models, particularly for native providers
//! that have strict GPU/CPU resource constraints.

pub mod native_queue;
pub mod queue_manager;
pub mod types;
pub mod operation;

pub use native_queue::NativeQueue;
pub use native_queue::NativeQueueConfig;
pub use native_queue::QueueableOperation;
pub use queue_manager::QueueManager;
pub use types::*;
pub use operation::LlmQueryOperation;
