//! Global llama.cpp backend management
//!
//! This module provides a globally shared llama.cpp backend instance that can be
//! safely initialized once and reused across all model instances. This prevents
//! the `BackendAlreadyInitialized` error that occurs when multiple components
//! try to initialize the backend independently.

use std::sync::{OnceLock, Mutex};

use crate::errors::ErhLlmError;

/// Global llama.cpp backend instance.
///
/// This is initialized once on first access and then reused for all subsequent
/// model and embedding provider instances.
static GLOBAL_BACKEND: OnceLock<llama_cpp_2::llama_backend::LlamaBackend> = OnceLock::new();

/// Mutex to ensure only one thread attempts initialization at a time.
static INIT_LOCK: Mutex<()> = Mutex::new(());

/// Initialize and return a reference to the global llama.cpp backend.
///
/// This function is thread-safe and will only initialize the backend once,
/// no matter how many times it's called. Subsequent calls return a reference
/// to the same backend instance.
///
/// # Returns
/// A static reference to the global `LlamaBackend` or an error if initialization fails.
///
/// # Errors
/// Returns `ErhLlmError::NativeError` if the backend fails to initialize.
pub fn get_global_backend() -> Result<&'static llama_cpp_2::llama_backend::LlamaBackend, ErhLlmError> {
    // Fast path: if already initialized, return it
    if let Some(backend) = GLOBAL_BACKEND.get() {
        return Ok(backend);
    }

    // Slow path: need to initialize
    let _guard = INIT_LOCK.lock().unwrap();
    
    // Check again in case another thread initialized while we were waiting
    if let Some(backend) = GLOBAL_BACKEND.get() {
        return Ok(backend);
    }

    // Actually initialize
    let backend = llama_cpp_2::llama_backend::LlamaBackend::init()
        .map_err(|e| ErhLlmError::NativeError(e.to_string()))?;
    
    // Store in the OnceLock (this should always succeed since we hold the lock)
    GLOBAL_BACKEND.set(backend)
        .map_err(|_| ErhLlmError::NativeError("Backend already initialized".to_string()))?;
    
    Ok(GLOBAL_BACKEND.get().unwrap())
}

/// Check if the global backend has been initialized.
///
/// # Returns
/// `true` if the backend has been initialized, `false` otherwise.
pub fn is_backend_initialized() -> bool {
    GLOBAL_BACKEND.get().is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_global_backend_singleton() {
        // First call initializes the backend
        let backend1 = get_global_backend();
        assert!(backend1.is_ok());
        assert!(is_backend_initialized());

        // Second call returns the same backend
        let backend2 = get_global_backend();
        assert!(backend2.is_ok());

        // Verify they point to the same instance
        let ptr1 = backend1.unwrap() as *const _;
        let ptr2 = backend2.unwrap() as *const _;
        assert_eq!(ptr1, ptr2);
    }

    #[test]
    fn test_is_backend_initialized() {
        // This test may fail if run after other tests that initialize the backend,
        // but demonstrates the intended behavior
        let _ = get_global_backend();
        assert!(is_backend_initialized());
    }
}