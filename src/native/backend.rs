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

    // Route llama.cpp log lines into the `log` crate so standard level filtering
    // applies (llama.cpp's default prints everything, including DEBUG, to stderr).
    // Failure is non-fatal: the default stderr logging then stays in place.
    if let Err(e) = route_native_logs() {
        log::warn!("failed to route llama.cpp logs into the log crate: {e}");
    }
    
    // Store in the OnceLock (this should always succeed since we hold the lock)
    GLOBAL_BACKEND.set(backend)
        .map_err(|_| ErhLlmError::NativeError("Backend already initialized".to_string()))?;
    
    Ok(GLOBAL_BACKEND.get().unwrap())
}

/// Check if the global llama.cpp backend has been initialized.
///
/// # Returns
/// `true` if the backend has been initialized, `false` otherwise.
pub fn is_backend_initialized() -> bool {
    GLOBAL_BACKEND.get().is_some()
}

/// State shared with the llama.cpp log callback (called from C).
struct LogRouterState {
    /// Level of the last non-CONT line; CONT fragments are emitted at this level.
    last_level: Option<llama_cpp_sys_2::ggml_log_level>,
}

static LOG_ROUTER: Mutex<Option<LogRouterState>> = Mutex::new(None);

/// Maps a llama.cpp log line to the `log` crate.
///
/// llama.cpp's default callback prints everything (including DEBUG) straight to
/// stderr, bypassing Rust logging; per-context traces like
/// `set_abort_callback: call` then spam every embedding call. Routing through the
/// `log` crate (target `llama_cpp`) makes standard level filtering apply: DEBUG
/// lines vanish at the default INFO level, INFO model-load banners stay visible.
///
/// `GGML_LOG_LEVEL_CONT` fragments continue the previous line and are emitted
/// at that line's level.
unsafe extern "C" fn routed_log_callback(
    level: llama_cpp_sys_2::ggml_log_level,
    text: *const std::os::raw::c_char,
    _user_data: *mut std::os::raw::c_void,
) {
    let text = text_str(text);

    let emit_at = if level == llama_cpp_sys_2::GGML_LOG_LEVEL_CONT {
        LOG_ROUTER
            .lock()
            .ok()
            .and_then(|g| g.as_ref().and_then(|s| s.last_level))
    } else {
        Some(level)
    };

    if let Some(at) = emit_at {
        match at {
            llama_cpp_sys_2::GGML_LOG_LEVEL_ERROR => log::error!(target: "llama_cpp", "{}", text),
            llama_cpp_sys_2::GGML_LOG_LEVEL_WARN => log::warn!(target: "llama_cpp", "{}", text),
            llama_cpp_sys_2::GGML_LOG_LEVEL_INFO => log::info!(target: "llama_cpp", "{}", text),
            // NONE has no log-crate equivalent; treat DEBUG and anything else as debug.
            _ => log::debug!(target: "llama_cpp", "{}", text),
        };
    }

    if level != llama_cpp_sys_2::GGML_LOG_LEVEL_CONT {
        if let Ok(mut guard) = LOG_ROUTER.lock() {
            if let Some(state) = guard.as_mut() {
                state.last_level = Some(level);
            }
        }
    }
}

/// Extracts the log text from the C string pointer, or a fallback.
///
/// # Arguments
/// * `text` - Pointer to the C-string log line from llama.cpp.
///
/// # Returns
/// The log line as a Rust `String`, or `"<invalid log text>"` if the pointer is null.
unsafe fn text_str(text: *const std::os::raw::c_char) -> String {
    if text.is_null() {
        return "<invalid log text>".to_string();
    }
    std::ffi::CStr::from_ptr(text).to_string_lossy().into_owned()
}

/// Routes llama.cpp log output into the `log` crate (target `llama_cpp`) so that
/// standard level filtering applies: llama.cpp DEBUG chatter (e.g. per-context
/// `set_abort_callback: call`) is silenced at the default INFO level, while
/// INFO model-load banners, warnings and errors stay visible. Without this,
/// llama.cpp prints everything to stderr regardless of the Rust logger.
///
/// Called automatically after backend initialization; safe to call again to
/// re-install the router after something else replaced the callback.
///
/// # Returns
/// `Ok(())` on success, or `ErhLlmError::NativeError` if the router state mutex
/// is poisoned.
pub fn route_native_logs() -> Result<(), ErhLlmError> {
    let mut guard = LOG_ROUTER
        .lock()
        .map_err(|e| ErhLlmError::NativeError(format!("log router mutex poisoned: {e}")))?;
    *guard = Some(LogRouterState { last_level: None });

    unsafe {
        llama_cpp_sys_2::llama_log_set(
            Some(routed_log_callback),
            std::ptr::null_mut(),
        );
        llama_cpp_sys_2::ggml_log_set(
            Some(routed_log_callback),
            std::ptr::null_mut(),
        );
    }
    Ok(())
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