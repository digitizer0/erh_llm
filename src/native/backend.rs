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
    /// Level of the line being assembled; `GGML_LOG_LEVEL_CONT` fragments continue it.
    level: llama_cpp_sys_2::ggml_log_level,
    /// Text of the line received so far, up to its terminating newline.
    line: String,
}

static LOG_ROUTER: Mutex<LogRouterState> = Mutex::new(LogRouterState {
    level: llama_cpp_sys_2::GGML_LOG_LEVEL_DEBUG,
    line: String::new(),
});

/// The `log` crate level a llama.cpp level is reported at.
fn log_level(level: llama_cpp_sys_2::ggml_log_level) -> log::Level {
    match level {
        llama_cpp_sys_2::GGML_LOG_LEVEL_ERROR => log::Level::Error,
        llama_cpp_sys_2::GGML_LOG_LEVEL_WARN => log::Level::Warn,
        llama_cpp_sys_2::GGML_LOG_LEVEL_INFO => log::Level::Info,
        // NONE has no log-crate equivalent; treat DEBUG and anything else as debug.
        _ => log::Level::Debug,
    }
}

/// Appends `text` to the line being assembled and takes out every completed line.
///
/// # Arguments
/// * `line` – the unfinished line so far; left holding what follows the last newline.
/// * `text` – the newly received fragment.
///
/// # Returns
/// The completed lines without their line endings; blank lines are skipped.
fn take_lines(line: &mut String, text: &str) -> Vec<String> {
    line.push_str(text);
    let mut done = Vec::new();
    while let Some(end) = line.find('\n') {
        let finished: String = line.drain(..=end).collect();
        let finished = finished.trim_end();
        if !finished.is_empty() {
            done.push(finished.to_string());
        }
    }
    done
}

/// Maps llama.cpp log output to the `log` crate, one record per line.
///
/// llama.cpp's default callback prints everything (including DEBUG) straight to
/// stderr, bypassing Rust logging; per-context traces like
/// `set_abort_callback: call` then spam every embedding call. Routing through the
/// `log` crate (target `llama_cpp`) makes standard level filtering apply: DEBUG
/// lines vanish at the default INFO level, INFO model-load banners stay visible.
///
/// llama.cpp sends text in pieces: a message carries its own trailing newline, and
/// `GGML_LOG_LEVEL_CONT` fragments (progress dots, list items) continue the line
/// started by the previous message. Pieces are collected until the newline and
/// logged as one record, at the level of the message that started the line.
unsafe extern "C" fn routed_log_callback(
    level: llama_cpp_sys_2::ggml_log_level,
    text: *const std::os::raw::c_char,
    _user_data: *mut std::os::raw::c_void,
) {
    if text.is_null() {
        return;
    }
    // SAFETY: llama.cpp passes a NUL-terminated string that stays valid for this call.
    let text = unsafe { std::ffi::CStr::from_ptr(text) };

    // A panic must not unwind into llama.cpp's C++ frames.
    let _ = std::panic::catch_unwind(|| {
        let mut state = LOG_ROUTER.lock().unwrap_or_else(|p| p.into_inner());
        if level != llama_cpp_sys_2::GGML_LOG_LEVEL_CONT {
            // A new message: whatever the previous one left unterminated is a line too.
            let unfinished = std::mem::take(&mut state.line);
            let unfinished = unfinished.trim_end();
            if !unfinished.is_empty() {
                log::log!(target: "llama_cpp", log_level(state.level), "{unfinished}");
            }
            state.level = level;
        }
        let at = log_level(state.level);
        // Filtered-out lines (llama.cpp's DEBUG chatter) are not even copied.
        if !log::log_enabled!(target: "llama_cpp", at) {
            return;
        }
        for line in take_lines(&mut state.line, &text.to_string_lossy()) {
            log::log!(target: "llama_cpp", at, "{line}");
        }
    });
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
/// Always `Ok(())`; the `Result` is kept for callers written against earlier versions.
pub fn route_native_logs() -> Result<(), ErhLlmError> {
    {
        let mut state = LOG_ROUTER.lock().unwrap_or_else(|p| p.into_inner());
        state.line.clear();
        state.level = llama_cpp_sys_2::GGML_LOG_LEVEL_DEBUG;
    }

    // SAFETY: the callback is a plain function that lives for the whole program and
    // takes no user data.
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

    /// Fragments are joined into whole lines; line endings and blank lines are dropped.
    #[test]
    fn fragments_become_whole_lines() {
        let mut line = String::new();
        assert!(take_lines(&mut line, "load_tensors: ").is_empty());
        assert!(take_lines(&mut line, "..").is_empty());
        assert_eq!(take_lines(&mut line, ".\n"), vec!["load_tensors: ..."]);
        assert_eq!(take_lines(&mut line, "one\r\n\ntwo\nthr"), vec!["one", "two"]);
        assert_eq!(line, "thr");
    }

    /// llama.cpp levels map to the matching `log` levels; unknown ones to debug.
    #[test]
    fn levels_are_mapped() {
        assert_eq!(log_level(llama_cpp_sys_2::GGML_LOG_LEVEL_ERROR), log::Level::Error);
        assert_eq!(log_level(llama_cpp_sys_2::GGML_LOG_LEVEL_WARN), log::Level::Warn);
        assert_eq!(log_level(llama_cpp_sys_2::GGML_LOG_LEVEL_INFO), log::Level::Info);
        assert_eq!(log_level(llama_cpp_sys_2::GGML_LOG_LEVEL_NONE), log::Level::Debug);
    }

    #[test]
    fn test_is_backend_initialized() {
        // This test may fail if run after other tests that initialize the backend,
        // but demonstrates the intended behavior
        let _ = get_global_backend();
        assert!(is_backend_initialized());
    }
}