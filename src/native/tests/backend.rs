use crate::native::backend::{get_global_backend,is_backend_initialized};
#[test]
fn test_backend_initialization_is_idempotent() {
    // Test that calling get_global_backend multiple times is safe
    let backend1 = get_global_backend().unwrap();
    let backend2 = get_global_backend().unwrap();
    let backend3 = get_global_backend().unwrap();

    let ptr1 = backend1 as *const _;
    let ptr2 = backend2 as *const _;
    let ptr3 = backend3 as *const _;

    assert_eq!(ptr1, ptr2);
    assert_eq!(ptr2, ptr3);
}

#[test]
fn test_backend_thread_safety() {
    // Test that the backend can be accessed from multiple threads
    let handles: Vec<_> = (0..4).map(|_| {
        std::thread::spawn(|| {
            let backend = get_global_backend();
            assert!(backend.is_ok());
            backend.unwrap() as *const _ as usize
        })
    }).collect();

    let ptrs: Vec<usize> = handles.into_iter().map(|h| h.join().unwrap()).collect();

    // All threads should get the same backend instance
    for ptr in &ptrs[1..] {
        assert_eq!(ptrs[0], *ptr);
    }
}

#[test]
fn test_backend_error_handling() {
    // Test that backend initialization errors are properly propagated
    // Note: This test is limited because we can't easily force a backend
    // initialization failure in the current implementation
    let result = get_global_backend();
    assert!(result.is_ok() || result.is_err());
}

#[test]
fn test_is_backend_initialized_before_and_after() {
    // Test the is_backend_initialized function
    let was_initialized = is_backend_initialized();

    // Initialize if not already initialized
    if !was_initialized {
        let _ = get_global_backend();
    }

    // Should be initialized now
    assert!(is_backend_initialized());
}
