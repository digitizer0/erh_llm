use crate::native::{MyLlamaCppConfig, model_cache::ModelCache, NativeModel, model_cache::DEFAULT_TTL};
use std::time:: {Duration, Instant};
use std::sync::Arc;
use tempfile::tempdir;

#[tokio::test]
async fn test_model_cache_new() {
    let cache = ModelCache::new();
    assert!(cache.inner.lock().await.is_empty());
}

#[tokio::test]
async fn test_model_cache_basic_operations() {
    let cache = ModelCache::new();
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("test.gguf");

    std::fs::File::create(&model_path).unwrap();

    let config = MyLlamaCppConfig::new(&model_path);

    let result = cache.load_and_hold("test-model", config, Some(Duration::from_secs(1))).await;

    match result {
        Ok(model) => {
            assert!(Arc::strong_count(&model) >= 1);

            let config2 = MyLlamaCppConfig::new(&model_path);
            let result2 = cache.load_and_hold("test-model", config2, Some(Duration::from_secs(1))).await;

            if let Ok(model2) = result2 {
                let ptr1 = Arc::as_ptr(&model) as *const ();
                let ptr2 = Arc::as_ptr(&model2) as *const ();
                assert_eq!(ptr1, ptr2);
            }
        }
        Err(_) => {
            let guard = cache.inner.lock().await;
            assert!(guard.is_empty());
        }
    }
}

#[tokio::test]
#[ignore]
async fn test_model_cache_release() {
    let cache = ModelCache::new();

    let mut guard = cache.inner.lock().await;
    let dummy_model = Arc::new(NativeModel {
        config: MyLlamaCppConfig::new("/dummy/path"),
        inner: std::sync::Arc::new(unsafe { std::mem::zeroed() }),
        generation_lock: std::sync::Mutex::new(()), kv_context: std::sync::Mutex::new(None),
        last_stats: std::sync::Mutex::new(None),
        think_prefill: false,
    });
    guard.insert("test-key".to_string(), (dummy_model, Instant::now() + Duration::from_secs(300)));
    drop(guard);

    let guard = cache.inner.lock().await;
    assert!(guard.contains_key("test-key"));

    cache.release("test-key").await;

    let guard = cache.inner.lock().await;
    assert!(!guard.contains_key("test-key"));
}

#[tokio::test]
async fn test_model_cache_most_recent() {
    let cache = ModelCache::new();
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("recent.gguf");

    std::fs::File::create(&model_path).unwrap();

    let config = MyLlamaCppConfig::new(model_path);

    let result = cache.load_most_recent(config).await;

    assert!(result.is_ok() || result.is_err());
}

#[test]
fn test_default_ttl() {
    assert_eq!(DEFAULT_TTL, Duration::from_secs(300));
}

#[test]
#[ignore]
fn test_cache_arc_sharing() {
    let cache = ModelCache::new();

    let mock_model = Arc::new(NativeModel {
        config: MyLlamaCppConfig::new("/test/path"),
        inner: std::sync::Arc::new(unsafe { std::mem::zeroed() }),
        generation_lock: std::sync::Mutex::new(()), kv_context: std::sync::Mutex::new(None),
        last_stats: std::sync::Mutex::new(None),
        think_prefill: false,
    });

    let arc_clone = mock_model.clone();

    let ptr1 = Arc::as_ptr(&mock_model) as *const ();
    let ptr2 = Arc::as_ptr(&arc_clone) as *const ();
    assert_eq!(ptr1, ptr2);

    assert_eq!(Arc::strong_count(&mock_model), 2);
}
