use std::{collections::HashMap, sync::Arc, time::{Duration, Instant}};
use tokio::{sync::Mutex, task, time::sleep};

use crate::errors::Result;

use crate::native::{MyLlamaCppConfig, NativeModel};

/// Default time-to-live for cached models: 5 minutes (matching ollama's default)
pub const DEFAULT_TTL: Duration = Duration::from_secs(300);

/// A small async TTL cache for keeping loaded `NativeModel` instances alive
/// (for example to retain GPU memory) for a limited time.
pub struct ModelCache {
    pub inner: Arc<Mutex<HashMap<String, (Arc<NativeModel>, Instant)>>>,
}

impl ModelCache {
    /// Create a new, empty cache.
    pub fn new() -> Self {
        Self { inner: Arc::new(Mutex::new(HashMap::new())) }
    }

    /// Load a model (if not already present) and keep it in the cache for at least `ttl`.
    /// Returns an `Arc<NativeModel>` the caller can clone to extend lifetime beyond `ttl`.
    /// If `ttl` is `None`, `DEFAULT_TTL` is used.
    pub async fn load_and_hold(
        &self,
        key: impl Into<String>,
        config: MyLlamaCppConfig,
        ttl: Option<Duration>,
    ) -> Result<Arc<NativeModel>> {
        let key = key.into();
        let ttl = ttl.unwrap_or(DEFAULT_TTL);

        // Fast path: return existing model and extend expiry
        {
            let mut guard = self.inner.lock().await;
            if let Some((model, expiry)) = guard.get_mut(&key) {
                *expiry = Instant::now() + ttl;
                return Ok(model.clone());
            }
        }

        // Load model in a blocking thread if the loader is synchronous
        let loaded = task::spawn_blocking(move || NativeModel::load(config))
            .await
            .map_err(|e| crate::errors::ErhLlmError::Unknown(e.to_string()))?
            .map_err(|e| e)?;

        let arc = Arc::new(loaded);

        // Insert into cache with expiry
        {
            let mut guard = self.inner.lock().await;
            guard.insert(key.clone(), (arc.clone(), Instant::now() + ttl));
        }

        // Spawn a cleanup task that will remove the cache entry after ttl
        // only if the cache is the sole owner (strong_count == 1) and the
        // expiry has passed. This avoids dropping models still in use elsewhere.
        let inner = self.inner.clone();
        tokio::spawn(async move {
            sleep(ttl).await;
            let mut guard = inner.lock().await;
            if let Some((m, expiry)) = guard.get(&key) {
                if Instant::now() >= *expiry && Arc::strong_count(m) == 1 {
                    guard.remove(&key);
                }
            }
        });

        Ok(arc)
    }

    /// Convenience helper to mark a model as the "most-recent" model and keep
    /// it alive for the default TTL (5 minutes). This mirrors ollama's default.
    pub async fn load_most_recent(&self, config: MyLlamaCppConfig) -> Result<Arc<NativeModel>> {
        self.load_and_hold("most-recent", config, Some(DEFAULT_TTL)).await
    }

    /// Force-remove a cached model entry. If other `Arc` holders exist the
    /// underlying model will not be dropped until those are released.
    pub async fn release(&self, key: &str) {
        let mut guard = self.inner.lock().await;
        guard.remove(key);
    }
}
