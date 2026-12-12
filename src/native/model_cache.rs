use std::{collections::HashMap, future::Future, sync::Arc, time::{Duration, Instant}};
use tokio::{sync::Mutex, task, time::sleep};

use crate::errors::Result;

use crate::native::{MyLlamaCppConfig, NativeModel};

/// Default time-to-live for cached models: 5 minutes (matching ollama's default)
pub const DEFAULT_TTL: Duration = Duration::from_secs(300);

/// How often a load that replaces a stale value re-checks whether the old value
/// has been released by its last user.
const RELEASE_POLL: Duration = Duration::from_millis(50);

/// A small async TTL cache with single-flight loading.
///
/// Concurrent misses for the same key wait for one load instead of each loading
/// its own copy (a second copy of a GGUF model does not fit next to the first on
/// a 12 GB card). A load runs in its own task: it finishes and is cached even when
/// the caller that started it goes away, so an abandoned request cannot lead to a
/// second load running next to the first. Entries expire `ttl` after their last use
/// and are dropped only when no caller holds the value any more.
///
/// With [`TtlCache::with_max_entries`] the cache also bounds how many values exist at
/// once: before a new one is loaded, the idle value closest to expiry is dropped.
pub struct TtlCache<T> {
    /// Cached values with their expiry instant.
    pub inner: Arc<Mutex<HashMap<String, (Arc<T>, Instant)>>>,
    /// Per-key load locks: held while a value for that key is being loaded.
    loading: Arc<Mutex<HashMap<String, Arc<Mutex<()>>>>>,
    /// Most values held at once; `0` means no limit.
    max_entries: usize,
    /// Held from making room until the new value is cached, so that loads for
    /// different keys cannot each count the same free slot. Unused without a limit.
    capacity: Arc<Mutex<()>>,
}

/// Cache of loaded native models, keyed by model path.
pub type ModelCache = TtlCache<NativeModel>;

impl<T: Send + Sync + 'static> Default for TtlCache<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Send + Sync + 'static> TtlCache<T> {
    /// Create a new, empty cache.
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(HashMap::new())),
            loading: Arc::new(Mutex::new(HashMap::new())),
            max_entries: 0,
            capacity: Arc::new(Mutex::new(())),
        }
    }

    /// Limits how many values the cache holds at once.
    ///
    /// When a load would exceed the limit, idle values (held by no caller) are dropped
    /// first, the one closest to expiry going first, even if their TTL has not run out.
    /// If every value is in use the load waits until one is released, so a caller that
    /// holds one value while requesting another can wait forever at a limit of `1`.
    ///
    /// For models this bounds VRAM use: with a limit of `1`, switching model unloads
    /// the previous one before the next is loaded.
    ///
    /// # Arguments
    /// * `max` – most values held at once; `0` (the default) means no limit.
    pub fn with_max_entries(mut self, max: usize) -> Self {
        self.max_entries = max;
        self
    }

    /// Drops idle values until there is room for one more, waiting for a value to be
    /// released when all of them are in use.
    ///
    /// Only called with a limit set and the `capacity` lock held.
    async fn make_room(&self) {
        let mut warned = false;
        loop {
            {
                let mut guard = self.inner.lock().await;
                if guard.len() < self.max_entries {
                    return;
                }
                // Only the cache itself holds an idle value. Checked under the map
                // lock, which `hit` needs to hand out another reference.
                let idle = guard
                    .iter()
                    .filter(|(_, (value, _))| Arc::strong_count(value) == 1)
                    .min_by_key(|(_, (_, expiry))| *expiry)
                    .map(|(key, _)| key.clone());
                if let Some(key) = idle {
                    log::info!("Cache limit of {} reached: unloading idle {key:?}", self.max_entries);
                    let evicted = guard.remove(&key);
                    drop(guard);
                    drop(evicted);
                    continue;
                }
            }
            if !warned {
                log::warn!(
                    "Cache limit of {} reached and every entry is in use: waiting for one to be released",
                    self.max_entries
                );
                warned = true;
            }
            sleep(RELEASE_POLL).await;
        }
    }

    /// Returns the cached value for `key`, extending its expiry, if present and valid.
    ///
    /// # Arguments
    /// * `key`   – cache key.
    /// * `ttl`   – new time-to-live counted from now.
    /// * `valid` – whether the cached value still fits the caller's request.
    async fn hit(&self, key: &str, ttl: Duration, valid: &impl Fn(&T) -> bool) -> Option<Arc<T>> {
        let mut guard = self.inner.lock().await;
        let (value, expiry) = guard.get_mut(key)?;
        if !valid(value) {
            return None;
        }
        *expiry = Instant::now() + ttl;
        Some(value.clone())
    }

    /// Returns the cached value for `key` or loads it exactly once.
    ///
    /// # Arguments
    /// * `key`    – cache key.
    /// * `ttl`    – time-to-live after the last use.
    /// * `loader` – produces the value on a miss; only one loader per key runs at a
    ///   time, and waiters re-check the cache before running their own. A failed load
    ///   caches nothing, so the next caller retries.
    ///
    /// # Errors
    /// Whatever `loader` returns.
    pub async fn get_or_load<F, Fut>(&self, key: &str, ttl: Duration, loader: F) -> Result<Arc<T>>
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = Result<T>> + Send + 'static,
    {
        self.get_or_reload(key, ttl, |_| true, loader).await
    }

    /// Like [`Self::get_or_load`], but a cached value that `valid` rejects is replaced.
    ///
    /// The stale value is removed from the cache first and the loader only runs once
    /// its last user has released it, so the old and the new value never exist side by
    /// side (two copies of a model do not fit in VRAM).
    ///
    /// # Arguments
    /// * `key`    – cache key.
    /// * `ttl`    – time-to-live after the last use.
    /// * `valid`  – whether a cached value still fits this request.
    /// * `loader` – produces the value on a miss or after a stale value was dropped.
    ///
    /// # Errors
    /// Whatever `loader` returns, or [`ErhLlmError::Unknown`] when the load task panicked.
    ///
    /// [`ErhLlmError::Unknown`]: crate::errors::ErhLlmError::Unknown
    pub async fn get_or_reload<V, F, Fut>(
        &self,
        key: &str,
        ttl: Duration,
        valid: V,
        loader: F,
    ) -> Result<Arc<T>>
    where
        V: Fn(&T) -> bool + Send + Sync + 'static,
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = Result<T>> + Send + 'static,
    {
        if let Some(v) = self.hit(key, ttl, &valid).await {
            return Ok(v);
        }

        // The load runs detached from this caller. If the caller is dropped (request
        // timeout, client gone) the load still completes, keeps the key locked until
        // then and caches its result, so the next request waits for it instead of
        // starting a second load while the first is still filling VRAM.
        let shared = Self {
            inner: self.inner.clone(),
            loading: self.loading.clone(),
            max_entries: self.max_entries,
            capacity: self.capacity.clone(),
        };
        let load = shared.load(key.to_string(), ttl, valid, loader);
        match tokio::runtime::Handle::try_current() {
            Ok(runtime) => runtime
                .spawn(load)
                .await
                .map_err(|e| crate::errors::ErhLlmError::Unknown(format!("load task failed: {e}")))?,
            Err(_) => load.await,
        }
    }

    /// The miss path of [`Self::get_or_reload`]: loads the value under the key's lock.
    ///
    /// # Arguments
    /// As for [`Self::get_or_reload`]; `self` is a handle sharing the cache's state.
    ///
    /// # Errors
    /// Whatever `loader` returns.
    async fn load<V, F, Fut>(self, key: String, ttl: Duration, valid: V, loader: F) -> Result<Arc<T>>
    where
        V: Fn(&T) -> bool,
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<T>>,
    {
        let key = key.as_str();
        let key_lock = {
            let mut loading = self.loading.lock().await;
            loading.entry(key.to_string()).or_insert_with(|| Arc::new(Mutex::new(()))).clone()
        };
        let _loading = key_lock.lock().await;

        // Another caller may have finished loading while we waited for the key lock.
        if let Some(v) = self.hit(key, ttl, &valid).await {
            return Ok(v);
        }

        // Still cached means it was rejected as stale: drop it and wait until nobody
        // uses it any more before loading its replacement.
        let stale = self.inner.lock().await.remove(key).map(|(value, _)| value);
        if let Some(stale) = stale {
            let released = Arc::downgrade(&stale);
            drop(stale);
            while released.strong_count() > 0 {
                sleep(RELEASE_POLL).await;
            }
        }

        // With a limit, make room first and keep other keys' loads out until this
        // value is cached.
        let _capacity = if self.max_entries > 0 {
            let held = self.capacity.lock().await;
            self.make_room().await;
            Some(held)
        } else {
            None
        };

        let value = Arc::new(loader().await?);
        self.inner.lock().await.insert(key.to_string(), (value.clone(), Instant::now() + ttl));
        self.spawn_expiry(key.to_string(), Arc::downgrade(&value), ttl);
        Ok(value)
    }

    /// Spawns the task that evicts `key` once it has been idle for `ttl`.
    ///
    /// The task re-arms itself while the entry is being used (expiry extended) or
    /// still held by a caller, and exits when the entry was removed or replaced.
    ///
    /// # Arguments
    /// * `key`   – cache key.
    /// * `value` – the inserted value, used to detect replacement.
    /// * `ttl`   – idle time before eviction.
    fn spawn_expiry(&self, key: String, value: std::sync::Weak<T>, ttl: Duration) {
        let inner = self.inner.clone();
        let Ok(handle) = tokio::runtime::Handle::try_current() else { return };
        handle.spawn(async move {
            let mut wait = ttl;
            loop {
                sleep(wait).await;
                let mut guard = inner.lock().await;
                let Some((current, expiry)) = guard.get(&key) else { return };
                let same = value.upgrade().is_some_and(|v| Arc::ptr_eq(&v, current));
                if !same {
                    return;
                }
                let now = Instant::now();
                if now < *expiry {
                    wait = *expiry - now;
                } else if Arc::strong_count(current) == 1 {
                    guard.remove(&key);
                    return;
                } else {
                    wait = ttl;
                }
            }
        });
    }

    /// Force-remove a cached entry. If other `Arc` holders exist the underlying
    /// value will not be dropped until those are released.
    pub async fn release(&self, key: &str) {
        let mut guard = self.inner.lock().await;
        guard.remove(key);
    }
}

impl ModelCache {
    /// Load a model (if not already present) and keep it in the cache for at least `ttl`.
    /// Returns an `Arc<NativeModel>` the caller can clone to extend lifetime beyond `ttl`.
    /// If `ttl` is `None`, `DEFAULT_TTL` is used. Concurrent calls for the same key load
    /// the model once.
    ///
    /// A cached model that was loaded with different load-time settings (see
    /// [`MyLlamaCppConfig::same_load_settings`]) is unloaded and loaded again with
    /// `config`, once any generation still running on it has finished.
    pub async fn load_and_hold(
        &self,
        key: impl Into<String>,
        config: MyLlamaCppConfig,
        ttl: Option<Duration>,
    ) -> Result<Arc<NativeModel>> {
        let key = key.into();
        let ttl = ttl.unwrap_or(DEFAULT_TTL);
        let wanted = config.clone();
        let fits = move |model: &NativeModel| {
            let same = model.config.same_load_settings(&wanted);
            if !same {
                log::info!(
                    "Reloading {:?}: load-time settings changed since it was cached",
                    wanted.model_path
                );
            }
            same
        };
        self.get_or_reload(&key, ttl, fits, || async move {
            // The loader is synchronous and slow: keep it off the runtime workers.
            task::spawn_blocking(move || NativeModel::load(config))
                .await
                .map_err(|e| crate::errors::ErhLlmError::Unknown(e.to_string()))?
        })
        .await
    }

    /// Convenience helper to mark a model as the "most-recent" model and keep
    /// it alive for the default TTL (5 minutes). This mirrors ollama's default.
    pub async fn load_most_recent(&self, config: MyLlamaCppConfig) -> Result<Arc<NativeModel>> {
        self.load_and_hold("most-recent", config, Some(DEFAULT_TTL)).await
    }
}

#[cfg(test)]
mod single_flight_tests {
    use super::TtlCache;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    /// Concurrent misses for one key run the loader once and share the value.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_misses_load_once() {
        let cache = Arc::new(TtlCache::<u32>::new());
        let loads = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let (cache, loads) = (cache.clone(), loads.clone());
            handles.push(tokio::spawn(async move {
                cache
                    .get_or_load("m", Duration::from_secs(60), || async move {
                        loads.fetch_add(1, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(50)).await;
                        Ok(7)
                    })
                    .await
                    .unwrap()
            }));
        }
        let values: Vec<Arc<u32>> =
            futures::future::join_all(handles).await.into_iter().map(|h| h.unwrap()).collect();
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert!(values.iter().all(|v| Arc::ptr_eq(v, &values[0])));
    }

    /// A failed load caches nothing; the next call loads again.
    #[tokio::test]
    async fn failed_load_is_retried() {
        let cache = TtlCache::<u32>::new();
        let r = cache
            .get_or_load("m", Duration::from_secs(60), || async {
                Err(crate::errors::ErhLlmError::Unknown("boom".into()))
            })
            .await;
        assert!(r.is_err());
        let v = cache.get_or_load("m", Duration::from_secs(60), || async { Ok(3) }).await.unwrap();
        assert_eq!(*v, 3);
    }

    /// A value the caller rejects is replaced, but only after its last user let go.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stale_value_is_replaced_after_release() {
        let cache = Arc::new(TtlCache::<u32>::new());
        let ttl = Duration::from_secs(60);
        let old = cache.get_or_load("m", ttl, || async { Ok(1) }).await.unwrap();

        let reloading = {
            let cache = cache.clone();
            tokio::spawn(async move {
                cache.get_or_reload("m", ttl, |v| *v == 2, || async { Ok(2) }).await.unwrap()
            })
        };
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(!reloading.is_finished(), "the reload must wait for the old value's user");

        drop(old);
        let new = tokio::time::timeout(Duration::from_secs(5), reloading).await.unwrap().unwrap();
        assert_eq!(*new, 2);
        // A matching request now hits the replacement without loading.
        let again = cache
            .get_or_reload("m", ttl, |v| *v == 2, || async { Ok(3) })
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&new, &again));
    }

    /// A load whose caller went away still finishes and is cached; the next caller
    /// gets that value instead of starting a second load.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn abandoned_load_completes_and_is_reused() {
        let cache = TtlCache::<u32>::new();
        let ttl = Duration::from_secs(60);
        let loads = Arc::new(AtomicUsize::new(0));
        let slow = |loads: Arc<AtomicUsize>| {
            move || async move {
                loads.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(200)).await;
                Ok(7)
            }
        };

        let abandoned = tokio::time::timeout(
            Duration::from_millis(30),
            cache.get_or_load("m", ttl, slow(loads.clone())),
        )
        .await;
        assert!(abandoned.is_err(), "the first caller must give up mid-load");

        let v = cache.get_or_load("m", ttl, slow(loads.clone())).await.unwrap();
        assert_eq!(*v, 7);
        assert_eq!(loads.load(Ordering::SeqCst), 1, "the abandoned load must be reused");
    }

    /// At the limit, the idle value closest to expiry makes way for a new one.
    #[tokio::test]
    async fn limit_evicts_the_idle_value_closest_to_expiry() {
        let cache = TtlCache::<u32>::new().with_max_entries(2);
        drop(cache.get_or_load("soon", Duration::from_secs(60), || async { Ok(1) }).await.unwrap());
        drop(cache.get_or_load("later", Duration::from_secs(600), || async { Ok(2) }).await.unwrap());
        drop(cache.get_or_load("new", Duration::from_secs(60), || async { Ok(3) }).await.unwrap());
        let guard = cache.inner.lock().await;
        assert_eq!(guard.len(), 2);
        assert!(!guard.contains_key("soon"));
        assert!(guard.contains_key("later") && guard.contains_key("new"));
    }

    /// A value in use is never dropped for the limit: the new load waits for it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn limit_waits_for_a_value_in_use() {
        let cache = Arc::new(TtlCache::<u32>::new().with_max_entries(1));
        let ttl = Duration::from_secs(60);
        let held = cache.get_or_load("a", ttl, || async { Ok(1) }).await.unwrap();

        let loading = {
            let cache = cache.clone();
            tokio::spawn(async move { cache.get_or_load("b", ttl, || async { Ok(2) }).await.unwrap() })
        };
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(!loading.is_finished(), "the load must wait while the only slot is in use");
        assert!(cache.inner.lock().await.contains_key("a"));

        drop(held);
        let b = tokio::time::timeout(Duration::from_secs(5), loading).await.unwrap().unwrap();
        assert_eq!(*b, 2);
        let guard = cache.inner.lock().await;
        assert_eq!(guard.len(), 1);
        assert!(guard.contains_key("b"));
    }

    /// An idle entry nobody holds is evicted after its TTL; a used one is kept.
    #[tokio::test]
    async fn idle_entry_expires() {
        let cache = TtlCache::<u32>::new();
        let ttl = Duration::from_millis(40);
        drop(cache.get_or_load("idle", ttl, || async { Ok(1) }).await.unwrap());
        let held = cache.get_or_load("held", ttl, || async { Ok(2) }).await.unwrap();
        tokio::time::sleep(Duration::from_millis(150)).await;
        let guard = cache.inner.lock().await;
        assert!(!guard.contains_key("idle"));
        assert!(guard.contains_key("held"));
        drop(held);
    }
}
