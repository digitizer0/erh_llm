//! Token bucket shared by every provider limiter.
//!
//! A bucket holds up to `capacity` tokens and refills continuously at a fixed
//! rate. Taking a token spends it for good; only the refill brings it back.
//! That is what makes the sustained rate a real limit while still allowing a
//! burst after an idle period.

use std::time::Duration;

use tokio::time::Instant as TokioInstant;
use tokio_util::sync::CancellationToken;

/// Mutable state of a [`TokenBucket`].
#[derive(Debug)]
pub(crate) struct BucketState {
    tokens: f64,
    last_refill: TokioInstant,
}

/// A token bucket: holds up to `capacity` tokens and refills continuously.
///
/// Unlike a semaphore whose permits are handed back, a taken token is gone for
/// good and only returns through the refill - that is what makes the sustained
/// rate a real limit.
#[derive(Debug)]
pub(crate) struct TokenBucket {
    state: std::sync::Mutex<BucketState>,
    capacity: f64,
    /// Tokens added per second; `0.0` means unlimited.
    refill_per_sec: f64,
}

impl TokenBucket {
    /// Creates a full bucket for `requests_per_minute` (0 = unlimited) and `burst`.
    pub(crate) fn new(requests_per_minute: u32, burst: usize) -> Self {
        let capacity = burst.max(1) as f64;
        Self {
            state: std::sync::Mutex::new(BucketState {
                tokens: capacity,
                last_refill: TokioInstant::now(),
            }),
            capacity,
            refill_per_sec: f64::from(requests_per_minute) / 60.0,
        }
    }

    /// Takes a token if one is available and returns `Duration::ZERO`;
    /// otherwise takes nothing and returns how long until one will be.
    pub(crate) fn try_take(&self) -> Duration {
        if self.refill_per_sec == 0.0 {
            return Duration::ZERO;
        }
        let mut s = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let now = TokioInstant::now();
        let elapsed = now.duration_since(s.last_refill).as_secs_f64();
        s.tokens = (s.tokens + elapsed * self.refill_per_sec).min(self.capacity);
        s.last_refill = now;
        if s.tokens >= 1.0 {
            s.tokens -= 1.0;
            Duration::ZERO
        } else {
            Duration::from_secs_f64((1.0 - s.tokens) / self.refill_per_sec)
        }
    }

    /// How long until a token is available, without taking one
    /// (`Duration::ZERO` if one is available now).
    pub(crate) fn wait_time(&self) -> Duration {
        if self.refill_per_sec == 0.0 {
            return Duration::ZERO;
        }
        let mut s = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let now = TokioInstant::now();
        let elapsed = now.duration_since(s.last_refill).as_secs_f64();
        s.tokens = (s.tokens + elapsed * self.refill_per_sec).min(self.capacity);
        s.last_refill = now;
        if s.tokens >= 1.0 {
            Duration::ZERO
        } else {
            Duration::from_secs_f64((1.0 - s.tokens) / self.refill_per_sec)
        }
    }

    /// Waits for and takes a token. Returns `false` if `cancel` fired first.
    pub(crate) async fn acquire(&self, cancel: &CancellationToken) -> bool {
        loop {
            let wait = self.try_take();
            if wait.is_zero() {
                return true;
            }
            tokio::select! {
                _ = tokio::time::sleep(wait) => {}
                _ = cancel.cancelled() => return false,
            }
        }
    }
}


#[cfg(test)]
mod bucket_tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn burst_then_steady_rate() {
        // 60 rpm = 1 token/s, burst 3.
        let bucket = TokenBucket::new(60, 3);
        for i in 0..3 {
            assert_eq!(bucket.try_take(), Duration::ZERO, "burst token {i}");
        }
        // Empty now: the next token is a full second away.
        assert_eq!(bucket.try_take(), Duration::from_secs(1));

        tokio::time::advance(Duration::from_millis(400)).await;
        let wait = bucket.try_take();
        assert!(
            wait > Duration::from_millis(590) && wait <= Duration::from_millis(600),
            "{wait:?}"
        );

        tokio::time::advance(Duration::from_millis(600)).await;
        assert_eq!(bucket.try_take(), Duration::ZERO, "one token refilled");
        assert!(!bucket.try_take().is_zero(), "and only one");
    }

    #[tokio::test(start_paused = true)]
    async fn refill_never_exceeds_burst() {
        let bucket = TokenBucket::new(60, 2);
        assert_eq!(bucket.try_take(), Duration::ZERO);
        assert_eq!(bucket.try_take(), Duration::ZERO);
        tokio::time::advance(Duration::from_secs(3600)).await;
        assert_eq!(bucket.try_take(), Duration::ZERO);
        assert_eq!(bucket.try_take(), Duration::ZERO);
        assert!(!bucket.try_take().is_zero(), "an idle hour must not bank more than the burst");
    }

    #[tokio::test(start_paused = true)]
    async fn taken_tokens_are_not_returned() {
        let bucket = TokenBucket::new(6, 1); // 1 token / 10 s
        assert_eq!(bucket.try_take(), Duration::ZERO);
        assert_eq!(bucket.try_take(), Duration::from_secs(10));
        assert_eq!(bucket.try_take(), Duration::from_secs(10), "waiting does not consume");
    }

    #[tokio::test(start_paused = true)]
    async fn zero_rate_means_unlimited_and_zero_burst_is_one() {
        let unlimited = TokenBucket::new(0, 1);
        for _ in 0..1000 {
            assert_eq!(unlimited.try_take(), Duration::ZERO);
        }
        let one = TokenBucket::new(60, 0);
        assert_eq!(one.try_take(), Duration::ZERO);
        assert!(!one.try_take().is_zero());
    }

    #[tokio::test(start_paused = true)]
    pub(crate) async fn acquire_waits_and_can_be_cancelled() {
        let bucket = TokenBucket::new(60, 1);
        let cancel = CancellationToken::new();
        assert!(bucket.acquire(&cancel).await);

        let started = TokioInstant::now();
        assert!(bucket.acquire(&cancel).await);
        assert_eq!(started.elapsed(), Duration::from_secs(1));

        cancel.cancel();
        assert!(!bucket.acquire(&cancel).await, "cancelled while empty");
    }
}
