//! Retry with backoff for cloud API providers (Mistral, Anthropic).
//!
//! Cloud APIs do not queue: over the account's rate limit they answer
//! immediately with HTTP 429 (Anthropic also uses 529 "overloaded", and either
//! may answer 503 when briefly unavailable). Each provider client retries those
//! responses on its own, honouring `Retry-After`, so one provider's throttling
//! is handled inside that provider and never touches another.
//!
//! Only the HTTP status is inspected, and only *before* a response body or
//! stream has started, so a retry can never replay partial output.

use std::future::Future;
use std::time::Duration;

use log::warn;
use reqwest::header::{HeaderMap, RETRY_AFTER};
use reqwest::{RequestBuilder, Response};

/// How a provider client retries throttled or overloaded responses.
///
/// The default retries up to 3 times with exponential backoff
/// (1 s, 2 s, 4 s, capped at 30 s) and honours the server's `Retry-After`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryPolicy {
    /// Maximum number of retries after the first attempt (`0` disables retrying).
    pub max_retries: u32,
    /// Delay before the first retry; doubles on each further retry.
    pub base_delay: Duration,
    /// Upper bound for any single wait, including a server-supplied `Retry-After`.
    pub max_delay: Duration,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_retries: 3,
            base_delay: Duration::from_secs(1),
            max_delay: Duration::from_secs(30),
        }
    }
}

impl RetryPolicy {
    /// A policy that never retries: the first response is final.
    pub fn none() -> Self {
        Self {
            max_retries: 0,
            ..Self::default()
        }
    }

    /// Whether an HTTP status should be retried (429, 503 and 529).
    pub fn is_retryable(status: u16) -> bool {
        matches!(status, 429 | 503 | 529)
    }

    /// Exponential backoff without jitter for the zero-based retry `attempt`:
    /// `base_delay * 2^attempt`, capped at `max_delay`.
    pub fn backoff(&self, attempt: u32) -> Duration {
        let factor = 1u32.checked_shl(attempt.min(31)).unwrap_or(u32::MAX);
        self.base_delay
            .checked_mul(factor)
            .unwrap_or(self.max_delay)
            .min(self.max_delay)
    }

    /// The wait before retry number `attempt` (zero-based).
    ///
    /// A server-supplied `Retry-After` wins (capped at `max_delay`). Otherwise
    /// the backoff is used with "equal jitter" (half fixed, half random) so
    /// many clients throttled together do not retry in lockstep.
    pub fn delay(&self, attempt: u32, retry_after: Option<Duration>) -> Duration {
        match retry_after {
            Some(wait) => wait.min(self.max_delay),
            None => {
                let full = self.backoff(attempt);
                let half = full / 2;
                half + jitter(full - half)
            }
        }
    }
}

/// A pseudo-random duration in `[0, bound]`, seeded from the clock.
fn jitter(bound: Duration) -> Duration {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    // Mix the bits so consecutive calls do not correlate with the clock tick.
    let mixed = nanos.wrapping_mul(2654435761) >> 7;
    bound.mul_f64(f64::from(mixed % 1000) / 1000.0)
}

/// Parses a `Retry-After` header given in (possibly fractional) seconds.
///
/// The HTTP-date form is not used by the supported providers and is ignored.
pub fn parse_retry_after(headers: &HeaderMap) -> Option<Duration> {
    let secs: f64 = headers.get(RETRY_AFTER)?.to_str().ok()?.trim().parse().ok()?;
    (secs.is_finite() && secs >= 0.0).then(|| Duration::from_secs_f64(secs))
}

/// What one attempt produced.
pub(crate) enum Attempt<T> {
    /// A final result: return it.
    Done(T),
    /// A retryable result, with the server's requested wait if it gave one.
    /// `last` is returned if the retries run out.
    Retry {
        retry_after: Option<Duration>,
        last: T,
    },
}

/// Runs `attempt` until it is `Done` or `policy.max_retries` retries have been
/// used, sleeping between tries. The final (possibly still retryable) result
/// is returned unchanged so the caller's normal error handling applies.
pub(crate) async fn run<T, E, F, Fut>(policy: &RetryPolicy, mut attempt: F) -> Result<T, E>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<Attempt<T>, E>>,
{
    let mut retry = 0;
    loop {
        match attempt().await? {
            Attempt::Done(value) => return Ok(value),
            Attempt::Retry { last, .. } if retry >= policy.max_retries => return Ok(last),
            Attempt::Retry { retry_after, .. } => {
                let wait = policy.delay(retry, retry_after);
                warn!(
                    "retryable response, waiting {wait:?} before retry {}/{}",
                    retry + 1,
                    policy.max_retries
                );
                tokio::time::sleep(wait).await;
                retry += 1;
            }
        }
    }
}

/// Sends the request built by `build`, retrying 429/503/529 per `policy`.
///
/// `build` is called once per attempt because a [`RequestBuilder`] is consumed
/// by sending. Transport errors are returned immediately (not retried); a
/// retryable status that outlasts the retries is returned as a normal response
/// for the caller's status check to turn into its own error.
pub(crate) async fn send_with_retry<B>(
    policy: &RetryPolicy,
    mut build: B,
) -> reqwest::Result<Response>
where
    B: FnMut() -> RequestBuilder,
{
    run(policy, || {
        let request = build();
        async move {
            let response = request.send().await?;
            if RetryPolicy::is_retryable(response.status().as_u16()) {
                Ok(Attempt::Retry {
                    retry_after: parse_retry_after(response.headers()),
                    last: response,
                })
            } else {
                Ok(Attempt::Done(response))
            }
        }
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use reqwest::header::HeaderValue;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Arc;
    use tokio::time::Instant;

    fn policy() -> RetryPolicy {
        RetryPolicy {
            max_retries: 3,
            base_delay: Duration::from_secs(1),
            max_delay: Duration::from_secs(10),
        }
    }

    #[test]
    fn retryable_statuses() {
        for s in [429, 503, 529] {
            assert!(RetryPolicy::is_retryable(s), "{s}");
        }
        for s in [200, 400, 401, 403, 404, 500, 502] {
            assert!(!RetryPolicy::is_retryable(s), "{s}");
        }
    }

    #[test]
    fn backoff_doubles_and_caps() {
        let p = policy();
        let secs: Vec<u64> = (0..6).map(|a| p.backoff(a).as_secs()).collect();
        assert_eq!(secs, [1, 2, 4, 8, 10, 10]);
        // Absurd attempt counts must not overflow or panic.
        assert_eq!(p.backoff(u32::MAX), Duration::from_secs(10));
    }

    #[test]
    fn delay_without_header_is_jittered_within_bounds() {
        let p = policy();
        for _ in 0..200 {
            let d = p.delay(2, None);
            assert!(d >= Duration::from_secs(2) && d <= Duration::from_secs(4), "{d:?}");
        }
    }

    #[test]
    fn delay_honours_retry_after_but_caps_it() {
        let p = policy();
        assert_eq!(p.delay(0, Some(Duration::from_secs(7))), Duration::from_secs(7));
        assert_eq!(p.delay(0, Some(Duration::from_secs(600))), Duration::from_secs(10));
    }

    #[test]
    fn retry_after_parsing() {
        let mut h = HeaderMap::new();
        assert_eq!(parse_retry_after(&h), None);
        h.insert(RETRY_AFTER, HeaderValue::from_static("5"));
        assert_eq!(parse_retry_after(&h), Some(Duration::from_secs(5)));
        h.insert(RETRY_AFTER, HeaderValue::from_static("0.5"));
        assert_eq!(parse_retry_after(&h), Some(Duration::from_millis(500)));
        for bad in ["soon", "-3", "NaN", "Wed, 21 Oct 2026 07:28:00 GMT", ""] {
            h.insert(RETRY_AFTER, HeaderValue::from_str(bad).unwrap());
            assert_eq!(parse_retry_after(&h), None, "{bad:?}");
        }
    }

    #[test]
    fn none_policy_disables_retrying() {
        assert_eq!(RetryPolicy::none().max_retries, 0);
    }

    /// Drives `run` with a scripted sequence of outcomes (`true` = retryable).
    async fn drive(script: Vec<bool>, p: RetryPolicy, retry_after: Option<Duration>) -> (u32, &'static str, Duration) {
        let calls = Arc::new(AtomicU32::new(0));
        let c = Arc::clone(&calls);
        let start = Instant::now();
        let out: Result<&'static str, ()> = run(&p, move || {
            let n = c.fetch_add(1, Ordering::SeqCst) as usize;
            let retryable = script.get(n).copied().unwrap_or(false);
            async move {
                Ok(if retryable {
                    Attempt::Retry { retry_after, last: "throttled" }
                } else {
                    Attempt::Done("ok")
                })
            }
        })
        .await;
        (calls.load(Ordering::SeqCst), out.unwrap(), start.elapsed())
    }

    #[tokio::test(start_paused = true)]
    async fn succeeds_first_try_without_waiting() {
        let (calls, out, waited) = drive(vec![false], policy(), None).await;
        assert_eq!((calls, out), (1, "ok"));
        assert_eq!(waited, Duration::ZERO);
    }

    #[tokio::test(start_paused = true)]
    async fn retries_until_success() {
        let (calls, out, _) = drive(vec![true, true, false], policy(), None).await;
        assert_eq!((calls, out), (3, "ok"));
    }

    #[tokio::test(start_paused = true)]
    async fn gives_up_after_max_retries_returning_last() {
        let (calls, out, _) = drive(vec![true; 10], policy(), None).await;
        // 1 attempt + 3 retries, then the throttled response is handed back.
        assert_eq!((calls, out), (4, "throttled"));
    }

    #[tokio::test(start_paused = true)]
    async fn none_policy_makes_exactly_one_attempt() {
        let (calls, out, waited) = drive(vec![true; 10], RetryPolicy::none(), None).await;
        assert_eq!((calls, out), (1, "throttled"));
        assert_eq!(waited, Duration::ZERO);
    }

    #[tokio::test(start_paused = true)]
    async fn waits_the_server_requested_time() {
        let (_, _, waited) = drive(vec![true, true, false], policy(), Some(Duration::from_secs(3))).await;
        assert_eq!(waited, Duration::from_secs(6), "two retries of 3 s each");
    }

    #[tokio::test(start_paused = true)]
    async fn errors_are_not_retried() {
        let calls = Arc::new(AtomicU32::new(0));
        let c = Arc::clone(&calls);
        let out: Result<&str, &str> = run(&policy(), move || {
            c.fetch_add(1, Ordering::SeqCst);
            async { Err("transport") }
        })
        .await;
        assert_eq!(out, Err("transport"));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
}
