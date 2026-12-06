//! Regression tests for the KV cache memory policy defaults.
//!
//! The default rematerialization budget is 16 GiB, which does not fit in a
//! 32-bit `usize`. These tests keep the constant from over/under-flowing and
//! verify the value exposed through the public policy API.

use ruvector_mincut_gated_transformer::{
    AdaptiveKVCache, AdaptiveKVCacheConfig, RematerializationPolicy,
};

const DEFAULT_BUDGET_BYTES: u64 = 16 * 1024 * 1024 * 1024;

#[test]
fn test_rematerialization_default_budget_fits_address_space() {
    let policy = RematerializationPolicy::new(0.9, 512);
    let expected = usize::try_from(DEFAULT_BUDGET_BYTES).unwrap_or(usize::MAX);

    assert_eq!(policy.memory_tracker().available(), expected);
    assert_eq!(policy.memory_pressure(), 0.0);
}

#[test]
fn test_adaptive_cache_with_rematerialization_uses_default_budget() {
    let cache = AdaptiveKVCache::new(AdaptiveKVCacheConfig::large_context());

    // A fresh cache uses no memory, so the default budget must not trigger
    // rematerialization on either 32-bit or 64-bit targets.
    assert_eq!(cache.should_rematerialize(), None);
}
