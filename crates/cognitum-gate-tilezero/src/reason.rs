//! Caller-supplied reasons attached to a gate decision and its receipt
//!
//! The gate decides from the reduced supergraph (structural cut, shift
//! pressure, aggregated e-value). A caller that computed the evidence it fed
//! to the gate, for example a safety check that found a hazard in a proposed
//! action, can say *why* by attaching reasons to the decision. Reasons are
//! recorded in the witness receipt and covered by its hash, so the audit
//! trail names the cause of a defer or deny, not only the e-value.
//!
//! Reasons are annotations: they do not change the decision.

use serde::{Deserialize, Serialize};

/// One reason attached to a gate decision.
///
/// `code` is a short, machine-readable identifier. It is an open set: use a
/// namespace prefix to keep codes from different producers apart, for
/// example `stpa.unsafe_action` or `policy.change_freeze`. `detail` is free
/// text for people.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DecisionReason {
    /// Machine-readable reason code (namespaced, e.g. `stpa.action_too_early`)
    pub code: String,
    /// Human-readable explanation
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub detail: String,
}

impl DecisionReason {
    /// Create a reason with a code and free-text detail
    pub fn new(code: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            detail: detail.into(),
        }
    }

    /// Create a reason with a code only
    pub fn code(code: impl Into<String>) -> Self {
        Self::new(code, String::new())
    }
}

/// Hash a list of reasons into a receipt hasher.
///
/// Each field is length-prefixed so that, for example, `("ab", "c")` and
/// `("a", "bc")` hash differently. Called only when the list is non-empty,
/// so receipts without reasons hash exactly as before.
pub(crate) fn hash_reasons(hasher: &mut blake3::Hasher, reasons: &[DecisionReason]) {
    hasher.update(b"reasons:v1");
    hasher.update(&(reasons.len() as u64).to_le_bytes());
    for r in reasons {
        hasher.update(&(r.code.len() as u64).to_le_bytes());
        hasher.update(r.code.as_bytes());
        hasher.update(&(r.detail.len() as u64).to_le_bytes());
        hasher.update(r.detail.as_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serde_round_trip_and_optional_detail() {
        let r = DecisionReason::new("stpa.unsafe_action", "amount 12 above max 4");
        let json = serde_json::to_string(&r).unwrap();
        assert_eq!(
            json,
            r#"{"code":"stpa.unsafe_action","detail":"amount 12 above max 4"}"#
        );
        assert_eq!(serde_json::from_str::<DecisionReason>(&json).unwrap(), r);

        let bare = DecisionReason::code("policy.freeze");
        assert_eq!(
            serde_json::to_string(&bare).unwrap(),
            r#"{"code":"policy.freeze"}"#
        );
        let parsed: DecisionReason = serde_json::from_str(r#"{"code":"policy.freeze"}"#).unwrap();
        assert_eq!(parsed, bare);
    }

    #[test]
    fn field_boundaries_are_hashed() {
        let h = |reasons: &[DecisionReason]| {
            let mut hasher = blake3::Hasher::new();
            hash_reasons(&mut hasher, reasons);
            *hasher.finalize().as_bytes()
        };
        assert_ne!(
            h(&[DecisionReason::new("ab", "c")]),
            h(&[DecisionReason::new("a", "bc")])
        );
        assert_ne!(
            h(&[DecisionReason::code("a"), DecisionReason::code("b")]),
            h(&[DecisionReason::code("b"), DecisionReason::code("a")])
        );
    }
}
