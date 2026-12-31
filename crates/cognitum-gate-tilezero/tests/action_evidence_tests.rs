//! `TileZero::decide_with_evidence`: per-action evidence multiplies the
//! gate's aggregated evidence for one decision.

use cognitum_gate_tilezero::{
    ActionContext, ActionMetadata, ActionTarget, GateDecision, GateThresholds, TileReport,
    TileZero, WitnessFragment,
};
use std::collections::HashMap;

fn action(id: &str) -> ActionContext {
    ActionContext {
        action_id: id.to_string(),
        action_type: "scale_out".to_string(),
        target: ActionTarget {
            device: Some("api.zone-a".to_string()),
            path: None,
            extra: HashMap::new(),
        },
        context: ActionMetadata {
            agent_id: "agent-1".to_string(),
            session_id: None,
            prior_actions: vec![],
            urgency: "normal".to_string(),
        },
    }
}

fn report(coherence: f32) -> TileReport {
    TileReport {
        tile_id: 1,
        coherence,
        boundary_moved: false,
        suspicious_edges: vec![],
        e_value: coherence * 100.0,
        witness_fragment: None,
    }
}

#[tokio::test]
async fn per_action_evidence_moves_one_decision_only() {
    let gate = TileZero::new(GateThresholds::default());
    gate.collect_reports(&[report(1.0)]).await; // aggregated e = 100

    // Two actions under the same graph state get different decisions.
    let weak = gate.decide_with_evidence(&action("weak"), 0.5).await;
    let against = gate.decide_with_evidence(&action("against"), 1e-5).await;
    let neutral = gate.decide_with_evidence(&action("neutral"), 1.0).await;
    let plain = gate.decide(&action("plain")).await;
    assert_eq!(weak.decision, GateDecision::Defer);
    assert_eq!(against.decision, GateDecision::Deny);
    assert_eq!(neutral.decision, GateDecision::Permit);
    assert_eq!(plain.decision, GateDecision::Permit);

    // Evidence for one action is not carried into the next.
    let r = gate.get_receipt(plain.sequence).await.unwrap();
    assert_eq!(r.witness_summary.evidential.e_value, 100.0);
    assert!(gate.verify_receipt_chain().await.is_ok());
}

#[tokio::test]
async fn supporting_evidence_can_permit_a_marginal_graph() {
    let gate = TileZero::new(GateThresholds::default());
    gate.collect_reports(&[report(0.5)]).await; // aggregated e = 50: defer
    assert_eq!(
        gate.decide(&action("a")).await.decision,
        GateDecision::Defer
    );
    let token = gate.decide_with_evidence(&action("b"), 4.0).await;
    assert_eq!(token.decision, GateDecision::Permit);
}

#[tokio::test]
async fn evidence_cannot_override_the_structural_filter() {
    let gate = TileZero::new(GateThresholds::default());
    gate.collect_reports(&[TileReport {
        boundary_moved: true,
        witness_fragment: Some(WitnessFragment {
            tile_id: 1,
            boundary_edges: vec![1],
            cut_value: 1.0, // below min_cut 5
        }),
        ..report(1.0)
    }])
    .await;
    let token = gate.decide_with_evidence(&action("a"), 1e6).await;
    assert_eq!(token.decision, GateDecision::Deny);
}

#[tokio::test]
async fn invalid_evidence_fails_closed() {
    let gate = TileZero::new(GateThresholds::default());
    for (i, e) in [f64::NAN, -1.0, f64::INFINITY].into_iter().enumerate() {
        let token = gate
            .decide_with_evidence(&action(&format!("a-{i}")), e)
            .await;
        assert_eq!(token.decision, GateDecision::Deny, "e = {e}");
        let r = gate.get_receipt(token.sequence).await.unwrap();
        assert_eq!(r.witness_summary.evidential.action_e_value, 0.0);
    }
}

#[tokio::test]
async fn evidence_is_recorded_and_hashed_but_neutral_is_invisible() {
    let gate = TileZero::new(GateThresholds::default());
    let plain = gate.decide(&action("plain")).await;
    let weak = gate.decide_with_evidence(&action("weak"), 0.5).await;

    let plain_r = gate.get_receipt(plain.sequence).await.unwrap();
    let weak_r = gate.get_receipt(weak.sequence).await.unwrap();

    // Without per-action evidence the summary serializes as before, so
    // existing receipts keep their hashes.
    let plain_json = serde_json::to_string(&plain_r.witness_summary).unwrap();
    assert!(!plain_json.contains("action_e_value"), "{plain_json}");

    let ev = &weak_r.witness_summary.evidential;
    assert_eq!(ev.action_e_value, 0.5);
    assert_eq!(ev.e_value, 50.0);
    assert_eq!(ev.verdict, "continue");

    // Changing the recorded evidence breaks the receipt hash.
    let mut tampered = weak_r.clone();
    tampered.witness_summary.evidential.action_e_value = 1.0;
    assert_ne!(tampered.hash(), weak_r.hash());

    // Old summaries without the field deserialize as neutral.
    let restored: cognitum_gate_tilezero::WitnessSummary =
        serde_json::from_str(&plain_json).unwrap();
    assert_eq!(restored.evidential.action_e_value, 1.0);
}
