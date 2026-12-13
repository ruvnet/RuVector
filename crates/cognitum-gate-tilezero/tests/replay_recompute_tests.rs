//! `TileZero::replay` recomputes the decision from the receipt's recorded
//! filter inputs instead of echoing the stored decision.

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

fn report(coherence: f32, cut: Option<f32>) -> TileReport {
    TileReport {
        tile_id: 1,
        coherence,
        boundary_moved: cut.is_some(),
        suspicious_edges: vec![],
        e_value: coherence * 100.0,
        witness_fragment: cut.map(|cut_value| WitnessFragment {
            tile_id: 1,
            boundary_edges: vec![1, 2],
            cut_value,
        }),
    }
}

/// Drive one gate through permit (coherence 1), defer (0.5), deny on
/// evidence (0.0) and deny on structure (cut below `min_cut`).
async fn permit_defer_deny(gate: &TileZero) -> Vec<u64> {
    let mut seqs = Vec::new();
    for (i, (coherence, cut)) in [(1.0, None), (0.5, None), (0.0, None), (1.0, Some(1.0))]
        .into_iter()
        .enumerate()
    {
        gate.collect_reports(&[report(coherence, cut)]).await;
        seqs.push(gate.decide(&action(&format!("a-{i}"))).await.sequence);
    }
    seqs
}

#[tokio::test]
async fn replay_recomputes_every_decision_kind() {
    let gate = TileZero::new(GateThresholds::default());
    let seqs = permit_defer_deny(&gate).await;

    let mut decisions = Vec::new();
    for seq in seqs {
        let receipt = gate.get_receipt(seq).await.unwrap();
        let replayed = gate.replay(&receipt).await;
        assert!(replayed.matched, "sequence {seq}: {replayed:?}");
        assert_eq!(replayed.decision, receipt.token.decision);
        assert_eq!(replayed.original_decision, receipt.token.decision);
        decisions.push(replayed.decision);
    }
    assert_eq!(
        decisions,
        [
            GateDecision::Permit,
            GateDecision::Defer,
            GateDecision::Deny,
            GateDecision::Deny
        ]
    );
}

#[tokio::test]
async fn replay_under_other_thresholds_reports_mismatch() {
    let gate = TileZero::new(GateThresholds::default());
    gate.collect_reports(&[report(1.0, None)]).await;
    let token = gate.decide(&action("a-0")).await;
    assert_eq!(token.decision, GateDecision::Permit);
    let receipt = gate.get_receipt(token.sequence).await.unwrap();

    // An auditor whose permit threshold is ten times higher would not have
    // permitted this action: the stored decision is no longer echoed back.
    let stricter = TileZero::new(GateThresholds {
        tau_permit: 1000.0,
        ..GateThresholds::default()
    });
    let replayed = stricter.replay(&receipt).await;
    assert!(!replayed.matched);
    assert_eq!(replayed.original_decision, GateDecision::Permit);
    assert_eq!(replayed.decision, GateDecision::Defer);
}

#[tokio::test]
async fn replay_survives_a_json_round_trip_of_the_receipt() {
    let gate = TileZero::new(GateThresholds::default());
    permit_defer_deny(&gate).await;
    let exported = gate.export_receipts_json().await.unwrap();
    let receipts: Vec<cognitum_gate_tilezero::WitnessReceipt> =
        serde_json::from_str(&exported).unwrap();
    assert_eq!(receipts.len(), 4);
    for receipt in &receipts {
        assert!(gate.replay(receipt).await.matched);
    }
}

#[test]
fn zero_shift_pressure_leaves_the_summary_hash_unchanged() {
    // Receipts written before `shift_pressure` was recorded have no such
    // key; a zero value is not serialized, so their hashes still verify.
    let summary = cognitum_gate_tilezero::ReducedGraph::new().witness_summary();
    let json = serde_json::to_string(&summary).unwrap();
    assert!(!json.contains("shift_pressure"), "{json}");

    let mut graph = cognitum_gate_tilezero::ReducedGraph::new();
    graph.set_shift_pressure(0.7);
    let shifted = graph.witness_summary();
    assert_eq!(shifted.predictive.shift_pressure, 0.7);
    assert_ne!(shifted.hash(), summary.hash());
}
