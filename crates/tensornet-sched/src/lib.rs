#![forbid(unsafe_code)]
//! Fit-first placement.
//!
//! M2 scope: choose a whole-model node that can hold the model's weights and
//! KV cache, preferring the smallest sufficient usable memory (best fit) so
//! large-memory nodes stay free for large models. Layer-sharded placement is
//! deliberately not implemented here until the sharded adapter milestone.

use tensornet_core::{DeviceProfile, ModelProfile, NodeId};
use thiserror::Error;

/// Placement failure.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum SchedError {
    #[error(
        "no node can fit model {model}: requires {required_mb} MiB, best available {best_available_mb} MiB"
    )]
    InsufficientMemory {
        model: String,
        required_mb: u64,
        best_available_mb: u64,
    },
}

/// Returns true when `device` can hold `model` with `context_tokens` of context.
#[must_use]
pub fn model_fits(device: &DeviceProfile, model: &ModelProfile, context_tokens: u32) -> bool {
    device.usable_memory_mb() >= model.required_memory_mb(context_tokens)
}

/// Ranks candidate nodes that can serve `model` whole, best fit first.
///
/// `candidates` must contain only nodes that host `model` (matching id and
/// digest); the caller filters by manifest before calling. Tie-breaking is
/// deterministic by [`NodeId`] ordering.
#[must_use]
pub fn rank_whole_model_candidates(
    model: &ModelProfile,
    context_tokens: u32,
    candidates: &[(NodeId, DeviceProfile)],
) -> Vec<NodeId> {
    let mut fitting: Vec<(u64, NodeId)> = candidates
        .iter()
        .filter(|(_, device)| model_fits(device, model, context_tokens))
        .map(|(node, device)| (device.usable_memory_mb(), *node))
        .collect();
    fitting.sort_unstable();
    fitting.into_iter().map(|(_, node)| node).collect()
}

/// Chooses the best whole-model node or explains why none fits.
///
/// # Errors
///
/// Returns [`SchedError::InsufficientMemory`] when `candidates` contains no
/// node with enough usable memory.
pub fn choose_whole_model(
    model: &ModelProfile,
    context_tokens: u32,
    candidates: &[(NodeId, DeviceProfile)],
) -> Result<NodeId, SchedError> {
    let ranking = rank_whole_model_candidates(model, context_tokens, candidates);
    if let Some(node) = ranking.first() {
        return Ok(*node);
    }
    let best_available_mb = candidates
        .iter()
        .map(|(_, device)| device.usable_memory_mb())
        .max()
        .unwrap_or(0);
    Err(SchedError::InsufficientMemory {
        model: model.id.clone(),
        required_mb: model.required_memory_mb(context_tokens),
        best_available_mb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensornet_core::DeviceKind;

    fn model() -> ModelProfile {
        ModelProfile {
            id: "mock-tiny".to_owned(),
            digest: [1u8; 32],
            layers: 12,
            weights_mb: 128,
            kv_kb_per_token: 4,
        }
    }

    fn device(memory_mb: u64, reserve_mb: u64) -> DeviceProfile {
        DeviceProfile {
            kind: DeviceKind::AppleSilicon,
            memory_mb,
            reserve_mb,
        }
    }

    fn node(byte: u8) -> NodeId {
        NodeId::new([byte; 32])
    }

    #[test]
    fn picks_smallest_sufficient_node() {
        let candidates = vec![
            (node(1), device(16_384, 4_096)), // 12 GiB usable
            (node(2), device(8_192, 4_096)),  // 4 GiB usable
            (node(3), device(4_096, 3_000)),  // 1096 MiB usable
        ];
        let chosen = choose_whole_model(&model(), 1024, &candidates).expect("a node fits");
        assert_eq!(chosen, node(3));
        let ranked = rank_whole_model_candidates(&model(), 1024, &candidates);
        assert_eq!(ranked, vec![node(3), node(2), node(1)]);
    }

    #[test]
    fn rejects_when_no_node_fits() {
        let candidates = vec![(node(1), device(1_024, 512))];
        let large = ModelProfile {
            weights_mb: 2_000,
            ..model()
        };
        assert_eq!(
            choose_whole_model(&large, 1024, &candidates),
            Err(SchedError::InsufficientMemory {
                model: "mock-tiny".to_owned(),
                required_mb: 2_004,
                best_available_mb: 512,
            })
        );
    }

    #[test]
    fn empty_candidates_report_zero_capacity() {
        assert!(matches!(
            choose_whole_model(&model(), 0, &[]),
            Err(SchedError::InsufficientMemory {
                best_available_mb: 0,
                ..
            })
        ));
    }

    #[test]
    fn context_tokens_affect_fit() {
        let candidates = vec![(node(1), device(2_048, 1_792))]; // 256 MiB usable
        // model needs 128 MiB + KV: 4 KiB/token.
        assert!(choose_whole_model(&model(), 1_024, &candidates).is_ok()); // +4 MiB
        assert!(choose_whole_model(&model(), 40_000, &candidates).is_err()); // +157 MiB
    }
}
