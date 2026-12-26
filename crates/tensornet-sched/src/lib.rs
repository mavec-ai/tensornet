#![forbid(unsafe_code)]
//! Fit-first placement: whole-model nodes first, then contiguous layer rings.

use std::collections::BTreeSet;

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
    #[error(
        "no sharded ring can fit model {model}: covered {covered_layers} of {total_layers} layers"
    )]
    InsufficientShardedMemory {
        model: String,
        covered_layers: u32,
        total_layers: u32,
    },
    #[error("model {model} has zero layers")]
    InvalidModel { model: String },
    #[error("shard of {shard_layers} layers exceeds model {model} total {total_layers} layers")]
    InvalidShard {
        model: String,
        shard_layers: u32,
        total_layers: u32,
    },
    #[error("required memory overflow for model {model}")]
    MemoryOverflow { model: String },
}

/// One stage of a contiguous layer-sharded ring.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RingStage {
    /// Node hosting this stage.
    pub node: NodeId,
    /// Inclusive first model layer.
    pub layer_lo: u32,
    /// Exclusive last model layer.
    pub layer_hi: u32,
}

/// Contiguous layer-sharded ring covering a whole model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RingPlan {
    /// Stages in ascending layer order.
    pub stages: Vec<RingStage>,
}

/// Fit-first placement decision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Placement {
    /// Whole model on one node.
    Whole(NodeId),
    /// Contiguous layer ring across nodes.
    Ring(RingPlan),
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

fn ceil_div_u128(num: u128, den: u128) -> u128 {
    num.div_ceil(den)
}

/// Memory required for `shard_layers` contiguous layers of `model` with
/// `context_tokens` of context, in MiB.
///
/// # Errors
///
/// Returns [`SchedError::InvalidModel`] for zero model layers,
/// [`SchedError::InvalidShard`] when `shard_layers` exceeds the model layers,
/// or [`SchedError::MemoryOverflow`] when checked arithmetic overflows.
pub fn shard_required_memory_mb(
    model: &ModelProfile,
    context_tokens: u32,
    shard_layers: u32,
) -> Result<u64, SchedError> {
    if model.layers == 0 {
        return Err(SchedError::InvalidModel {
            model: model.id.clone(),
        });
    }
    if shard_layers == 0 {
        return Ok(0);
    }
    if shard_layers > model.layers {
        return Err(SchedError::InvalidShard {
            model: model.id.clone(),
            shard_layers,
            total_layers: model.layers,
        });
    }
    let overflow = || SchedError::MemoryOverflow {
        model: model.id.clone(),
    };
    let layers = u128::from(model.layers);
    let shard = u128::from(shard_layers);
    let weight_num = u128::from(model.weights_mb)
        .checked_mul(shard)
        .ok_or_else(overflow)?;
    let weight = ceil_div_u128(weight_num, layers);
    let kv_num = u128::from(model.kv_kb_per_token)
        .checked_mul(u128::from(context_tokens))
        .and_then(|value| value.checked_mul(shard))
        .ok_or_else(overflow)?;
    let kv_den = 1024u128.checked_mul(layers).ok_or_else(overflow)?;
    let kv = ceil_div_u128(kv_num, kv_den);
    let total = weight.checked_add(kv).ok_or_else(overflow)?;
    u64::try_from(total).map_err(|_| overflow())
}

/// Plans a contiguous layer ring from non-excluded candidates.
///
/// Candidates are sorted by usable memory descending then node id ascending,
/// deduplicated by node id (keeping maximum usable), and each takes as many
/// remaining contiguous layers as it fits (largest-first greedy). A direct
/// call may return a one-stage whole-model cover when one node fits all
/// layers; [`choose_placement`] still prefers [`Placement::Whole`].
///
/// # Errors
///
/// Returns [`SchedError::InvalidModel`], [`SchedError::MemoryOverflow`] or
/// [`SchedError::InsufficientShardedMemory`] when the candidates cannot cover
/// every layer.
pub fn plan_ring(
    model: &ModelProfile,
    context_tokens: u32,
    candidates: &[(NodeId, DeviceProfile)],
    excluded: &BTreeSet<NodeId>,
) -> Result<RingPlan, SchedError> {
    shard_required_memory_mb(model, context_tokens, model.layers)?;
    let mut sorted: Vec<(NodeId, u64)> = candidates
        .iter()
        .filter(|(node, _)| !excluded.contains(node))
        .map(|(node, device)| (*node, device.usable_memory_mb()))
        .collect();
    sorted.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut seen = BTreeSet::new();
    sorted.retain(|(node, _)| seen.insert(*node));

    let mut stages = Vec::new();
    let mut remaining = model.layers;
    let mut next_lo = 0u32;
    for (node, usable_mb) in sorted {
        let mut lo = 0u32;
        let mut hi = model.layers;
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            let required = shard_required_memory_mb(model, context_tokens, mid)?;
            if required <= usable_mb {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let max_fit = lo;
        if max_fit == 0 {
            continue;
        }
        let take = remaining.min(max_fit);
        stages.push(RingStage {
            node,
            layer_lo: next_lo,
            layer_hi: next_lo + take,
        });
        next_lo += take;
        remaining -= take;
        if remaining == 0 {
            break;
        }
    }
    if remaining > 0 {
        return Err(SchedError::InsufficientShardedMemory {
            model: model.id.clone(),
            covered_layers: model.layers - remaining,
            total_layers: model.layers,
        });
    }
    Ok(RingPlan { stages })
}

/// Chooses whole-model placement when any non-excluded candidate fits whole,
/// otherwise a layer ring.
///
/// # Errors
///
/// Returns [`SchedError::InsufficientShardedMemory`] or another scheduler
/// error when neither placement is possible.
pub fn choose_placement_excluding(
    model: &ModelProfile,
    context_tokens: u32,
    candidates: &[(NodeId, DeviceProfile)],
    excluded: &BTreeSet<NodeId>,
) -> Result<Placement, SchedError> {
    let filtered: Vec<(NodeId, DeviceProfile)> = candidates
        .iter()
        .filter(|(node, _)| !excluded.contains(node))
        .cloned()
        .collect();
    if let Some(node) = rank_whole_model_candidates(model, context_tokens, &filtered).first() {
        return Ok(Placement::Whole(*node));
    }
    plan_ring(model, context_tokens, candidates, excluded).map(Placement::Ring)
}

/// Chooses whole-model placement when any candidate fits whole, otherwise a
/// layer ring.
///
/// # Errors
///
/// Returns [`SchedError::InsufficientShardedMemory`] or another scheduler
/// error when neither placement is possible.
pub fn choose_placement(
    model: &ModelProfile,
    context_tokens: u32,
    candidates: &[(NodeId, DeviceProfile)],
) -> Result<Placement, SchedError> {
    choose_placement_excluding(model, context_tokens, candidates, &BTreeSet::new())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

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

    fn ring_model() -> ModelProfile {
        ModelProfile {
            id: "ring-model".to_owned(),
            digest: [7u8; 32],
            layers: 8,
            weights_mb: 80,
            kv_kb_per_token: 8,
        }
    }

    fn usable(memory_mb: u64) -> DeviceProfile {
        DeviceProfile {
            kind: DeviceKind::Cpu,
            memory_mb,
            reserve_mb: 0,
        }
    }

    #[test]
    fn shard_required_memory_formula() {
        let m = ring_model();
        assert_eq!(shard_required_memory_mb(&m, 1024, 0), Ok(0));
        assert_eq!(shard_required_memory_mb(&m, 1024, 1), Ok(11));
        assert_eq!(shard_required_memory_mb(&m, 1024, 3), Ok(33));
        assert_eq!(shard_required_memory_mb(&m, 1024, 8), Ok(88));
        assert_eq!(shard_required_memory_mb(&m, 0, 3), Ok(30));
        // Non-integral divisions exercise ceil for both weight and KV terms:
        // 12 layers, 128 MiB, 4 KiB/token, ctx 1024, 5 layers =>
        // ceil(640/12)=54 + ceil(20480/12288)=2 => 56.
        let fractional = ModelProfile {
            id: "frac".to_owned(),
            digest: [8u8; 32],
            layers: 12,
            weights_mb: 128,
            kv_kb_per_token: 4,
        };
        assert_eq!(shard_required_memory_mb(&fractional, 1024, 5), Ok(56));
        // Fractional KV-only: ctx 1, 1 layer => ceil(128/12)=11 + ceil(4/12288)=1 => 12.
        assert_eq!(shard_required_memory_mb(&fractional, 1, 1), Ok(12));
        assert_eq!(
            shard_required_memory_mb(&m, 1024, 9),
            Err(SchedError::InvalidShard {
                model: "ring-model".to_owned(),
                shard_layers: 9,
                total_layers: 8
            })
        );
        let zero_layers = ModelProfile {
            layers: 0,
            ..ring_model()
        };
        assert_eq!(
            shard_required_memory_mb(&zero_layers, 1024, 1),
            Err(SchedError::InvalidModel {
                model: "ring-model".to_owned()
            })
        );
        let overflow = ModelProfile {
            layers: 1,
            weights_mb: u64::MAX,
            kv_kb_per_token: 1,
            ..ring_model()
        };
        assert_eq!(
            shard_required_memory_mb(&overflow, 1, 1),
            Err(SchedError::MemoryOverflow {
                model: "ring-model".to_owned()
            })
        );
        assert_eq!(
            plan_ring(&overflow, 1, &[(node(1), usable(100))], &BTreeSet::new()),
            Err(SchedError::MemoryOverflow {
                model: "ring-model".to_owned()
            })
        );
        // Overflow at a larger layer count is detected up front and does not
        // depend on which capacities binary search happens to probe.
        let overflow_two_layers = ModelProfile {
            layers: 2,
            weights_mb: u64::MAX,
            kv_kb_per_token: 1,
            ..ring_model()
        };
        assert_eq!(
            plan_ring(
                &overflow_two_layers,
                1,
                &[(node(1), usable(1))],
                &BTreeSet::new()
            ),
            Err(SchedError::MemoryOverflow {
                model: "ring-model".to_owned()
            })
        );
        assert_eq!(
            plan_ring(&zero_layers, 1024, &[], &BTreeSet::new()),
            Err(SchedError::InvalidModel {
                model: "ring-model".to_owned()
            })
        );
    }

    #[test]
    fn fit_first_prefers_whole_even_when_ring_possible() {
        // Whole requires 88 MiB. Node 1 (88) fits exactly, node 2 (100) also
        // fits; best-fit whole picks the 88 MiB node. Node 3 (33) could help a
        // ring but whole placement must win.
        let candidates = vec![
            (node(1), usable(88)),
            (node(2), usable(100)),
            (node(3), usable(33)),
        ];
        assert_eq!(
            choose_placement(&ring_model(), 1024, &candidates),
            Ok(Placement::Whole(node(1)))
        );
        // With the whole-fit nodes excluded, plan a ring from remaining.
        let excluded = BTreeSet::from([node(1), node(2)]);
        assert!(matches!(
            choose_placement_excluding(&ring_model(), 1024, &candidates, &excluded),
            Err(SchedError::InsufficientShardedMemory {
                covered_layers: 3,
                total_layers: 8,
                ..
            })
        ));
        // Exclude only node 1: node 2 still fits whole.
        assert_eq!(
            choose_placement_excluding(
                &ring_model(),
                1024,
                &candidates,
                &BTreeSet::from([node(1)])
            ),
            Ok(Placement::Whole(node(2)))
        );
    }

    #[test]
    fn ring_allocates_heterogeneous_contiguous_cover_and_tie_breaks() {
        // 33 MiB usable fits exactly 3 shard layers; three tied nodes yield
        // 3 + 3 + 2 in ascending NodeId order.
        let candidates = vec![
            (node(3), usable(33)),
            (node(1), usable(33)),
            (node(2), usable(33)),
        ];
        let plan = plan_ring(&ring_model(), 1024, &candidates, &BTreeSet::new()).expect("plan");
        assert_eq!(
            plan.stages,
            vec![
                RingStage {
                    node: node(1),
                    layer_lo: 0,
                    layer_hi: 3
                },
                RingStage {
                    node: node(2),
                    layer_lo: 3,
                    layer_hi: 6
                },
                RingStage {
                    node: node(3),
                    layer_lo: 6,
                    layer_hi: 8
                },
            ]
        );
        for stage in &plan.stages {
            let device = candidates
                .iter()
                .find(|(candidate, _)| *candidate == stage.node)
                .expect("candidate")
                .1
                .usable_memory_mb();
            let required =
                shard_required_memory_mb(&ring_model(), 1024, stage.layer_hi - stage.layer_lo)
                    .expect("requirement");
            assert!(
                required <= device,
                "stage {stage:?} needs {required} > {device}"
            );
        }
    }

    #[test]
    fn ring_six_plus_two_heterogeneous_and_direct_whole_cover() {
        let candidates = vec![(node(1), usable(22)), (node(2), usable(66))];
        let plan = plan_ring(&ring_model(), 1024, &candidates, &BTreeSet::new()).expect("plan");
        // Largest usable memory first: node 2 (66) takes 6, node 1 takes 2.
        assert_eq!(
            plan.stages,
            vec![
                RingStage {
                    node: node(2),
                    layer_lo: 0,
                    layer_hi: 6
                },
                RingStage {
                    node: node(1),
                    layer_lo: 6,
                    layer_hi: 8
                },
            ]
        );
        // Direct plan_ring allows a single-stage whole cover; choose_placement
        // still prefers Placement::Whole.
        let whole_fit = vec![(node(9), usable(100))];
        assert_eq!(
            plan_ring(&ring_model(), 1024, &whole_fit, &BTreeSet::new()),
            Ok(RingPlan {
                stages: vec![RingStage {
                    node: node(9),
                    layer_lo: 0,
                    layer_hi: 8
                }]
            })
        );
        assert_eq!(
            choose_placement(&ring_model(), 1024, &whole_fit),
            Ok(Placement::Whole(node(9)))
        );
    }

    #[test]
    fn insufficient_sharded_memory_and_exclusions_report_fields() {
        let candidates = vec![
            (node(1), usable(88)),
            (node(2), usable(66)),
            (node(3), usable(22)),
        ];
        assert_eq!(
            plan_ring(
                &ring_model(),
                1024,
                &candidates,
                &BTreeSet::from([node(1), node(2)])
            ),
            Err(SchedError::InsufficientShardedMemory {
                model: "ring-model".to_owned(),
                covered_layers: 2,
                total_layers: 8
            })
        );
        let excluded = BTreeSet::from([node(1)]);
        assert_eq!(
            choose_placement_excluding(&ring_model(), 1024, &candidates, &excluded),
            Ok(Placement::Ring(RingPlan {
                stages: vec![
                    RingStage {
                        node: node(2),
                        layer_lo: 0,
                        layer_hi: 6
                    },
                    RingStage {
                        node: node(3),
                        layer_lo: 6,
                        layer_hi: 8
                    },
                ]
            }))
        );
        // Excluding every candidate fails closed.
        let all: BTreeSet<NodeId> = candidates.iter().map(|(n, _)| *n).collect();
        assert_eq!(
            choose_placement_excluding(&ring_model(), 1024, &candidates, &all),
            Err(SchedError::InsufficientShardedMemory {
                model: "ring-model".to_owned(),
                covered_layers: 0,
                total_layers: 8
            })
        );
    }

    #[test]
    fn duplicate_candidates_dedup_to_max_usable() {
        let candidates = vec![
            (node(1), usable(22)),
            (node(1), usable(66)),
            (node(2), usable(22)),
        ];
        let plan = plan_ring(&ring_model(), 1024, &candidates, &BTreeSet::new()).expect("plan");
        assert_eq!(
            plan.stages,
            vec![
                RingStage {
                    node: node(1),
                    layer_lo: 0,
                    layer_hi: 6
                },
                RingStage {
                    node: node(2),
                    layer_lo: 6,
                    layer_hi: 8
                },
            ]
        );
    }
}
