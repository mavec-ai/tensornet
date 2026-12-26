//! Server-side abuse-control and concurrency metrics.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;

/// Point-in-time snapshot of iroh server abuse-control metrics.
///
/// Active fields are gauges read from the limiter states; all other fields are
/// monotonic counters. See the M4-E-1 design spec for exact accounting rules
/// (`inference_started_total == inference_responses_total +
/// inference_aborted_by_client_total + inference_write_failed_total` at
/// quiescence).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ServerMetricsSnapshot {
    /// Active protocol connections (gauge).
    pub connections_active: u64,
    /// Protocol connections admitted under the connection caps.
    pub connections_accepted_total: u64,
    /// Connections rejected by the global connection cap.
    pub connections_rejected_global_total: u64,
    /// Connections rejected by the per-IP connection cap.
    pub connections_rejected_per_ip_total: u64,
    /// Connections rejected by the per-key connection cap.
    pub connections_rejected_per_key_total: u64,
    /// Accepted streams currently executing handlers (gauge).
    pub streams_active: u64,
    /// Bidirectional streams accepted across legacy and multiplexed handlers.
    pub streams_accepted_total: u64,
    /// Multiplexed connections closed by the server idle timer.
    pub connections_idle_closed_total: u64,
    /// Active directory requests holding a concurrency permit (gauge).
    pub directory_active: u64,
    /// Directory requests that passed concurrency + rate gates and started response build.
    pub directory_started_total: u64,
    /// Directory requests rejected by token buckets (including table-full).
    pub directory_rate_limited_total: u64,
    /// Directory requests rejected by directory concurrency caps.
    pub directory_overloaded_total: u64,
    /// Active mesh-auth phases holding a concurrency permit (gauge).
    pub mesh_auth_active: u64,
    /// Mesh auth attempts past connection admission (legacy: once per connection
    /// before accepting a stream; mux: once per stream before reading auth).
    pub mesh_auth_attempts_total: u64,
    /// Mesh-auth phases rejected by token buckets (including table-full).
    pub mesh_auth_rate_limited_total: u64,
    /// Mesh-auth phases rejected by mesh-auth concurrency caps.
    pub mesh_auth_overloaded_total: u64,
    /// Mesh admission/revocation denials (enumerated sites in the design spec).
    pub mesh_auth_denied_total: u64,
    /// Active started inference requests holding an inference permit (gauge).
    pub inference_active: u64,
    /// Inference requests that passed all gates and started service execution.
    pub inference_started_total: u64,
    /// Started inference requests whose terminal frame (response, delivered error,
    /// or delivered timeout error) was written and finished.
    pub inference_responses_total: u64,
    /// Inference requests rejected by token buckets (including table-full).
    pub inference_rate_limited_total: u64,
    /// Inference requests rejected by the abort budget (including table-full).
    pub inference_abort_budget_rejected_total: u64,
    /// Inference requests rejected by inference concurrency caps.
    pub inference_overloaded_total: u64,
    /// Started inference requests cancelled because the client connection closed or
    /// stopped the stream, including mux stream tasks aborted/panicked before settlement.
    pub inference_aborted_by_client_total: u64,
    /// Started inference requests whose request timeout elapsed.
    pub inference_timed_out_total: u64,
    /// Started inference requests with stream-writer or terminal write/finish failure,
    /// writer task failure/panic, or an unsettled timeout guard.
    pub inference_write_failed_total: u64,
}

#[derive(Debug, Default)]
pub(crate) struct ActiveGauges {
    pub(crate) connections: usize,
    pub(crate) directory: usize,
    pub(crate) mesh_auth: usize,
    pub(crate) inference: usize,
}

#[derive(Debug, Default)]
pub(crate) struct ServerMetrics {
    pub(crate) connections_accepted_total: AtomicU64,
    pub(crate) connections_rejected_global_total: AtomicU64,
    pub(crate) connections_rejected_per_ip_total: AtomicU64,
    pub(crate) connections_rejected_per_key_total: AtomicU64,
    pub(crate) streams_active: AtomicU64,
    pub(crate) streams_accepted_total: AtomicU64,
    pub(crate) connections_idle_closed_total: AtomicU64,
    pub(crate) directory_started_total: AtomicU64,
    pub(crate) directory_rate_limited_total: AtomicU64,
    pub(crate) directory_overloaded_total: AtomicU64,
    pub(crate) mesh_auth_attempts_total: AtomicU64,
    pub(crate) mesh_auth_rate_limited_total: AtomicU64,
    pub(crate) mesh_auth_overloaded_total: AtomicU64,
    pub(crate) mesh_auth_denied_total: AtomicU64,
    pub(crate) inference_started_total: AtomicU64,
    pub(crate) inference_responses_total: AtomicU64,
    pub(crate) inference_rate_limited_total: AtomicU64,
    pub(crate) inference_abort_budget_rejected_total: AtomicU64,
    pub(crate) inference_overloaded_total: AtomicU64,
    pub(crate) inference_aborted_by_client_total: AtomicU64,
    pub(crate) inference_timed_out_total: AtomicU64,
    pub(crate) inference_write_failed_total: AtomicU64,
}

impl ServerMetrics {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn begin_stream(self: &Arc<Self>) -> StreamActivityGuard {
        self.streams_accepted_total.fetch_add(1, Ordering::Relaxed);
        self.streams_active.fetch_add(1, Ordering::Relaxed);
        StreamActivityGuard {
            metrics: Arc::clone(self),
        }
    }

    pub(crate) fn snapshot(&self, active: ActiveGauges) -> ServerMetricsSnapshot {
        ServerMetricsSnapshot {
            connections_active: to_u64(active.connections),
            connections_accepted_total: self.connections_accepted_total.load(Ordering::Relaxed),
            connections_rejected_global_total: self
                .connections_rejected_global_total
                .load(Ordering::Relaxed),
            connections_rejected_per_ip_total: self
                .connections_rejected_per_ip_total
                .load(Ordering::Relaxed),
            connections_rejected_per_key_total: self
                .connections_rejected_per_key_total
                .load(Ordering::Relaxed),
            streams_active: self.streams_active.load(Ordering::Relaxed),
            streams_accepted_total: self.streams_accepted_total.load(Ordering::Relaxed),
            connections_idle_closed_total: self
                .connections_idle_closed_total
                .load(Ordering::Relaxed),
            directory_active: to_u64(active.directory),
            directory_started_total: self.directory_started_total.load(Ordering::Relaxed),
            directory_rate_limited_total: self.directory_rate_limited_total.load(Ordering::Relaxed),
            directory_overloaded_total: self.directory_overloaded_total.load(Ordering::Relaxed),
            mesh_auth_active: to_u64(active.mesh_auth),
            mesh_auth_attempts_total: self.mesh_auth_attempts_total.load(Ordering::Relaxed),
            mesh_auth_rate_limited_total: self.mesh_auth_rate_limited_total.load(Ordering::Relaxed),
            mesh_auth_overloaded_total: self.mesh_auth_overloaded_total.load(Ordering::Relaxed),
            mesh_auth_denied_total: self.mesh_auth_denied_total.load(Ordering::Relaxed),
            inference_active: to_u64(active.inference),
            inference_started_total: self.inference_started_total.load(Ordering::Relaxed),
            inference_responses_total: self.inference_responses_total.load(Ordering::Relaxed),
            inference_rate_limited_total: self.inference_rate_limited_total.load(Ordering::Relaxed),
            inference_abort_budget_rejected_total: self
                .inference_abort_budget_rejected_total
                .load(Ordering::Relaxed),
            inference_overloaded_total: self.inference_overloaded_total.load(Ordering::Relaxed),
            inference_aborted_by_client_total: self
                .inference_aborted_by_client_total
                .load(Ordering::Relaxed),
            inference_timed_out_total: self.inference_timed_out_total.load(Ordering::Relaxed),
            inference_write_failed_total: self.inference_write_failed_total.load(Ordering::Relaxed),
        }
    }
}

/// RAII stream-activity gauge; increments accepted+active on creation, decrements
/// active on drop (including task abort/panic).
#[derive(Debug)]
pub(crate) struct StreamActivityGuard {
    metrics: Arc<ServerMetrics>,
}

impl Drop for StreamActivityGuard {
    fn drop(&mut self) {
        self.metrics.streams_active.fetch_sub(1, Ordering::Relaxed);
    }
}

pub(crate) fn bump(counter: &AtomicU64) {
    counter.fetch_add(1, Ordering::Relaxed);
}

fn to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(counter: &AtomicU64) -> u64 {
        counter.load(Ordering::Relaxed)
    }

    #[test]
    fn zero_snapshot_has_all_fields_zero_and_serializes() {
        let metrics = ServerMetrics::new();
        let snapshot = metrics.snapshot(ActiveGauges::default());
        assert_eq!(snapshot, ServerMetricsSnapshot::default());
        let value = serde_json::to_value(snapshot).expect("serialize snapshot");
        let object = value.as_object().expect("snapshot is object");
        for field in [
            "connections_active",
            "connections_accepted_total",
            "connections_rejected_global_total",
            "connections_rejected_per_ip_total",
            "connections_rejected_per_key_total",
            "streams_active",
            "streams_accepted_total",
            "connections_idle_closed_total",
            "directory_active",
            "directory_started_total",
            "directory_rate_limited_total",
            "directory_overloaded_total",
            "mesh_auth_active",
            "mesh_auth_attempts_total",
            "mesh_auth_rate_limited_total",
            "mesh_auth_overloaded_total",
            "mesh_auth_denied_total",
            "inference_active",
            "inference_started_total",
            "inference_responses_total",
            "inference_rate_limited_total",
            "inference_abort_budget_rejected_total",
            "inference_overloaded_total",
            "inference_aborted_by_client_total",
            "inference_timed_out_total",
            "inference_write_failed_total",
        ] {
            assert_eq!(
                object.get(field).and_then(|v| v.as_u64()),
                Some(0),
                "{field}"
            );
        }
        assert_eq!(object.len(), 26);
    }

    #[test]
    fn stream_activity_guard_tracks_accepted_and_active() {
        let metrics = Arc::new(ServerMetrics::new());
        let first = metrics.begin_stream();
        let second = metrics.begin_stream();
        let snapshot = metrics.snapshot(ActiveGauges::default());
        assert_eq!(snapshot.streams_accepted_total, 2);
        assert_eq!(snapshot.streams_active, 2);
        drop(first);
        assert_eq!(metrics.snapshot(ActiveGauges::default()).streams_active, 1);
        drop(second);
        let snapshot = metrics.snapshot(ActiveGauges::default());
        assert_eq!(snapshot.streams_active, 0);
        assert_eq!(snapshot.streams_accepted_total, 2);
    }

    #[test]
    fn snapshot_reads_gauges_and_counters() {
        let metrics = ServerMetrics::new();
        bump(&metrics.connections_accepted_total);
        bump(&metrics.connections_accepted_total);
        bump(&metrics.connections_rejected_per_ip_total);
        bump(&metrics.directory_overloaded_total);
        bump(&metrics.mesh_auth_denied_total);
        bump(&metrics.inference_started_total);
        bump(&metrics.inference_responses_total);
        bump(&metrics.inference_timed_out_total);
        bump(&metrics.inference_write_failed_total);
        assert_eq!(load(&metrics.connections_accepted_total), 2);
        let snapshot = metrics.snapshot(ActiveGauges {
            connections: 3,
            directory: 1,
            mesh_auth: 2,
            inference: 4,
        });
        assert_eq!(snapshot.connections_active, 3);
        assert_eq!(snapshot.connections_accepted_total, 2);
        assert_eq!(snapshot.connections_rejected_per_ip_total, 1);
        assert_eq!(snapshot.directory_active, 1);
        assert_eq!(snapshot.directory_overloaded_total, 1);
        assert_eq!(snapshot.mesh_auth_active, 2);
        assert_eq!(snapshot.mesh_auth_denied_total, 1);
        assert_eq!(snapshot.inference_active, 4);
        assert_eq!(snapshot.inference_started_total, 1);
        assert_eq!(snapshot.inference_responses_total, 1);
        assert_eq!(snapshot.inference_timed_out_total, 1);
        assert_eq!(snapshot.inference_write_failed_total, 1);
        assert_eq!(snapshot.connections_rejected_global_total, 0);
        assert_eq!(snapshot.streams_active, 0);
        assert_eq!(snapshot.connections_idle_closed_total, 0);
        assert_eq!(snapshot.streams_accepted_total, 0);
    }
}
