use std::time::Duration;
use serde::{Deserialize, Serialize};

/// Comprehensive performance profiling report for GPU operations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileReport {
    pub pass_name: String,
    pub adapter_name: String,
    pub cpu_record_duration: Duration,
    pub gpu_execution_duration: Duration,
    pub readback_duration: Option<Duration>,
    pub total_duration: Duration,
    pub draw_call_count: usize,
    pub compute_dispatch_count: usize,
    pub vertex_count: u32,
    pub readback_bytes: usize,
}

impl ProfileReport {
    /// Formatted one-line summary.
    pub fn summary(&self) -> String {
        format!(
            "[{}] Total: {:.2}ms (CPU record: {:.2}µs, GPU exec: {:.2}ms{}) | Dispatches/Draws: {}",
            self.pass_name,
            self.total_duration.as_secs_f64() * 1000.0,
            self.cpu_record_duration.as_secs_f64() * 1_000_000.0,
            self.gpu_execution_duration.as_secs_f64() * 1000.0,
            self.readback_duration
                .map(|d| format!(", Readback: {:.2}ms", d.as_secs_f64() * 1000.0))
                .unwrap_or_default(),
            self.draw_call_count + self.compute_dispatch_count
        )
    }
}

/// Real-time frame presentation performance telemetry for interactive windows/canvases.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FrameStats {
    pub frame_time_ms: f64,
    pub fps: f64,
    pub cpu_record_time_ms: f64,
    pub gpu_submit_time_ms: f64,
}
