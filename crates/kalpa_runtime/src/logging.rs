//! Structured logging layer bridging host `tracing` events and Slot 12 guest logs.
#![forbid(unsafe_code)]

/// `tracing_subscriber` layer forwarding structured logs to [`crate::LogRingBuffer`].
#[derive(Default, Debug, Clone)]
pub struct KalpaLogLayer;
