//! Structured logging layer bridging host `tracing` events and Slot 12 guest logs into
//! [`LogRingBuffer`].
//!
//! # Intent
//!
//! Give a host application (for example, an in-game HUD or headless test runner) one bounded,
//! thread-safe log stream combining Rust engine events and guest script diagnostics (`info!`,
//! `warn!`, `error!`, `LOG_LEVEL_FAULT`) with zero UI crate dependencies.
//!
//! # How It Delivers
//!
//! ```text
//! Host Rust (`tracing::info!`, `warn!`, ...) ──┐
//!                                              ├─► tracing_subscriber::Registry
//! Guest FFI Slot 12 (`log_or_fault`) ──────────┘      └─► KalpaLogLayer::on_event
//!                                                           └─► Arc<Mutex<LogRingBuffer>> (cap 512)
//!                                                                 └─► drain_into(&mut world_ring)
//! ```
//!
//! [`KalpaLogLayer`] implements `tracing_subscriber::Layer<S>`, formats each event's `message`
//! plus structured `key=value` fields via `EventVisitor`, maps `tracing::Level` to
//! `kalpa_abi::LOG_LEVEL_*`, and pushes the resulting [`LogEntry`] into a shared
//! `Arc<Mutex<LogRingBuffer>>`.
//!
//! # Constraints & Order of Operations
//!
//! - Buffer capacity defaults to [`LogRingBuffer::DEFAULT_CAPACITY`] (`512`); pushing past capacity
//!   evicts the oldest entry FIFO so long-running sessions stay bounded in memory.
//! - Register the layer on your `tracing_subscriber::Registry` **before** loading modules or calling
//!   `app.update()`, then drain into the Bevy `LogRingBuffer` resource once per frame.
//!
//! # Outcomes
//!
//! Host and guest logs appear in oldest-first order inside a single [`LogRingBuffer`] resource
//! without allocating unbounded history or pulling UI crates into `kalpa_runtime`.
//!
//! # Examples
//!
//! ```rust,ignore
//! use kalpa_runtime::{KalpaLogLayer, KalpaPlugin, LogRingBuffer};
//! use tracing_subscriber::prelude::*;
//!
//! let log_layer = KalpaLogLayer::default();
//! tracing_subscriber::registry().with(log_layer.clone()).init();
//!
//! // Each frame in a Bevy system:
//! // log_layer.drain_into(&mut world_log_ring);
//! ```
#![forbid(unsafe_code)]

use core::fmt::{self, Write};
use std::sync::Arc;

use kalpa_abi::{
    LOG_LEVEL_DEBUG, LOG_LEVEL_ERROR, LOG_LEVEL_INFO, LOG_LEVEL_TRACE, LOG_LEVEL_WARN,
};
use parking_lot::Mutex;
use tracing::field::{Field, Visit};
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::Layer;
use tracing_subscriber::layer::Context;

use crate::types::{LogEntry, LogRingBuffer};

/// `tracing_subscriber::Layer` capturing structured events into a shared [`LogRingBuffer`].
///
/// # Intent
///
/// Bridge synchronous `tracing` events from any thread (including parallel `ComputeTaskPool`
/// workers and Slot 12 guest callbacks) into a host-readable FIFO buffer.
///
/// # How It Delivers
///
/// Cloning [`KalpaLogLayer`] clones only the inner `Arc<Mutex<LogRingBuffer>>`, so a host app can
/// pass one clone to `tracing_subscriber::registry().with(...)` and retain another clone to drain
/// into its Bevy [`LogRingBuffer`] resource each frame.
#[derive(Default, Debug, Clone)]
pub struct KalpaLogLayer {
    buffer: Arc<Mutex<LogRingBuffer>>,
}

impl KalpaLogLayer {
    /// Creates a new [`KalpaLogLayer`] backed by an existing shared `buffer`.
    pub fn new(buffer: Arc<Mutex<LogRingBuffer>>) -> Self {
        Self { buffer }
    }

    /// Returns a cloned handle to the underlying shared [`LogRingBuffer`].
    pub fn shared_buffer(&self) -> Arc<Mutex<LogRingBuffer>> {
        Arc::clone(&self.buffer)
    }

    /// Drains all currently buffered entries into `dst`, preserving oldest-first order.
    ///
    /// Clears the shared backing buffer while holding the mutex once so no events are duplicated.
    pub fn drain_into(&self, dst: &mut LogRingBuffer) {
        let mut guard = self.buffer.lock();
        for entry in guard.entries().iter().cloned() {
            dst.push(entry);
        }
        guard.clear();
    }
}

/// `tracing` field visitor formatting the event `message` followed by `key=value` extra fields.
#[derive(Default)]
struct EventVisitor {
    message: String,
    fields: String,
}

impl EventVisitor {
    /// Appends one structured `name=value` pair, comma-separated from prior fields.
    fn push_field(&mut self, name: &str, value: fmt::Arguments<'_>) {
        if !self.fields.is_empty() {
            self.fields.push_str(", ");
        }
        let _ = write!(self.fields, "{name}={value}");
    }

    /// Combines the primary `message` and extra structured fields into one display string.
    fn finish(mut self) -> String {
        match (self.message.is_empty(), self.fields.is_empty()) {
            (_, true) => self.message,
            (true, false) => self.fields,
            (false, false) => {
                self.message.push(' ');
                self.message.push_str(&self.fields);
                self.message
            }
        }
    }
}

impl Visit for EventVisitor {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.message.clear();
            self.message.push_str(value);
        } else {
            self.push_field(field.name(), format_args!("{value}"));
        }
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        if field.name() == "message" {
            self.message.clear();
            let _ = write!(self.message, "{value:?}");
        } else {
            self.push_field(field.name(), format_args!("{value:?}"));
        }
    }
}

/// Converts a `tracing::Level` into the corresponding `kalpa_abi::LOG_LEVEL_*` discriminant.
fn map_level(level: &Level) -> u32 {
    match *level {
        Level::TRACE => LOG_LEVEL_TRACE,
        Level::DEBUG => LOG_LEVEL_DEBUG,
        Level::INFO => LOG_LEVEL_INFO,
        Level::WARN => LOG_LEVEL_WARN,
        Level::ERROR => LOG_LEVEL_ERROR,
    }
}

impl<S: Subscriber> Layer<S> for KalpaLogLayer {
    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        let meta = event.metadata();
        let mut visitor = EventVisitor::default();
        event.record(&mut visitor);
        self.buffer.lock().push(LogEntry {
            level: map_level(meta.level()),
            target: meta.target().to_owned(),
            message: visitor.finish(),
        });
    }
}

/// Unit tests for [`KalpaLogLayer`] structured event capture and ring-buffer draining.
#[cfg(test)]
mod tests {
    use super::*;
    use tracing_subscriber::prelude::*;

    /// Verifies that structured `tracing` events (message + typed fields + target + level) are
    /// captured in FIFO order and drained cleanly out of the shared ring buffer.
    #[test]
    fn captures_structured_tracing_events_and_drains() {
        let layer = KalpaLogLayer::default();
        let subscriber = tracing_subscriber::registry().with(layer.clone());
        tracing::subscriber::with_default(subscriber, || {
            tracing::info!(target: "kalpa::test", count = 42u32, "hello world");
            tracing::warn!(target: "kalpa::test", "careful");
        });

        let mut dst = LogRingBuffer::default();
        layer.drain_into(&mut dst);
        assert_eq!(dst.len(), 2);
        let first = dst.entries().front().expect("first");
        assert_eq!(first.level, LOG_LEVEL_INFO);
        assert_eq!(first.target, "kalpa::test");
        assert_eq!(first.message, "hello world count=42");
        let second = dst.entries().back().expect("second");
        assert_eq!(second.level, LOG_LEVEL_WARN);
        assert_eq!(second.message, "careful");
        assert!(layer.shared_buffer().lock().is_empty());
    }

    /// Verifies `LogRingBuffer` 512-entry wrap-around, `LevelFilter` filtering, all 5 tracing
    /// level mappings, and concurrent multi-threaded event pushes.
    #[test]
    fn ring_wraparound_level_filtering_and_concurrent_pushes() {
        let mut ring = LogRingBuffer::default();
        for i in 0..600u32 {
            ring.push(LogEntry {
                level: LOG_LEVEL_INFO,
                target: "ring".to_owned(),
                message: format!("msg_{i}"),
            });
        }
        assert_eq!(ring.len(), LogRingBuffer::DEFAULT_CAPACITY);
        assert_eq!(ring.entries().front().expect("front").message, "msg_88");
        assert_eq!(ring.entries().back().expect("back").message, "msg_599");
        ring.clear();
        assert!(ring.is_empty());

        // Map all 5 levels without filtering.
        let all_layer = KalpaLogLayer::default();
        let all_sub = tracing_subscriber::registry().with(all_layer.clone());
        tracing::subscriber::with_default(all_sub, || {
            tracing::trace!("t");
            tracing::debug!("d");
            tracing::info!("i");
            tracing::warn!("w");
            tracing::error!("e");
        });
        let mut levels_dst = LogRingBuffer::default();
        all_layer.drain_into(&mut levels_dst);
        let mapped: Vec<u32> = levels_dst.entries().iter().map(|e| e.level).collect();
        assert_eq!(
            mapped,
            vec![
                LOG_LEVEL_TRACE,
                LOG_LEVEL_DEBUG,
                LOG_LEVEL_INFO,
                LOG_LEVEL_WARN,
                LOG_LEVEL_ERROR,
            ]
        );

        // Apply WARN LevelFilter on top of KalpaLogLayer.
        let filtered_layer = KalpaLogLayer::default();
        let filtered_sub = tracing_subscriber::registry().with(
            filtered_layer
                .clone()
                .with_filter(tracing_subscriber::filter::LevelFilter::WARN),
        );
        tracing::subscriber::with_default(filtered_sub, || {
            tracing::trace!("skip_t");
            tracing::debug!("skip_d");
            tracing::info!("skip_i");
            tracing::warn!("keep_w");
            tracing::error!("keep_e");
        });
        let mut filtered_dst = LogRingBuffer::default();
        filtered_layer.drain_into(&mut filtered_dst);
        let kept: Vec<&str> = filtered_dst
            .entries()
            .iter()
            .map(|e| e.message.as_str())
            .collect();
        assert_eq!(kept, vec!["keep_w", "keep_e"]);

        // Concurrent pushes across 4 threads stay bounded at 512 entries.
        let conc_layer = KalpaLogLayer::default();
        let conc_sub = Arc::new(tracing_subscriber::registry().with(conc_layer.clone()));
        std::thread::scope(|s| {
            for tid in 0..4u32 {
                let sub = Arc::clone(&conc_sub);
                s.spawn(move || {
                    tracing::subscriber::with_default(sub, || {
                        for seq in 0..200u32 {
                            tracing::info!(target: "kalpa::conc", "t{tid}_{seq}");
                        }
                    });
                });
            }
        });
        let mut conc_dst = LogRingBuffer::default();
        conc_layer.drain_into(&mut conc_dst);
        assert_eq!(conc_dst.len(), LogRingBuffer::DEFAULT_CAPACITY);
        assert!(conc_dst.entries().iter().all(|e| e.target == "kalpa::conc"));
    }
}
